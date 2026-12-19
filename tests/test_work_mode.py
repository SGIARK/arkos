"""Autopilot or plan: whether a session plans before it works.

`work_mode` decides only the PLAN gate. A `requires_approval` call parks for a
human in both modes, which is the property most worth a test here.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from agent_module import prompts
from agent_module.events import ToolResultEvent, UserEvent
from db import pool
from harness_module import api, approvals, runner, store
from harness_module import session_log as slog
from model_module import client as mc
from tests.dbgate import require_db
from tests.runner_tasks import cancel_and_forget
from tests.test_api import _supabase_token
from tool_module.envelope import ResultEnvelope, ToolContext, ToolSpec, execute, ok
from tool_module.tools.control import Ask, FinishTask, ProposePlan

pytestmark = pytest.mark.asyncio

_seeded: list[uuid.UUID] = []

# A send is the action approval exists for; named as Composio names it.
GATED_TOOL = "GMAIL_SEND_EMAIL"

PLAN = {
    "goal": "tidy the receipts folder",
    "done_when": "every receipt is filed by month",
    "steps": ["list the receipts", "file them by month"],
}

SETTLE_TIMEOUT_S = 45.0


@pytest_asyncio.fixture(autouse=True)
async def _db(tmp_path):
    await require_db()
    # On disk: an approved plan is written to the store as `plan.md`.
    store.use_blobs(store.FilesystemBlobs(tmp_path))
    yield
    cancel_and_forget()
    await asyncio.sleep(0)
    store.use_blobs(None)
    await pool.execute("DELETE FROM sessions WHERE user_id = ANY($1::uuid[])", _seeded)
    await pool.execute("DELETE FROM files WHERE user_id = ANY($1::uuid[])", _seeded)
    await pool.execute("DELETE FROM projects WHERE user_id = ANY($1::uuid[])", _seeded)
    await pool.execute("DELETE FROM users WHERE id = ANY($1::uuid[])", _seeded)
    _seeded.clear()
    await pool.close()


@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=api.app)
    async with AsyncClient(transport=transport, base_url="https://testserver") as c:
        yield c


async def _user(client: AsyncClient) -> str:
    user_id = str(uuid.uuid4())
    _seeded.append(uuid.UUID(user_id))
    response = await client.post("/auth/session", headers={"Authorization": f"Bearer {_supabase_token(user_id)}"})
    assert response.status_code == 204
    return user_id


async def _session(user_id: str, *, work_mode: str = "autopilot", folder: bool = True) -> str:
    """An idle attended session; with `folder`, one linked folder for a plan to land in."""
    project_id = await api._new_project(user_id, "receipts")
    if folder:
        await api._link_folder(project_id, await api._make_folder(user_id, "receipts"))
    session_id = str(
        await pool.fetchval(
            "INSERT INTO sessions (user_id, project_id, mode, status, title, work_mode) "
            "VALUES ($1, $2, 'attended', 'idle', 'a session', $3) RETURNING id",
            uuid.UUID(user_id),
            project_id,
            work_mode,
        )
    )
    await api._record_claims(session_id, str(project_id), None, user_id)
    return session_id


async def _settle(session_id: str) -> None:
    task = runner._running.get(session_id)
    if task is not None:
        await asyncio.wait_for(asyncio.shield(task), timeout=SETTLE_TIMEOUT_S)


async def _status(session_id: str) -> str:
    return str(await pool.fetchval("SELECT status FROM sessions WHERE id = $1", uuid.UUID(session_id)))


async def _approval_kinds(session_id: str) -> list[str]:
    rows = await pool.fetch(
        "SELECT kind FROM approvals WHERE session_id = $1 ORDER BY created_at", uuid.UUID(session_id)
    )
    return [r["kind"] for r in rows]


def _call(name: str, args: dict[str, Any], *, call_id: str = "c1") -> list[Any]:
    return [
        mc.ToolCallDelta(index=0, id=call_id, name=name, arguments=json.dumps(args)),
        mc.Finish(reason="tool_calls"),
    ]


def _text(words: str) -> list[Any]:
    return [mc.TextDelta(text=words), mc.Finish(reason="stop")]


# Armed as a hop, it blocks until the turn is stopped: a turn caught mid-thought.
HANG = "hang"


@pytest.fixture
def model(monkeypatch):
    """Arm the model with one delta list per hop; an unarmed hop says `done`."""
    hops: list[Any] = []

    def generate(messages, tools=None, **kw):
        deltas = hops.pop(0) if hops else _text("done")

        async def stream():
            if deltas == HANG:
                await asyncio.Event().wait()
            for delta in deltas:
                await asyncio.sleep(0)
                yield delta

        return stream()

    monkeypatch.setattr(mc, "generate", generate)
    return hops


class _Gated:
    """A send: `requires_approval`, so `execute` asks the session's gate before it runs."""

    spec = ToolSpec(name=GATED_TOOL, requires_approval=True)

    def __init__(self, ran: list[str]):
        self.ran = ran

    async def call(self, args: dict[str, Any], ctx: ToolContext) -> ResultEnvelope:
        self.ran.append(GATED_TOOL)
        return ok("sent")


class _Note:
    """An ordinary tool that acts and needs no one's approval."""

    spec = ToolSpec(name="write_note")

    def __init__(self, ran: list[str]):
        self.ran = ran

    async def call(self, args: dict[str, Any], ctx: ToolContext) -> ResultEnvelope:
        self.ran.append("write_note")
        return ok("noted")


@pytest.fixture
def tools(monkeypatch):
    """The real plan and finish tools, a gated send and a note, dispatched through `execute`."""
    ran: list[str] = []
    table = {t.spec.name: t for t in (ProposePlan(), FinishTask(), Ask(), _Gated(ran), _Note(ran))}

    async def manifest(user_id, mcp=None, session_id=None):
        return runner.registry.Manifest(specs=[t.spec for t in table.values()])

    def bind(ctx, **kw):
        async def dispatch(name, args):
            return await execute(name, args, ctx, lookup=table.get)

        return dispatch

    monkeypatch.setattr(runner.registry, "manifest", manifest)
    monkeypatch.setattr(runner.registry, "bind", bind)
    return ran


# --- the API: default, round trip, ownership, validation --------------------------


async def test_create_session_defaults_to_autopilot(client, monkeypatch):
    async def no_turn(session_id: str, **kw) -> bool:
        return True

    monkeypatch.setattr(runner, "start", no_turn)
    await _user(client)

    created = await client.post("/sessions", json={"goal": "file my receipts"})
    session_id = created.json()["session_id"]
    snapshot = await client.get(f"/sessions/{session_id}")
    read = await client.get(f"/sessions/{session_id}/work_mode")

    assert snapshot.json()["work_mode"] == "autopilot"
    assert read.json() == {"session_id": session_id, "work_mode": "autopilot"}


async def test_set_work_mode_round_trips_through_the_api(client):
    session_id = await _session(await _user(client))

    to_plan = await client.put(f"/sessions/{session_id}/work_mode", json={"work_mode": "plan"})
    after_plan = (await client.get(f"/sessions/{session_id}/work_mode")).json()["work_mode"]
    listed = [s["work_mode"] for s in (await client.get("/sessions")).json() if s["session_id"] == session_id]
    to_autopilot = await client.put(f"/sessions/{session_id}/work_mode", json={"work_mode": "autopilot"})
    after_autopilot = (await client.get(f"/sessions/{session_id}")).json()["work_mode"]

    assert (to_plan.status_code, to_plan.json()["work_mode"], after_plan) == (200, "plan", "plan")
    assert listed == ["plan"]
    assert (to_autopilot.status_code, after_autopilot) == (200, "autopilot")


async def test_set_work_mode_refuses_another_users_session(client):
    session_id = await _session(await _user(client))
    await _user(client)  # the cookie is now someone else's

    write = await client.put(f"/sessions/{session_id}/work_mode", json={"work_mode": "plan"})
    read = await client.get(f"/sessions/{session_id}/work_mode")
    stored = await pool.fetchval("SELECT work_mode FROM sessions WHERE id = $1", uuid.UUID(session_id))

    assert (write.status_code, read.status_code) == (404, 404)
    assert stored == "autopilot", "a refused write changed nothing"


@pytest.mark.parametrize("body", [{"work_mode": "auto"}, {"work_mode": "PLAN"}, {"work_mode": None}, {}])
async def test_set_work_mode_rejects_an_invalid_mode(client, body):
    session_id = await _session(await _user(client))

    response = await client.put(f"/sessions/{session_id}/work_mode", json=body)
    stored = await pool.fetchval("SELECT work_mode FROM sessions WHERE id = $1", uuid.UUID(session_id))

    assert (response.status_code, response.json()["code"]) == (400, "invalid_request")
    assert stored == "autopilot"


async def test_set_work_mode_refuses_plan_for_a_session_with_no_folder(client):
    """Approval writes `plan.md` into a folder; plan mode with none could never be approved."""
    session_id = await _session(await _user(client), folder=False)

    response = await client.put(f"/sessions/{session_id}/work_mode", json={"work_mode": "plan"})

    assert (response.status_code, response.json()["code"]) == (409, "no_folder")


async def test_the_database_rejects_a_mode_the_api_would_not_write(client):
    session_id = await _session(await _user(client))

    with pytest.raises(Exception, match="work_mode"):
        await pool.execute("UPDATE sessions SET work_mode = 'auto' WHERE id = $1", uuid.UUID(session_id))


# --- what a message starts ----------------------------------------------------------


async def _sent(client: AsyncClient, session_id: str, monkeypatch) -> tuple[list[dict], list[Any]]:
    """Send one message with `start` stubbed; return its calls and the events behind it."""
    calls: list[dict] = []

    async def fake_start(session_id: str, **kw) -> bool:
        calls.append(kw)
        return True

    monkeypatch.setattr(runner, "start", fake_start)
    response = await client.post(f"/sessions/{session_id}/messages", json={"text": "file the receipts"})
    assert response.status_code == 202
    events = [e.event for e in await slog.get_events(session_id) if isinstance(e.event, UserEvent)]
    return calls, events


async def test_post_message_in_plan_mode_asks_for_a_plan(client, monkeypatch):
    session_id = await _session(await _user(client), work_mode="plan")

    calls, events = await _sent(client, session_id, monkeypatch)

    assert calls == [{"reason": "plan_requested"}]
    assert [(e.source, e.text) for e in events] == [
        ("human", "file the receipts"),
        ("system", prompts.plan_mode_request()),
    ]


async def test_post_message_on_autopilot_starts_a_plain_turn(client, monkeypatch):
    session_id = await _session(await _user(client))

    calls, events = await _sent(client, session_id, monkeypatch)

    assert calls == [{}]
    assert [e.source for e in events] == ["human"], "nothing asks autopilot for a plan"


# --- the plan gate, through a real turn ---------------------------------------------


async def test_drive_plan_mode_parks_on_the_plan_and_runs_it_once_approved(client, model, tools):
    session_id = await _session(await _user(client), work_mode="plan")
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("propose_plan", PLAN))

    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)
    parked = (await _status(session_id), await _approval_kinds(session_id), list(tools))

    plan = (await approvals.open_for(session_id))[0]
    model.extend([_call("write_note", {}, call_id="c2"), _call("finish_task", {"summary": "filed"}, call_id="c3")])
    response = await client.post(f"/approvals/{plan.id}/respond", json={"answer": "approve"})
    await _settle(session_id)

    assert parked == ("awaiting_approval", ["plan"], []), "plan mode ran past its plan"
    assert response.status_code == 202
    assert (await _status(session_id), tools) == ("completed", ["write_note"])


async def test_drive_plan_mode_declined_plan_runs_nothing(client, model, tools):
    session_id = await _session(await _user(client), work_mode="plan")
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("propose_plan", PLAN))
    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)

    plan = (await approvals.open_for(session_id))[0]
    response = await client.post(f"/approvals/{plan.id}/respond", json={"answer": "decline"})

    assert response.json()["started"] is False
    assert (await _status(session_id), tools) == ("idle", [])


async def test_drive_autopilot_does_not_park_on_an_unasked_plan(client, model, tools):
    """Buddy's auto semantics: an unasked plan is shown, nothing waits on it, the work goes on."""
    session_id = await _session(await _user(client))
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.extend([_call("propose_plan", PLAN), _call("write_note", {}, call_id="c2"), _text("filed")])

    await runner.start(session_id)
    await _settle(session_id)

    results = [e.event for e in await slog.get_events(session_id) if isinstance(e.event, ToolResultEvent)]
    assert (await _status(session_id), await _approval_kinds(session_id)) == ("idle", [])
    assert tools == ["write_note"], "the work went on past the shown plan"
    assert results[0].ok is True and "nothing waits on it" in results[0].content


async def test_drive_autopilot_shows_an_invalid_unasked_plan_as_its_error(client, model, tools):
    """Shown only once it passes the tool's own checks, so a broken plan is told why."""
    session_id = await _session(await _user(client))
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("propose_plan", {"goal": "tidy"}))

    await runner.start(session_id)
    await _settle(session_id)

    results = [e.event for e in await slog.get_events(session_id) if isinstance(e.event, ToolResultEvent)]
    assert results[0].ok is False and "done_when" in results[0].content


async def test_drive_autopilot_still_parks_when_the_human_asked_for_a_plan(client, model, tools):
    """The run button's goal answer starts a `plan_requested` turn, and that one waits."""
    session_id = await _session(await _user(client))
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("propose_plan", PLAN))

    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)

    assert (await _status(session_id), await _approval_kinds(session_id)) == ("awaiting_approval", ["plan"])


@pytest.mark.parametrize("work_mode", ["autopilot", "plan"])
async def test_drive_a_gated_call_parks_for_approval_in_either_mode(client, model, tools, work_mode):
    """Autopilot skips the PLAN gate only: a send still waits for a human, bound to the call."""
    session_id = await _session(await _user(client), work_mode=work_mode)
    await slog.append(session_id, UserEvent(text="email the accountant"))
    model.append(_call(GATED_TOOL, {"to": "accountant@example.com"}))

    await runner.start(session_id)
    await _settle(session_id)

    rows = await approvals.open_for(session_id)
    assert await _status(session_id) == "awaiting_approval"
    assert [(r.kind, r.tool_name, r.tool_args) for r in rows] == [
        ("call", GATED_TOOL, {"to": "accountant@example.com"})
    ]
    assert tools == [], "the send did not run before anyone approved it"


async def test_drive_autopilot_runs_a_gated_call_only_after_approve(client, model, tools):
    session_id = await _session(await _user(client))
    await slog.append(session_id, UserEvent(text="email the accountant"))
    model.append(_call(GATED_TOOL, {"to": "accountant@example.com"}))
    await runner.start(session_id)
    await _settle(session_id)

    row = (await approvals.open_for(session_id))[0]
    response = await client.post(f"/approvals/{row.id}/respond", json={"answer": "approve"})
    await _settle(session_id)

    assert response.status_code == 202
    assert (await _status(session_id), tools) == ("idle", [GATED_TOOL])


async def test_plan_gate_open_is_closed_only_for_an_unasked_attended_autopilot_turn():
    def gate(mode: str, work_mode: str, requested: bool) -> bool:
        session = SimpleNamespace(mode=mode, work_mode=work_mode, plan_requested=requested)
        return runner.plan_gate_open(session)

    assert gate("attended", "autopilot", False) is False
    assert gate("attended", "autopilot", True) is True
    assert gate("attended", "plan", False) is True
    assert gate("unattended", "autopilot", False) is True


async def test_plan_hold_is_on_only_for_an_attended_plan_mode_turn():
    def hold(mode: str, work_mode: str) -> bool:
        return runner.plan_hold(SimpleNamespace(mode=mode, work_mode=work_mode))

    assert hold("attended", "plan") is True
    assert hold("unattended", "plan") is False, "an approved plan is running"
    assert hold("attended", "autopilot") is False


# --- the plan request outlives the turn that carried it ------------------------------


async def _plan_requested(session_id: str) -> bool:
    return bool(await pool.fetchval("SELECT plan_requested FROM sessions WHERE id = $1", uuid.UUID(session_id)))


async def test_a_stopped_and_resumed_plan_turn_still_parks_on_its_plan(client, model, tools):
    """The run button's plan turn, stopped before it proposed and resumed, is still a plan turn."""
    session_id = await _session(await _user(client))
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.extend([HANG, _call("propose_plan", PLAN), _call("write_note", {}, call_id="c2")])

    await runner.start(session_id, reason="plan_requested")
    for _ in range(200):
        if not model or model[0] != HANG:
            break
        await asyncio.sleep(0.01)
    stopped = await client.post(f"/sessions/{session_id}/stop")
    await _settle(session_id)
    between = (await _status(session_id), await _plan_requested(session_id))

    resumed = await client.post(f"/sessions/{session_id}/resume")
    await _settle(session_id)

    assert stopped.status_code == 202 and between == ("idle", True)
    assert resumed.status_code == 202
    assert (await _status(session_id), await _approval_kinds(session_id)) == ("awaiting_approval", ["plan"])
    assert tools == [], "the resumed plan turn acted before its plan was approved"
    assert await _plan_requested(session_id) is False, "the proposal answered the ask"


async def test_a_plan_turn_that_asks_first_still_parks_on_its_plan(client, model, tools):
    """An `ask` answered before the plan wakes a turn whose reason is `answered`, not a plan reason."""
    session_id = await _session(await _user(client))
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("ask", {"question": "which year?"}))
    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)
    question = (await approvals.open_for(session_id))[0]

    model.extend([_call("propose_plan", PLAN, call_id="c2"), _call("write_note", {}, call_id="c3")])
    answered = await client.post(f"/approvals/{question.id}/respond", json={"answer": "2026"})
    await _settle(session_id)

    assert (question.kind, answered.status_code) == ("ask", 202)
    assert (await _status(session_id), await _approval_kinds(session_id)) == ("awaiting_approval", ["ask", "plan"])
    assert tools == []


async def test_a_plan_request_is_read_from_the_row_not_the_process(client, model, tools):
    """A restart forgets everything in memory; the stored ask still opens the gate."""
    session_id = await _session(await _user(client))
    await pool.execute("UPDATE sessions SET plan_requested = true WHERE id = $1", uuid.UUID(session_id))
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("propose_plan", PLAN))

    await runner.start(session_id, reason="woken")
    await _settle(session_id)

    assert (await _status(session_id), await _approval_kinds(session_id)) == ("awaiting_approval", ["plan"])


# --- plan mode cannot act before its plan is approved --------------------------------


@pytest.mark.parametrize("reason", ["plan_requested", "resumed", "answered"])
async def test_plan_mode_holds_an_acting_call_before_the_plan_is_approved(client, model, tools, reason):
    """However the turn started (a message, a resume, a reopen's answer), plan mode reads the row."""
    session_id = await _session(await _user(client), work_mode="plan")
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.extend([_call("write_note", {}), _call("propose_plan", PLAN, call_id="c2")])

    await runner.start(session_id, reason=reason)
    await _settle(session_id)

    results = [e.event for e in await slog.get_events(session_id) if isinstance(e.event, ToolResultEvent)]
    assert tools == [], "plan mode acted before its plan was approved"
    assert results[0].ok is False and "plan mode" in results[0].content
    assert (await _status(session_id), await _approval_kinds(session_id)) == ("awaiting_approval", ["plan"])


async def test_plan_mode_after_a_mode_switch_mid_session_holds_the_next_turn(client, model, tools):
    """Toggled to plan on an idle autopilot session: the next turn holds, with no message in between."""
    session_id = await _session(await _user(client))
    switched = await client.put(f"/sessions/{session_id}/work_mode", json={"work_mode": "plan"})
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.append(_call("write_note", {}))

    await runner.start(session_id, reason="resumed")
    await _settle(session_id)

    assert switched.status_code == 200
    assert tools == []


async def test_plan_mode_never_auto_approves_a_gated_call(client, model, tools, monkeypatch):
    """`approvals.attended_auto_approve` waives the gate on autopilot, never under the plan hold."""
    real = runner._cfg

    def cfg(key: str, default: Any = None) -> Any:
        return True if key == "approvals.attended_auto_approve" else real(key, default)

    monkeypatch.setattr(runner, "_cfg", cfg)
    session_id = await _session(await _user(client), work_mode="plan")
    await slog.append(session_id, UserEvent(text="email the accountant"))
    model.append(_call(GATED_TOOL, {"to": "accountant@example.com"}))

    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)

    assert await _status(session_id) == "awaiting_approval"
    assert tools == []


async def test_plan_mode_runs_a_gated_call_the_human_approved(client, model, tools):
    """Approving that exact call is consent to it, plan or no plan: it runs once."""
    session_id = await _session(await _user(client), work_mode="plan")
    await slog.append(session_id, UserEvent(text="email the accountant"))
    model.append(_call(GATED_TOOL, {"to": "accountant@example.com"}))
    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)

    row = (await approvals.open_for(session_id))[0]
    response = await client.post(f"/approvals/{row.id}/respond", json={"answer": "approve"})
    await _settle(session_id)

    assert response.status_code == 202
    assert tools == [GATED_TOOL]


async def test_plan_mode_acts_once_its_plan_is_approved(client, model, tools):
    """The hold lifts exactly when the plan is approved, and not before."""
    session_id = await _session(await _user(client), work_mode="plan")
    await slog.append(session_id, UserEvent(text="file the receipts"))
    model.extend([_call("write_note", {}), _call("propose_plan", PLAN, call_id="c2")])
    await runner.start(session_id, reason="plan_requested")
    await _settle(session_id)
    before = list(tools)

    plan = (await approvals.open_for(session_id))[0]
    model.extend([_call("write_note", {}, call_id="c3"), _call("finish_task", {"summary": "filed"}, call_id="c4")])
    await client.post(f"/approvals/{plan.id}/respond", json={"answer": "approve"})
    await _settle(session_id)

    assert (before, tools) == ([], ["write_note"])
