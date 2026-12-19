"""Compacting the working context: what it keeps, what it reaches, and that its own calls fit."""

import pytest

from agent_module import compaction, prompts
from model_module import client as mc
from model_module import context
from model_module.errors import ModelError

pytestmark = pytest.mark.asyncio

SMALL = context.capacity_from(7823, 8192, 256, 0.25)


@pytest.fixture
def summariser(monkeypatch):
    """A mocked model answering summary calls, recording every request it was sent."""

    class Recorder:
        def __init__(self):
            self.requests = []
            self.fail = False

        def generate(self, messages, tools=None, **kw):
            self.requests.append((list(messages), kw.get("options") or {}))

            async def gen():
                if self.fail:
                    raise ModelError("boom", retryable=False, kind="server_error")
                yield mc.TextDelta(text="the user wants receipts; grep found 3")
                yield mc.Finish(reason="stop")

            return gen()

    recorder = Recorder()
    monkeypatch.setattr(mc, "generate", recorder.generate)
    return recorder


def _history(exchanges: int, size: int = 1600) -> list[dict]:
    messages = [{"role": "system", "content": "You are arkos."}]
    for i in range(exchanges):
        messages.append({"role": "user", "content": f"question {i} " + "q" * size})
        messages.append({"role": "assistant", "content": f"answer {i} " + "a" * size})
    return messages


async def test_compact_keeps_the_system_message_and_the_latest_request_verbatim(summariser):
    messages = _history(12)
    request = {"role": "user", "content": "REQUEST-7: total the receipts"}
    messages.append(request)
    window = compaction.Window(capacity=SMALL)

    out = await compaction.compact(messages, None, window, pinned=request)

    assert out.messages[0] is messages[0]
    assert out.messages[-1] is request and request["content"] == "REQUEST-7: total the receipts"
    assert any(prompts.compacted_context("") in str(m["content"]) for m in out.messages)


async def test_compact_reaches_the_target_share_of_usable_capacity(summariser):
    messages = [*_history(12), {"role": "user", "content": "go"}]
    window = compaction.Window(capacity=SMALL)

    out = await compaction.compact(messages, None, window, pinned=messages[-1])

    assert window.measure(out.messages) <= window.compact_to * SMALL.usable


async def test_compact_never_splits_a_tool_call_from_its_result(summariser):
    messages = _history(6)
    for i in range(6):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "grep", "arguments": "{}"}}
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "r" * 1500})
    window = compaction.Window(capacity=SMALL)

    out = await compaction.compact(messages, None, window)

    answered: set[str] = set()
    for message in out.messages:
        answered |= {c["id"] for c in message.get("tool_calls") or []}
        if message["role"] == "tool":
            assert message["tool_call_id"] in answered


async def test_compact_cuts_an_oversized_newest_result_instead_of_dropping_it(summariser):
    call = {"id": "c1", "type": "function", "function": {"name": "browser_snapshot", "arguments": "{}"}}
    messages = [
        {"role": "system", "content": "You are arkos."},
        {"role": "user", "content": "read the page"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "p" * 44000},
    ]
    window = compaction.Window(capacity=SMALL)

    out = await compaction.compact(messages, None, window, pinned=messages[1])

    assert out.truncated == 1
    assert out.messages[-1]["role"] == "tool" and "cut to fit" in out.messages[-1]["content"]
    assert len(messages[-1]["content"]) == 44000, "the caller's message is untouched"
    assert window.measure(out.messages) <= window.compact_to * SMALL.usable


async def test_compact_returns_none_when_nothing_can_move(summariser):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]

    assert await compaction.compact(messages, None, compaction.Window(capacity=SMALL), pinned=messages[1]) is None


async def test_summarise_every_request_fits_its_own_window(summariser):
    """A span far larger than the window goes in chunks, each call sized to fit."""
    window = compaction.Window(capacity=SMALL)
    max_tokens = 256

    await compaction.summarise("x" * 120_000, window, max_tokens)

    assert len(summariser.requests) > 1, "the span should need several calls"
    for asked, options in summariser.requests:
        assert options["max_tokens"] == max_tokens
        assert window.measure(asked) + max_tokens + SMALL.safety_margin <= SMALL.limit


async def test_summarise_a_failed_call_leaves_a_marker_and_does_not_raise(summariser):
    summariser.fail = True

    summary = await compaction.summarise("x" * 1000, compaction.Window(capacity=SMALL), 256)

    assert "could not be summarised" in summary
