"""The session transcript: one append-only table of events."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import asyncpg

from agent_module.events import Event, ToolCallEvent, ToolResultEvent, parse_event
from db import pool
from db.ids import as_uuid as _uuid

logger = logging.getLogger(__name__)


class TranscriptError(RuntimeError):
    """Raised when an append breaks the transcript invariant."""


@dataclass(slots=True)
class StoredEvent:
    """An event with the two row columns that are not part of its payload."""

    seq: int
    ts: datetime
    event: Event


# Tool-argument keys whose values are replaced before the event is stored.
_SECRET_KEY = re.compile(
    r"token|secret|password|passwd|api[-_ ]?key|authorization"
    r"|credential|private[-_ ]?key|dsn|conn(ection)?[-_ ]?string",
    re.IGNORECASE,
)
_REDACTED = "[redacted]"

# The current run: everything after the last `done`.
_RUN_START = """
    SELECT COALESCE(MAX(seq), 0) FROM session_events WHERE session_id = $1 AND kind = 'done'
"""

_OPEN_CALLS = f"""
    SELECT c.seq AS seq, c.payload ->> 'id' AS call_id, c.payload ->> 'name' AS name
      FROM session_events c
     WHERE c.session_id = $1
       AND c.kind = 'tool_call'
       AND c.seq > ({_RUN_START})
       AND NOT EXISTS (
           SELECT 1 FROM session_events r
            WHERE r.session_id = $1
              AND r.kind = 'tool_result'
              -- A result closes only a call that precedes it, so a reused call id
              -- is not closed by an earlier run's result.
              AND r.seq > c.seq
              AND r.payload ->> 'id' = c.payload ->> 'id')
     ORDER BY c.seq
"""


def _redact(value: Any, *, key_matched: bool = False) -> Any:
    """Replaces values held under a secret-looking key, recursively."""
    # A matched key replaces its whole value, nested secrets included.
    if key_matched:
        return _REDACTED
    if isinstance(value, dict):
        return {k: _redact(v, key_matched=bool(_SECRET_KEY.search(str(k)))) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _to_row(event: Event) -> dict[str, Any]:
    """Returns the row to insert, with tool arguments redacted."""
    row = event.to_row()
    if isinstance(event, ToolCallEvent):
        row["payload"] = {**row["payload"], "args": _redact(event.args)}
    return row


async def append(session_id: str, event: Event) -> StoredEvent:
    """Appends one event and returns it with its assigned seq.

    Raises TranscriptError (invariant broken) or asyncpg.PostgresError; both are fatal to the run.
    """
    async with (await pool.pool()).acquire() as conn, conn.transaction():
        return await append_tx(conn, session_id, event)


async def append_tx(conn: asyncpg.Connection, session_id: str, event: Event) -> StoredEvent:
    """Appends inside a caller's transaction, so a status change and its event commit together."""
    # BIGSERIAL assigns seq before commit, so seq order matches commit order only under this
    # lock; the key must be the canonical UUID text, as Postgres hashes text exactly.
    await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))", str(_uuid(session_id)))
    await _check_invariant(conn, session_id, event)

    row = _to_row(event)
    record = await conn.fetchrow(
        """
        INSERT INTO session_events (session_id, kind, version, payload)
        VALUES ($1, $2, $3, $4)
        RETURNING seq, ts
        """,
        _uuid(session_id),
        row["kind"],
        row["version"],
        row["payload"],
    )
    return _stored(record, event)


async def _check_invariant(conn: asyncpg.Connection, session_id: str, event: Event) -> None:
    """Enforces that every tool_call.id is closed by exactly one tool_result."""
    if isinstance(event, ToolResultEvent):
        open_ids = {r["call_id"] for r in await conn.fetch(_OPEN_CALLS, _uuid(session_id))}
        if event.id not in open_ids:
            raise TranscriptError(
                f"tool_result {event.id!r} closes no open tool_call in session {session_id} "
                "(already closed, or the call was never appended)"
            )
        return

    if event.kind == "done":
        dangling = await conn.fetch(_OPEN_CALLS, _uuid(session_id))
        if dangling:
            names = ", ".join(f"{r['name']}({r['call_id']})" for r in dangling)
            raise TranscriptError(
                f"session {session_id} cannot end with open tool calls: {names}. Call close_dangling() first."
            )


async def open_calls(session_id: str) -> dict[str, str]:
    """Return `{call_id: name}` for every tool_call this run left open; read-only."""
    rows = await pool.fetch(_OPEN_CALLS, _uuid(session_id))
    return {r["call_id"]: r["name"] for r in rows}


async def close_dangling(session_id: str) -> list[StoredEvent]:
    """Closes every tool_call the run left open, with an `interrupted` result."""
    closed: list[StoredEvent] = []
    async with (await pool.pool()).acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))", str(_uuid(session_id)))
        for row in await conn.fetch(_OPEN_CALLS, _uuid(session_id)):
            event = ToolResultEvent(
                id=row["call_id"],
                ok=False,
                content=INTERRUPTED,
                error_kind="interrupted",
            )
            logger.warning("closing dangling tool_call %s (%s) on session %s", row["call_id"], row["name"], session_id)
            closed.append(await append_tx(conn, session_id, event))
    return closed


INTERRUPTED = "Interrupted before this returned. The outcome is unknown; verify before retrying."


async def get_events(session_id: str, after_seq: int = 0, limit: int = 500) -> list[StoredEvent]:
    """Returns up to `limit` events after `after_seq`, in seq order."""
    rows = await pool.fetch(
        """
        SELECT seq, ts, kind, version, payload
          FROM session_events
         WHERE session_id = $1 AND seq > $2
         ORDER BY seq
         LIMIT $3
        """,
        _uuid(session_id),
        after_seq,
        limit,
    )
    return [_stored(r) for r in rows]


async def recent_events(session_id: str, limit: int = 200) -> list[StoredEvent]:
    """Returns the last `limit` events in seq order, for the snapshot a new reader gets."""
    rows = await pool.fetch(
        """
        SELECT seq, ts, kind, version, payload FROM (
            SELECT seq, ts, kind, version, payload
              FROM session_events
             WHERE session_id = $1
             ORDER BY seq DESC
             LIMIT $2
        ) tail ORDER BY seq
        """,
        _uuid(session_id),
        limit,
    )
    return [_stored(r) for r in rows]


# What the transcript never draws, mirroring the `null` cases of `StreamEvent`
# in frontend/components.jsx: `todo` and `budget` live in the context panel, and
# a `source: system` user event is the harness talking to the model (a user
# row with no `source` key is the human's, hence IS DISTINCT FROM). A history
# page skips them so it is full of rows the reader sees, and "earlier" means
# something the reader would see.
_SHOWN = """
    kind NOT IN ('todo', 'budget')
    AND (kind <> 'user' OR payload ->> 'source' IS DISTINCT FROM 'system')
"""


async def events_before(session_id: str, before_seq: int, limit: int) -> tuple[list[StoredEvent], bool]:
    """Return the last `limit` shown events before `before_seq` in seq order, and whether any shown event is earlier."""
    rows = await pool.fetch(
        f"""
        SELECT seq, ts, kind, version, payload FROM (
            SELECT seq, ts, kind, version, payload
              FROM session_events
             WHERE session_id = $1 AND seq < $2 AND {_SHOWN}
             ORDER BY seq DESC
             LIMIT $3
        ) page ORDER BY seq
        """,
        _uuid(session_id),
        before_seq,
        limit,
    )
    events = [_stored(r) for r in rows]
    return events, await has_before(session_id, events[0].seq if events else before_seq)


async def has_before(session_id: str, seq: int) -> bool:
    """Whether the session has a shown event before `seq`."""
    return bool(
        await pool.fetchval(
            f"SELECT EXISTS (SELECT 1 FROM session_events WHERE session_id = $1 AND seq < $2 AND {_SHOWN})",
            _uuid(session_id),
            seq,
        )
    )


def _stored(record: asyncpg.Record, event: Event | None = None) -> StoredEvent:
    """The one place that knows `StoredEvent`'s field set.

    An appended event is passed in, never re-parsed: a round-trip through `parse_event`
    would silently drop any field the reader does not know.
    """
    return StoredEvent(
        seq=record["seq"],
        ts=record["ts"],
        event=event if event is not None else parse_event(record["kind"], record["payload"], record["version"]),
    )


async def save_blob(session_id: str, content: str) -> str:
    """Stores an oversized tool result whole and returns its ref."""
    ref = await pool.fetchval(
        "INSERT INTO result_blobs (session_id, content) VALUES ($1, $2) RETURNING ref",
        _uuid(session_id),
        content,
    )
    return str(ref)


async def read_blob(ref: str, offset: int = 0, limit: int = 2000, *, user_id: str | None = None) -> str | None:
    """Returns a slice of a stored blob, or None if the caller may not read it.

    `user_id`, when given, scopes the read to the blob's owner.
    """
    try:
        ref_uuid = uuid.UUID(str(ref))
    except (ValueError, AttributeError, TypeError):
        return None
    if user_id is None:
        return await pool.fetchval(
            "SELECT substr(content, $2, $3) FROM result_blobs WHERE ref = $1",
            ref_uuid,
            offset + 1,  # substr is 1-based, the argument is not
            max(0, limit),
        )
    return await pool.fetchval(
        """
        SELECT substr(b.content, $3, $4)
          FROM result_blobs b JOIN sessions s ON s.id = b.session_id
         WHERE b.ref = $1 AND s.user_id = $2
        """,
        ref_uuid,
        _uuid(user_id),
        offset + 1,
        max(0, limit),
    )
