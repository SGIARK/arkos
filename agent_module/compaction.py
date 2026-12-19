"""Compacting the working context before a model call would overflow it.

The working context is the message list a turn sends; the session log is the
record. Compaction rewrites only the former: older messages become one summary
message, the latest user request stays verbatim, and nothing stored changes.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_module import prompts
from config_module.loader import cfg as _cfg
from model_module import client as model_client
from model_module import context
from model_module.errors import ModelError

logger = logging.getLogger(__name__)

Message = dict[str, Any]

DEFAULT_COMPACT_AT = 0.8
DEFAULT_COMPACT_TO = 0.4
DEFAULT_OVERFLOW_RETRIES = 2
DEFAULT_SUMMARY_MAX_TOKENS = 512
# Below this a summary says too little to be worth a call.
MIN_SUMMARY_TOKENS = 64
# A chunk smaller than this many characters is not worth a summariser call.
MIN_CHUNK_CHARS = 200
# Characters set aside for a tool message's `tool_call_id`.
_ID_SLACK = 64
_TRUNCATED_NOTE = "\n[cut to fit the context window; the full result is in the session log]"


@dataclass(slots=True)
class Window:
    """One turn's budget: the capacity, the two thresholds, and the running calibration."""

    capacity: context.Capacity
    compact_at: float = DEFAULT_COMPACT_AT
    compact_to: float = DEFAULT_COMPACT_TO
    overflow_retries: int = DEFAULT_OVERFLOW_RETRIES
    summary_max_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS
    per_token: int = context.DEFAULT_CHARS_PER_TOKEN
    calibration: context.Calibration = field(default_factory=context.Calibration)

    @classmethod
    def from_config(cls) -> Window:
        return cls(
            capacity=context.capacity(),
            compact_at=float(_cfg("context.compact_at", DEFAULT_COMPACT_AT)),
            compact_to=float(_cfg("context.compact_to", DEFAULT_COMPACT_TO)),
            overflow_retries=max(0, int(_cfg("context.overflow_retries", DEFAULT_OVERFLOW_RETRIES))),
            summary_max_tokens=int(_cfg("context.summary_max_tokens", DEFAULT_SUMMARY_MAX_TOKENS)),
            per_token=context.chars_per_token(),
        )

    @property
    def enabled(self) -> bool:
        return self.capacity.usable > 0

    def raw(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None) -> int:
        """The uncalibrated estimate, the number the provider's count is compared with."""
        return context.estimate_tokens(messages, tools, per_token=self.per_token)

    def measure(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None) -> int:
        """The calibrated estimate of a request's input tokens."""
        return self.calibration.apply(self.raw(messages, tools))

    def over_threshold(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None) -> bool:
        return self.enabled and self.measure(messages, tools) >= self.compact_at * self.capacity.usable

    def target(self, level: int) -> int:
        """Tokens a compaction aims for; each overflow retry halves it."""
        return int(self.capacity.usable * self.compact_to) >> level


@dataclass(slots=True)
class Compacted:
    messages: list[Message]
    summarised: int
    truncated: int


def _units(body: list[Message]) -> list[list[Message]]:
    """Group messages so an assistant's tool calls are never split from their results."""
    units: list[list[Message]] = []
    for message in body:
        if message.get("role") == "tool" and units:
            units[-1].append(message)
        else:
            units.append([message])
    return units


def _truncate_results(unit: list[Message], budget: int, window: Window) -> tuple[list[Message], int]:
    """Cut a unit's tool results to share `budget` tokens; copies, so the caller's list is untouched."""
    results = [m for m in unit if m.get("role") == "tool"]
    if not results:
        return unit, 0
    fixed = window.measure([m for m in unit if m.get("role") != "tool"])
    # Each result pays its own template overhead and the rounding of the estimate.
    share = max(0, budget - fixed) // len(results) - 2 * context.MESSAGE_OVERHEAD_TOKENS
    keep = max(0, int(share * window.per_token / window.calibration.ratio) - len(_TRUNCATED_NOTE) - _ID_SLACK)
    out: list[Message] = []
    cut = 0
    for message in unit:
        content = str(message.get("content") or "")
        if message.get("role") == "tool" and len(content) > keep:
            message = {**message, "content": content[:keep] + _TRUNCATED_NOTE}
            cut += 1
        out.append(message)
    return out, cut


def _split(
    units: list[list[Message]], budget: int, window: Window, pinned: Message | None
) -> tuple[list[list[Message]], list[list[Message]], int]:
    """Return (head, tail, truncated): the longest suffix of units that fits `budget` is the tail.

    The pinned request is counted in the fixed part, so it is free here. When not
    even the newest unit fits, its tool results are cut so the model still sees them.
    """
    used = 0
    start = len(units)
    for index in range(len(units) - 1, -1, -1):
        cost = window.measure([m for m in units[index] if m is not pinned])
        if used + cost > budget:
            break
        used += cost
        start = index
    if start == len(units) and units and units[-1][0] is not pinned:
        newest, cut = _truncate_results(units[-1], budget, window)
        if cut and window.measure(newest) <= budget:
            return units[:-1], [newest], cut
    return units[:start], units[start:], 0


def _render(head: Sequence[Message], pinned: Message | None) -> str:
    """Plain text of the messages being summarised, for the summariser to read."""
    lines: list[str] = []
    for message in head:
        if message is pinned:
            lines.append("user (the latest request, kept verbatim after this summary): " + str(message["content"]))
            continue
        role = str(message.get("role"))
        if message.get("content"):
            lines.append(f"{role}: {message['content']}")
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            lines.append(f"assistant called {function.get('name')}({function.get('arguments')})")
    return "\n".join(lines)


async def _summarise_part(asked: list[Message], max_tokens: int, options: dict[str, Any] | None) -> str:
    """One summariser call with no tools. Raises ModelError."""
    out: list[str] = []
    async for delta in model_client.generate(
        asked, None, source="background", options={**(options or {}), "max_tokens": max_tokens}
    ):
        if isinstance(delta, model_client.TextDelta):
            out.append(delta.text)
    return "".join(out).strip()


def _chunk_chars(window: Window, so_far: str, max_tokens: int) -> int:
    """How many characters of session text the next summariser call may carry and still fit."""
    own = context.capacity_from(
        window.capacity.limit, max_tokens, window.capacity.safety_margin, context.OUTPUT_FRACTION_CEILING
    )
    frame = [
        {"role": "system", "content": prompts.SUMMARY_SYSTEM},
        {"role": "user", "content": prompts.summary_request(so_far, "")},
    ]
    spare = own.usable - window.measure(frame)
    return int(max(0, spare) * window.per_token / window.calibration.ratio)


async def summarise(text: str, window: Window, max_tokens: int, options: dict[str, Any] | None = None) -> str:
    """Summarise `text` in chunks, each call sized to fit the window; never raises ModelError.

    A part that cannot be summarised (a failed call, or no room left) leaves a
    marker instead, so a compaction never ends a run.
    """
    summary = ""
    position = 0
    while position < len(text):
        size = _chunk_chars(window, summary, max_tokens)
        if size < MIN_CHUNK_CHARS:
            summary += f"\n[{len(text) - position} chars of earlier session could not be summarised]"
            break
        part = text[position : position + size]
        position += len(part)
        asked = [
            {"role": "system", "content": prompts.SUMMARY_SYSTEM},
            {"role": "user", "content": prompts.summary_request(summary, part)},
        ]
        try:
            summary = await _summarise_part(asked, max_tokens, options) or summary
        except ModelError as e:
            logger.warning("compaction summary call failed (%s); a marker stands in", e.kind)
            summary += f"\n[{len(part)} chars of earlier session could not be summarised]"
    return summary.strip()


def _summary_tokens(window: Window, room: int, level: int) -> int:
    """The summary's output allowance: its configured cap, halved per retry, within the room left."""
    return max(MIN_SUMMARY_TOKENS, min(window.summary_max_tokens >> level, room // 2))


async def compact(
    messages: list[Message],
    tools: Sequence[dict[str, Any]] | None,
    window: Window,
    *,
    pinned: Message | None = None,
    level: int = 0,
    options: dict[str, Any] | None = None,
) -> Compacted | None:
    """Compact `messages` toward `window.target(level)`, or return None when nothing can move.

    Keeps the system message and `pinned` (the latest user request) verbatim and
    in place; summarises the oldest messages; returns a NEW list.
    """
    has_system = bool(messages) and messages[0].get("role") == "system"
    system = messages[:1] if has_system else []
    body = messages[1:] if has_system else list(messages)
    pinned = pinned if any(m is pinned for m in body) else None
    fixed = window.measure([*system, *([pinned] if pinned else [])], tools)
    room = max(0, window.target(level) - fixed)
    summary_tokens = _summary_tokens(window, room, level)
    head, tail, truncated = _split(_units(body), room - summary_tokens, window, pinned)
    head_messages = [m for unit in head for m in unit]
    if not [m for m in head_messages if m is not pinned] and not truncated:
        return None
    rebuilt = [*system]
    if [m for m in head_messages if m is not pinned]:
        text = _render(head_messages, pinned)
        summary = await summarise(text, window, summary_tokens, options)
        rebuilt.append({"role": "user", "content": prompts.compacted_context(summary)})
    if pinned is not None and any(m is pinned for m in head_messages):
        rebuilt.append(pinned)
    rebuilt.extend(m for unit in tail for m in unit)
    summarised = sum(1 for m in head_messages if m is not pinned)
    return Compacted(messages=rebuilt, summarised=summarised, truncated=truncated)
