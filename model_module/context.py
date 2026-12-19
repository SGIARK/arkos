"""How much input one request may carry, and how big a request is.

There is no tokenizer for the served model, so sizes are a character estimate
corrected by what the provider reports: every streamed call ends with
`usage.prompt_tokens`, and `Calibration` turns that into a ratio the next
estimate is scaled by.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from config_module.loader import cfg as _cfg

# Template tokens around each message (role header, end marker, separators).
MESSAGE_OVERHEAD_TOKENS = 6
# The chat template's tool preamble ("You may call one or more functions..."),
# paid once per request that carries tools.
TOOLS_PREAMBLE_TOKENS = 160
# The assistant header the template opens the reply with.
REPLY_PRIMER_TOKENS = 4

DEFAULT_CHARS_PER_TOKEN = 4
DEFAULT_SAFETY_MARGIN_TOKENS = 256
# The output reserve may never take more than this share of the context limit,
# so a `max_tokens` larger than the serving cap cannot leave no room for input.
DEFAULT_MAX_OUTPUT_FRACTION = 0.25
OUTPUT_FRACTION_CEILING = 0.9

# A calibration ratio below one would let a pessimistic estimate relax the
# budget, which is how an overflow sneaks in; above the ceiling the provider's
# number is more likely a reporting quirk than a tokenizer.
_MIN_RATIO = 1.0
_MAX_RATIO = 4.0


@dataclass(frozen=True, slots=True)
class Capacity:
    """The token arithmetic for one request.

    `usable` is what the INPUT may occupy: the context limit less the output
    reserve less a safety margin for estimate error.
    """

    limit: int
    output_reserve: int
    safety_margin: int

    @property
    def usable(self) -> int:
        return max(0, self.limit - self.output_reserve - self.safety_margin)


def capacity_from(limit: int, max_tokens: int, safety_margin: int, max_output_fraction: float) -> Capacity:
    """Build a Capacity, clamping the output reserve so it can never consume the limit.

    A limit of zero or less means "unknown", and yields a usable capacity of zero,
    which callers read as "do not budget".
    """
    limit = max(0, int(limit))
    fraction = min(max(float(max_output_fraction), 0.0), OUTPUT_FRACTION_CEILING)
    reserve = max(1, min(int(max_tokens), int(limit * fraction))) if limit else max(1, int(max_tokens))
    margin = max(0, min(int(safety_margin), limit // 10))
    return Capacity(limit=limit, output_reserve=reserve, safety_margin=margin)


def capacity() -> Capacity:
    """The configured capacity: `llm.context_window`, `llm.max_tokens`, `context.*`."""
    return capacity_from(
        int(_cfg("llm.context_window", 0)),
        int(_cfg("llm.max_tokens", 8192)),
        int(_cfg("context.safety_margin_tokens", DEFAULT_SAFETY_MARGIN_TOKENS)),
        float(_cfg("context.max_output_fraction", DEFAULT_MAX_OUTPUT_FRACTION)),
    )


def chars_per_token() -> int:
    """The estimate's characters-per-token ratio, at least one."""
    return max(1, int(_cfg("context.chars_per_token", DEFAULT_CHARS_PER_TOKEN)))


def _content_chars(content: Any) -> int:
    """Characters of a message's content, string or list of parts."""
    # Any: OpenAI-shape content is a str, a list of part dicts, or None.
    if isinstance(content, list):
        return sum(len(str(part.get("text") or "")) if isinstance(part, dict) else len(str(part)) for part in content)
    return len(str(content or ""))


def message_chars(message: dict[str, Any]) -> int:
    """Characters one message puts on the wire: content, tool calls and their ids."""
    chars = _content_chars(message.get("content")) + len(str(message.get("tool_call_id") or ""))
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        chars += len(str(call.get("id") or ""))
        chars += len(str(function.get("name") or "")) + len(str(function.get("arguments") or ""))
    return chars


def estimate_tokens(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    *,
    per_token: int | None = None,
) -> int:
    """Estimate a request's input tokens: messages, template overhead and tool specs."""
    per_token = per_token or chars_per_token()
    chars = sum(message_chars(m) for m in messages)
    overhead = MESSAGE_OVERHEAD_TOKENS * len(messages) + REPLY_PRIMER_TOKENS
    if tools:
        chars += len(json.dumps(list(tools), separators=(",", ":")))
        overhead += TOOLS_PREAMBLE_TOKENS
    return chars // per_token + overhead


@dataclass(slots=True)
class Calibration:
    """Scales the character estimate by what the provider actually counted."""

    ratio: float = _MIN_RATIO

    def observe(self, estimated: int, prompt_tokens: Any) -> None:
        """Record one call: the estimate for what was sent, and the provider's count."""
        # Any: usage arrives as an untyped dict, and SGLang sends some fields as None.
        if not isinstance(prompt_tokens, int) or prompt_tokens <= 0 or estimated <= 0:
            return
        self.ratio = min(_MAX_RATIO, max(_MIN_RATIO, prompt_tokens / estimated))

    def widen(self, factor: float) -> None:
        """Distrust the estimate more, after the provider refused a request it allowed."""
        self.ratio = min(_MAX_RATIO, max(_MIN_RATIO, self.ratio * factor))

    def apply(self, estimated: int) -> int:
        return int(estimated * self.ratio)
