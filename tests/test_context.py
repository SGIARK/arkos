"""Capacity arithmetic, the request estimate, and calibration from provider usage."""

import json

from model_module import context


def test_capacity_from_clamps_an_output_reserve_above_the_limit():
    """max_tokens 8192 against a 7823-token serving cap must still leave room for input."""
    cap = context.capacity_from(7823, 8192, 256, 0.25)

    assert cap.output_reserve == int(7823 * 0.25)
    assert cap.output_reserve < cap.limit
    assert cap.usable == 7823 - cap.output_reserve - 256
    assert cap.usable > 0


def test_capacity_from_keeps_max_tokens_when_the_window_is_large():
    cap = context.capacity_from(40960, 8192, 256, 0.25)

    assert cap.output_reserve == 8192
    assert cap.usable == 40960 - 8192 - 256


def test_capacity_from_an_absurd_fraction_still_leaves_input_room():
    cap = context.capacity_from(1000, 5000, 0, 5.0)

    assert cap.output_reserve <= int(1000 * context.OUTPUT_FRACTION_CEILING)
    assert cap.usable > 0


def test_capacity_from_caps_the_margin_at_a_tenth_of_the_window():
    assert context.capacity_from(1000, 100, 5000, 0.25).safety_margin == 100


def test_capacity_from_an_unknown_limit_is_unbudgeted():
    assert context.capacity_from(0, 8192, 256, 0.25).usable == 0


def test_estimate_tokens_counts_the_system_prompt():
    bare = [{"role": "user", "content": "hi"}]
    with_system = [{"role": "system", "content": "s" * 4000}, *bare]

    assert context.estimate_tokens(with_system, per_token=4) - context.estimate_tokens(bare, per_token=4) >= 1000


def test_estimate_tokens_counts_the_tool_specs_and_their_preamble():
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "grep", "description": "d" * 400, "parameters": {}}}]

    added = context.estimate_tokens(messages, tools, per_token=4) - context.estimate_tokens(messages, per_token=4)

    assert added >= len(json.dumps(tools, separators=(",", ":"))) // 4 - 1 + context.TOOLS_PREAMBLE_TOKENS


def test_estimate_tokens_counts_tool_call_arguments_and_template_overhead():
    call = {"id": "c1", "type": "function", "function": {"name": "grep", "arguments": "a" * 400}}
    messages = [{"role": "assistant", "content": None, "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1"}]

    estimate = context.estimate_tokens(messages, per_token=4)

    assert estimate >= 100 + 2 * context.MESSAGE_OVERHEAD_TOKENS


def test_calibration_observe_scales_later_estimates():
    calibration = context.Calibration()

    calibration.observe(100, 150)

    assert calibration.apply(200) == 300


def test_calibration_observe_never_relaxes_below_the_raw_estimate():
    calibration = context.Calibration()

    calibration.observe(100, 40)

    assert calibration.apply(200) == 200


def test_calibration_observe_ignores_missing_usage():
    calibration = context.Calibration()

    calibration.observe(100, None)

    assert calibration.ratio == 1.0
