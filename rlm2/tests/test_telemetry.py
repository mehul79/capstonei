"""Tests for Phase 0.1 telemetry additions (no real LM required).

Covers the two telemetry items added to measure the pruning opportunities:
  1. Duplicate-sub-call counter on LMHandler  -> UsageSummary.duplicate_subcalls
  2. Cached-token accounting on ModelUsageSummary.cached_input_tokens

Run just this file:
    cd rlm && ../venv/Scripts/python.exe -m pytest tests/test_telemetry.py -v
"""

from rlm.core.comms_utils import LMRequest, send_lm_request, send_lm_request_batched
from rlm.core.lm_handler import LMHandler
from rlm.core.types import ModelUsageSummary, UsageSummary
from tests.mock_lm import MockLM


# ---------------------------------------------------------------------------
# 1. Cached-token field survives to_dict / from_dict on the usage types.
# ---------------------------------------------------------------------------
def test_cached_input_tokens_roundtrip():
    m = ModelUsageSummary(
        total_calls=2, total_input_tokens=100, total_output_tokens=20, cached_input_tokens=64
    )
    assert m.to_dict()["cached_input_tokens"] == 64
    assert ModelUsageSummary.from_dict(m.to_dict()).cached_input_tokens == 64


def test_usage_summary_aggregates_and_serializes_telemetry():
    u = UsageSummary(
        model_usage_summaries={
            "gpt-5": ModelUsageSummary(1, 100, 20, cached_input_tokens=40),
            "gpt-5-mini": ModelUsageSummary(1, 50, 10, cached_input_tokens=24),
        },
        duplicate_subcalls=3,
        duplicate_subcall_input_tokens=300,
    )
    assert u.total_cached_input_tokens == 64  # 40 + 24
    d = u.to_dict()
    assert d["cached_input_tokens"] == 64
    assert d["duplicate_subcalls"] == 3
    assert d["duplicate_subcall_input_tokens"] == 300
    # duplicate fields survive a round-trip
    back = UsageSummary.from_dict(d)
    assert back.duplicate_subcalls == 3
    assert back.duplicate_subcall_input_tokens == 300


# ---------------------------------------------------------------------------
# 2. record_subcall dedup logic in isolation (unit level, no socket server).
# ---------------------------------------------------------------------------
def test_record_subcall_counts_only_repeats():
    mock = MockLM()
    handler = LMHandler(client=mock)  # constructed, not started; we call the method directly
    handler.record_subcall("gpt-5", "label chunk A", 50)  # first sight
    handler.record_subcall("gpt-5", "label chunk B", 50)  # first sight
    handler.record_subcall("gpt-5", "label chunk A", 50)  # repeat  -> +1, +50
    handler.record_subcall("gpt-5", "label chunk A", 50)  # repeat  -> +1, +50
    handler.record_subcall("gpt-5-mini", "label chunk A", 10)  # different model -> first sight
    assert handler.duplicate_subcalls == 2
    assert handler.duplicate_subcall_input_tokens == 100


# ---------------------------------------------------------------------------
# 3. End-to-end: duplicates dispatched through the real socket handler show up
#    in get_usage_summary() -- the exact object RLM.completion() returns.
# ---------------------------------------------------------------------------
def test_duplicates_surface_through_handler_usage_summary():
    mock = MockLM()  # echoes; every call "succeeds"
    with LMHandler(client=mock) as handler:
        send_lm_request(handler.address, LMRequest(prompt="same prompt"))
        send_lm_request(handler.address, LMRequest(prompt="same prompt"))  # duplicate
        send_lm_request(handler.address, LMRequest(prompt="other prompt"))
        usage = handler.get_usage_summary()
    assert usage.duplicate_subcalls == 1  # only the 2nd "same prompt" is a repeat
    assert usage.to_dict()["duplicate_subcalls"] == 1


def test_batched_duplicates_surface_through_handler():
    mock = MockLM()
    with LMHandler(client=mock, batch_max_concurrent=4) as handler:
        # 5 prompts, "dup" appears 3x -> 2 of them are repeats
        send_lm_request_batched(handler.address, ["dup", "a", "dup", "b", "dup"])
        usage = handler.get_usage_summary()
    assert usage.duplicate_subcalls == 2
