import pytest

from speed_heads.bench.metrics import SpecSnapshot, parse_prometheus, percentile

BEFORE = """
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="nb"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="nb"} 30.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="nb"} 15.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="nb",position="0"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="nb",position="1"} 5.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="nb",position="2"} 2.0
vllm:num_requests_running{engine="0",model_name="nb"} 0.0
"""

AFTER = """
vllm:spec_decode_num_drafts_total{engine="0",model_name="nb"} 110.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="nb"} 330.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="nb"} 215.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="nb",position="0"} 98.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="nb",position="1"} 75.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="nb",position="2"} 42.0
"""


def test_parse_prometheus_labels():
    samples = parse_prometheus(BEFORE)
    names = {s[0] for s in samples}
    assert "vllm:num_requests_running" in names
    pos = [s for s in samples if s[1].get("position") == "2"]
    assert pos[0][2] == 2.0


def test_delta_acceptance_length():
    delta = SpecSnapshot.from_text(AFTER) - SpecSnapshot.from_text(BEFORE)
    s = delta.summary()
    assert s["drafts"] == 100
    assert s["acceptance_length"] == pytest.approx(1 + 200 / 100)
    assert s["draft_acceptance_rate"] == pytest.approx(200 / 300)
    assert s["acceptance_rate_per_position"] == pytest.approx([0.9, 0.7, 0.4])


def test_no_drafts_gives_none():
    assert SpecSnapshot().summary()["acceptance_length"] is None


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([5], 99) == 5
    with pytest.raises(ValueError):
        percentile([], 50)
