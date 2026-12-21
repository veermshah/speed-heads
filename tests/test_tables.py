import pytest

from speed_heads.cli import make_tables
from speed_heads.report.tables import add_speedups, markdown_table
from speed_heads.runlog import append_jsonl

BASE = {"hardware": "spark", "dataset": "mtbench", "batch_size": 1, "precision": "bf16"}


def rec(**kw):
    return {**BASE, **kw}


def test_speedup_against_matching_baseline_only():
    rows = add_speedups(
        [
            rec(method="baseline", output_tok_s=10.0, mean_tpot_ms=100.0),
            rec(method="eagle3", num_speculative_tokens=3, output_tok_s=25.0, mean_tpot_ms=40.0),
            rec(method="eagle3", num_speculative_tokens=3, output_tok_s=30.0, batch_size=4),
        ]
    )
    spec = [r for r in rows if r["method"] == "eagle3"]
    assert spec[0]["speedup"] == pytest.approx(2.5)
    assert spec[0]["tpot_speedup"] == pytest.approx(2.5)
    assert spec[1]["speedup"] is None  # no batch-4 baseline


def test_duplicate_baselines_rejected():
    with pytest.raises(ValueError, match="multiple baseline"):
        add_speedups([rec(method="baseline", output_tok_s=1.0)] * 2)


def test_markdown_table_and_cli(tmp_path):
    p = tmp_path / "r.jsonl"
    append_jsonl(
        p,
        rec(
            method="eagle3",
            num_speculative_tokens=5,
            output_tok_s=21.0,
            acceptance_length=3.2,
            equality_exact_rate=1.0,
        ),
    )
    append_jsonl(p, rec(method="baseline", output_tok_s=10.0))
    md = markdown_table([rec(method="baseline", output_tok_s=10.0)])
    assert md.startswith("| Hardware |")
    out = tmp_path / "t.md"
    assert make_tables(["--results", str(tmp_path / "*.jsonl"), "--out", str(out)]) == 0
    lines = out.read_text().splitlines()
    assert "baseline" in lines[2] and "eagle3" in lines[3]  # baseline row first
    assert "| 2.10 |" in lines[3]


def test_baseline_with_different_settings_is_not_used():
    rows = add_speedups(
        [
            rec(method="baseline", output_tok_s=10.0, output_len=256),
            rec(method="eagle3", num_speculative_tokens=3, output_tok_s=20.0, output_len=1024),
        ]
    )
    assert rows[1]["speedup"] is None


def test_merge_equality_and_labels():
    from speed_heads.report.tables import merge_equality

    rows = [
        rec(method="baseline", output_tok_s=10.0, num_prompts=16),
        rec(
            method="eagle3",
            method_label="eagle3-sched",
            num_speculative_tokens=5,
            output_tok_s=20.0,
            num_prompts=16,
        ),
    ]
    eq = [
        {
            "hardware": "spark",
            "method_label": "eagle3-sched",
            "dataset": "mtbench",
            "batch_size": 1,
            "num_prompts": 16,
            "exact_rate": 1.0,
        },
        {
            "hardware": "spark",
            "method_label": "eagle3-sched",
            "dataset": "mtbench",
            "batch_size": 1,
            "num_prompts": 16,
            "exact_rate": 0.9375,
        },
    ]
    merged = merge_equality(rows, eq)
    assert "equality_exact_rate" not in merged[0]
    assert merged[1]["equality_exact_rate"] == 0.9375  # worst repeat
    table = markdown_table(merged)
    assert "eagle3-sched" in table and "0.938" in table and "| baseline |" in table
