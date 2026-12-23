from speed_heads.cli import check_equality
from speed_heads.eval.equality import compare_runs, first_divergence
from speed_heads.runlog import append_jsonl


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([1, 2], [1, 2, 3]) == 2


def test_all_equal_passes():
    runs = [{"id": "a", "token_ids": [1, 2]}, {"id": "b", "token_ids": [3]}]
    r = compare_runs(runs, list(reversed(runs)))
    assert r.passed and r.exact_rate == 1.0


def test_mismatch_classified_by_top2_gap():
    base = [
        {"id": "tie", "token_ids": [1, 2, 3], "top2_gap": [5.0, 0.0002, 4.0]},
        {"id": "real", "token_ids": [1, 2, 3], "top2_gap": [5.0, 3.0, 4.0]},
    ]
    cand = [{"id": "tie", "token_ids": [1, 7, 3]}, {"id": "real", "token_ids": [1, 8, 3]}]
    r = compare_runs(base, cand, tie_eps=1e-3)
    assert not r.passed
    assert r.exact == 0 and len(r.mismatches) == 2
    by_id = {m.id: m for m in r.mismatches}
    assert by_id["tie"].near_tie and not by_id["real"].near_tie
    assert r.near_tie_mismatches == 1


def test_missing_ids_fail():
    r = compare_runs(
        [{"id": "a", "token_ids": [1]}, {"id": "b", "token_ids": [2]}],
        [{"id": "a", "token_ids": [1]}],
    )
    assert r.missing_in_candidate == ["b"] and not r.passed


def test_cli_exit_codes(tmp_path):
    b, c = tmp_path / "b.jsonl", tmp_path / "c.jsonl"
    append_jsonl(b, {"id": "x", "token_ids": [1, 2]})
    append_jsonl(c, {"id": "x", "token_ids": [1, 2]})
    assert check_equality(["--baseline", str(b), "--candidate", str(c)]) == 0
    append_jsonl(c, {"id": "y", "token_ids": [3]})
    assert check_equality(["--baseline", str(b), "--candidate", str(c)]) == 1


def test_subset_compares_only_candidate_ids():
    base = [{"id": "a", "token_ids": [1]}, {"id": "b", "token_ids": [2]}]
    cand = [{"id": "b", "token_ids": [2]}]
    assert not compare_runs(base, cand).passed  # "a" missing
    r = compare_runs(base, cand, candidate_subset=True)
    assert r.passed and r.total == 1
    extra = compare_runs(base, cand + [{"id": "z", "token_ids": [3]}], candidate_subset=True)
    assert not extra.passed and extra.extra_in_candidate == ["z"]


def test_compare_bench_texts():
    import pytest

    from speed_heads.eval.equality import compare_bench_texts

    base = {"generated_texts": ["a", "b", "c"], "input_lens": [3, 4, 5], "errors": ["", "", ""]}
    cand = {"generated_texts": ["a", "x", ""], "input_lens": [3, 4, 5], "errors": ["", "", "boom"]}
    r = compare_bench_texts(base, cand)
    assert (r.total, r.exact, r.errors, r.mismatched_indices) == (2, 1, 1, [1])
    with pytest.raises(ValueError, match="input_lens"):
        compare_bench_texts(base, {**cand, "input_lens": [3, 4, 6]})
    with pytest.raises(ValueError, match="save-detailed"):
        compare_bench_texts({}, cand)
