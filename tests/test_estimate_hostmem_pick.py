import pytest

from speed_heads.bench.estimate import bench_seconds, estimate_plan, tok_s
from speed_heads.bench.hostmem import GIB, parse_meminfo, wait_for_memory
from speed_heads.bench.pick import pick_k

EST = {
    "baseline_tok_s": {1: 4.0, 16: 40.0},
    "spec_speedup": {1: 2.0, 16: 1.25},
    "output_fraction": 1.0,
    "server_start_s": 100,
}


def test_tok_s_lookup_falls_back_to_lower_batch():
    assert tok_s(EST, 1, False) == 4.0
    assert tok_s(EST, 4, False) == 4.0  # nearest configured size at or below
    assert tok_s(EST, 16, True) == 50.0


def test_estimate_plan():
    s = bench_seconds(EST, num_prompts=10, output_len=400, batch_size=1, speculative=True)
    assert s == pytest.approx(500.0)
    plan = [
        dict(
            label="baseline",
            speculative=False,
            dataset="d",
            batch_size=1,
            num_prompts=10,
            output_len=400,
            repeats=2,
        ),
        dict(
            label="eagle3-k3",
            speculative=True,
            dataset="d",
            batch_size=1,
            num_prompts=10,
            output_len=400,
            repeats=1,
        ),
    ]
    items, total = estimate_plan(plan, EST)
    assert [i.seconds for i in items] == [2000.0, 500.0]
    assert total == pytest.approx(2500.0 + 2 * 100)


def test_parse_meminfo_and_wait():
    text = "MemTotal:  126000000 kB\nMemAvailable:   99614720 kB\nHugePages_Total: 0\n"
    info = parse_meminfo(text)
    assert info["MemAvailable"] / GIB == pytest.approx(95.0)
    assert info["HugePages_Total"] == 0
    reads = iter([10.0, 50.0, 96.0])
    slept = []
    got = wait_for_memory(
        95, read=lambda: next(reads), sleep=slept.append, log=lambda m: None, poll_s=60
    )
    assert got == 96.0 and slept == [60, 60]
    with pytest.raises(TimeoutError):
        wait_for_memory(
            95, timeout_s=60, read=lambda: 1.0, sleep=lambda s: None, log=lambda m: None, poll_s=60
        )


def rec(method, b, ds, tps, k=None, acc=None, sched=None):
    return {
        "method": method,
        "batch_size": b,
        "dataset": ds,
        "output_tok_s": tps,
        "num_speculative_tokens": k,
        "acceptance_length": acc,
        "spec_schedule": sched,
    }


def test_pick_k_per_batch_and_single():
    rows = []
    for ds in ("a", "b"):
        rows += [rec("baseline", 1, ds, 4.0), rec("baseline", 16, ds, 40.0)]
        rows += [rec("eagle3", 1, ds, 8.0, 3, 2.6), rec("eagle3", 1, ds, 9.0, 5, 3.0)]
        rows += [rec("eagle3", 16, ds, 56.0, 3, 2.6), rec("eagle3", 16, ds, 48.0, 5, 3.0)]
    # a schedule run is ignored by the pick
    rows.append(rec("eagle3", 1, "a", 100.0, 5, None, sched=[[1, 1, 5]]))
    pick = pick_k(rows)
    assert pick["per_batch"][1]["k"] == 5 and pick["per_batch"][16]["k"] == 3
    assert pick["schedule"] == [[1, 1, 5], [2, 16, 3]]
    # geomean over cells: k3 = sqrt(2.0*1.4) > k5 = sqrt(2.25*1.2)
    assert pick["best_single_k"] == 3
    assert pick["mean_acceptance_length_by_k"][5] == pytest.approx(3.0)


def test_pick_k_needs_every_dataset():
    rows = [
        rec("baseline", 1, "a", 4.0),
        rec("baseline", 1, "b", 4.0),
        rec("eagle3", 1, "a", 8.0, 3),
    ]
    with pytest.raises(ValueError, match="every dataset"):
        pick_k(rows)
    with pytest.raises(ValueError, match="no eagle3"):
        pick_k([rec("baseline", 1, "a", 4.0)])
