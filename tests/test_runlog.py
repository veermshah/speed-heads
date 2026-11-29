from speed_heads.runlog import RunMeta, append_jsonl, config_hash, read_jsonl


def test_config_hash_is_order_independent():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_runmeta_records_seed_and_config(tmp_path):
    meta = RunMeta(kind="test", config={"lr": 1e-4}, seed=42).to_dict()
    assert meta["seed"] == 42 and meta["config"] == {"lr": 1e-4}
    assert len(meta["config_hash"]) == 16 and meta["git_sha"]
    p = tmp_path / "x" / "log.jsonl"
    append_jsonl(p, meta)
    assert read_jsonl(p)[0]["run_id"] == meta["run_id"]


def test_repair_jsonl_cuts_only_a_partial_tail(tmp_path):
    from speed_heads.runlog import read_jsonl, repair_jsonl

    p = tmp_path / "out.jsonl"
    assert repair_jsonl(p) == 0  # missing file
    p.write_text('{"id": 1}\n{"id": 2}\n{"id": 3, "tur')
    assert repair_jsonl(p) == len('{"id": 3, "tur')
    assert [r["id"] for r in read_jsonl(p)] == [1, 2]
    assert repair_jsonl(p) == 0
