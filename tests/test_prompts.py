import pytest

from speed_heads.data.prompts import MixConfig, build_prompt_set, extract_prompt, get_path


def chat_rows(n):
    return [
        {
            "messages": [
                {"role": "user", "content": f"Chat question number {i}, please explain."},
                {"role": "assistant", "content": "answer"},
            ]
        }
        for i in range(n)
    ]


def code_rows(n):
    return [{"problem": f"Write code for task {i} in Python."} for i in range(n)]


EVAL_ROWS = [{"question": "Chat question number 3, please explain."}]

DATA = {
    ("org/chat", "train"): chat_rows(50),
    ("org/code", "train"): code_rows(50),
    ("org/eval", "test"): EVAL_ROWS,
}


def loader(hf_id, config, split, revision, field):
    return DATA[(hf_id, split)]


def cfg_dict(**over):
    d = {
        "seed": 7,
        "total_prompts": 30,
        "sources": [
            {
                "name": "chat",
                "hf_id": "org/chat",
                "split": "train",
                "prompt_field": "messages",
                "format": "messages",
                "domain": "chat",
                "count": 20,
                "license": "MIT",
            },
            {
                "name": "code",
                "hf_id": "org/code",
                "split": "train",
                "prompt_field": "problem",
                "format": "single",
                "domain": "code",
                "count": 10,
                "license": "Apache-2.0",
            },
        ],
        "exclude": [{"hf_id": "org/eval", "split": "test", "field": "question"}],
    }
    d.update(over)
    return d


def test_build_is_deterministic_and_decontaminated():
    cfg = MixConfig.from_dict(cfg_dict())
    a, manifest = build_prompt_set(cfg, loader)
    b, _ = build_prompt_set(cfg, loader)
    assert [p["id"] for p in a] == [p["id"] for p in b]
    assert len(a) == 30
    assert manifest["domains"] == {"chat": 20, "code": 10}
    assert all("number 3," not in p["prompt"] for p in a)


def test_seed_changes_selection():
    a, _ = build_prompt_set(MixConfig.from_dict(cfg_dict()), loader)
    b, _ = build_prompt_set(MixConfig.from_dict(cfg_dict(seed=8)), loader)
    assert {p["id"] for p in a} != {p["id"] for p in b}


def test_counts_must_sum_to_total():
    with pytest.raises(ValueError, match="sum to"):
        MixConfig.from_dict(cfg_dict(total_prompts=31))


def test_unclear_license_rejected():
    d = cfg_dict()
    d["sources"][0]["license"] = "unknown"
    with pytest.raises(ValueError, match="license"):
        MixConfig.from_dict(d)


def test_not_enough_usable_prompts_is_an_error():
    d = cfg_dict(total_prompts=70)
    d["sources"][1]["count"] = 50
    d["sources"][0]["count"] = 20
    d["sources"][1]["min_chars"] = 10_000
    with pytest.raises(ValueError, match="only 0 usable"):
        build_prompt_set(MixConfig.from_dict(d), loader)


def test_extract_prompt_variants():
    sharegpt = {"conversations": [{"from": "human", "value": "hi there"}]}
    assert extract_prompt(sharegpt, "messages", "conversations") == "hi there"
    assert extract_prompt({"a": {"b": ["x", "y"]}}, "single", "a.b.1") == "y"
    assert (
        extract_prompt(
            {"messages": [{"role": "assistant", "content": "x"}]}, "messages", "messages"
        )
        is None
    )
    assert get_path({"a": [{"b": 3}]}, "a.0.b") == 3
