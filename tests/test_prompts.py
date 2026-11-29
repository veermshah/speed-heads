import pytest

from speed_heads.data.prompts import MixConfig, build_prompt_set, row_passes


def chat_rows(n):
    rows = []
    for i in range(n):
        rows.append(
            {
                "language": "English" if i % 5 else "Chinese",
                "conversation": [
                    {"role": "user", "content": f"Chat question number {i}, please explain."},
                    {"role": "assistant", "content": "answer"},
                    {"role": "user", "content": f"Follow-up {i}?"},
                ],
            }
        )
    return rows


def code_rows(n):
    return [
        {"input": f"Write code for task {i} in Python.", "domain": "generic" if i % 2 else "algo"}
        for i in range(n)
    ]


def tool_rows(n):
    return [
        {
            "messages": [
                {"role": "system", "content": "You are a CLI agent."},
                {"role": "user", "content": f"List files in dir {i}."},
            ],
            "tools": '[{"name": "bash"}]',
        }
        for i in range(n)
    ]


EVAL_GSM = [{"question": "Chat question number 3, please explain."}]
EVAL_HE = [
    {"prompt": "def has_close_elements(numbers):\n    pass", "entry_point": "has_close_elements"}
]

DATA = {
    ("org/chat", "train"): chat_rows(60),
    ("org/code", "train"): code_rows(60) + [{"input": "def has_close_elements(x): return 1"}],
    ("org/tools", "train"): tool_rows(30),
    ("org/gsm", "test"): EVAL_GSM,
    ("org/he", "test"): EVAL_HE,
}


def loader(hf_id, config, split, revision, streaming):
    return iter(DATA[(hf_id, split)])  # iterator: must work with a single pass


def cfg_dict(**over):
    d = {
        "seed": 7,
        "total_prompts": 40,
        "sources": [
            {
                "name": "chat",
                "hf_id": "org/chat",
                "split": "train",
                "prompt_field": "conversation[role=user][*].content",
                "turns": "first_user",
                "filters": {"language": "english"},
                "domain": "chat",
                "count": 15,
                "license": "ODC-BY-1.0",
            },
            {
                "name": "chat_multi",
                "hf_id": "org/chat",
                "split": "train",
                "prompt_field": "conversation[role=user][*].content",
                "turns": "replay",
                "filters": {"language": "english", "turn_min": 2},
                "domain": "chat",
                "count": 5,
                "license": "ODC-BY-1.0",
            },
            {
                "name": "code",
                "hf_id": "org/code",
                "split": "train",
                "prompt_field": "input",
                "quota": {"field": "domain", "counts": {"generic": 6, "*": 4}},
                "domain": "code",
                "count": 10,
                "license": "CC-BY-4.0",
            },
            {
                "name": "tools",
                "hf_id": "org/tools",
                "split": "train",
                "prompt_field": "messages[role=user][0].content",
                "system_field": "messages[role=system][0].content",
                "tools_field": "tools",
                "domain": "code",
                "count": 10,
                "license": "CC-BY-4.0",
            },
        ],
        "exclude": [
            {"hf_id": "org/gsm", "split": "test", "field": "question"},
            {
                "hf_id": "org/he",
                "split": "test",
                "field": "prompt",
                "entry_point_field": "entry_point",
            },
        ],
    }
    d.update(over)
    return d


def test_build_is_deterministic_and_decontaminated():
    cfg = MixConfig.from_dict(cfg_dict())
    a, manifest = build_prompt_set(cfg, loader)
    b, _ = build_prompt_set(cfg, loader)
    assert [p["id"] for p in a] == [p["id"] for p in b]
    assert len(a) == 40
    assert manifest["domains"] == {"chat": 20, "code": 20}
    assert all("number 3," not in p["prompt"] for p in a)
    assert all("has_close_elements" not in p["prompt"] for p in a)


def test_replay_keeps_all_user_turns_and_dedups_across_sources():
    prompts, _ = build_prompt_set(MixConfig.from_dict(cfg_dict()), loader)
    multi = [p for p in prompts if p["source"] == "chat_multi"]
    assert all(len(p["user_turns"]) == 2 for p in multi)
    single = [p for p in prompts if p["source"] == "chat"]
    assert all(len(p["user_turns"]) == 1 for p in single)


def test_filters_quota_and_tools():
    prompts, manifest = build_prompt_set(MixConfig.from_dict(cfg_dict()), loader)
    assert manifest["sources"]["code"]["per_bucket"] == {"generic": 6, "*": 4}
    tool = next(p for p in prompts if p["source"] == "tools")
    assert tool["system"] == "You are a CLI agent." and tool["tools"] == [{"name": "bash"}]
    assert manifest["sources"]["chat"]["filtered"] == 12  # every fifth row is Chinese


def test_seed_changes_selection():
    a, _ = build_prompt_set(MixConfig.from_dict(cfg_dict()), loader)
    b, _ = build_prompt_set(MixConfig.from_dict(cfg_dict(seed=8)), loader)
    assert {p["id"] for p in a} != {p["id"] for p in b}


def test_config_validation():
    with pytest.raises(ValueError, match="sum to"):
        MixConfig.from_dict(cfg_dict(total_prompts=41))
    d = cfg_dict()
    d["sources"][0]["license"] = "unknown"
    with pytest.raises(ValueError, match="license"):
        MixConfig.from_dict(d)
    d = cfg_dict()
    d["sources"][0]["typo_key"] = 1
    with pytest.raises(ValueError, match="unknown keys"):
        MixConfig.from_dict(d)


def test_not_enough_usable_prompts_is_an_error():
    d = cfg_dict()
    d["sources"][3]["min_chars"] = 10_000
    with pytest.raises(ValueError, match="only 0 usable"):
        build_prompt_set(MixConfig.from_dict(d), loader)


def test_row_passes_operators():
    row = {"src": "olympiads", "tag": {"math_v0.1": {"math": True}}, "x": None}
    assert row_passes(row, {"src_in": ["cn_k12", "olympiads"]})
    assert not row_passes(row, {"src_in": ["gsm8k"]})
    assert row_passes(row, {"any_of": {"tag.math_v0.1.math": True, "nope": 1}})
    assert row_passes(row, {"x": None})


def test_same_conversation_not_used_by_two_sources():
    prompts, _ = build_prompt_set(MixConfig.from_dict(cfg_dict()), loader)
    firsts = [p["user_turns"][0] for p in prompts if p["source"].startswith("chat")]
    assert len(firsts) == len(set(firsts))


def test_wrong_tools_path_fails_loudly():
    d = cfg_dict()
    d["sources"][3]["tools_field"] = "tool_specs"  # wrong column
    with pytest.raises(ValueError, match="tools_field"):
        build_prompt_set(MixConfig.from_dict(d), loader)


def test_seeded_sample_spans_sources_and_nests():
    from speed_heads.data.prompts import seeded_sample

    rows = [{"id": f"{src}-{i}", "source": src} for src in "abcd" for i in range(50)]
    small, big = seeded_sample(rows, 20, seed=1), seeded_sample(rows, 60, seed=1)
    assert len(small) == 20 and len({r["source"] for r in small}) == 4
    assert all(r in big for r in small)
    assert [rows.index(r) for r in big] == sorted(rows.index(r) for r in big)
    assert seeded_sample(rows, 20, seed=1) == small != seeded_sample(rows, 20, seed=2)
    assert seeded_sample(rows, 999) == rows


def test_normalize_tools_converts_opencode_shape():
    from speed_heads.data.prompts import normalize_tools

    schema = {"type": "object", "properties": {"cmd": {"type": "string"}}}
    openai = {"type": "function", "function": {"name": "read", "parameters": {}}}
    out = normalize_tools(
        [{"id": "bash", "description": "run", "inputSchema": {"jsonSchema": schema}}, openai]
    )
    assert out[0] == {
        "type": "function",
        "function": {"name": "bash", "description": "run", "parameters": schema},
    }
    assert out[1] is openai
    assert normalize_tools(None) is None
