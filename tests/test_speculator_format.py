from speed_heads.data.speculator_format import to_speculator_rows

REC = {
    "id": "wc-1",
    "source": "wildchat_en",
    "domain": "chat",
    "thinking": True,
    "turns": [
        {"input_token_ids": [1, 2, 3], "output_token_ids": list(range(10, 40))},
        {"input_token_ids": list(range(100, 140)), "output_token_ids": list(range(50, 70))},
    ],
}


def test_one_row_per_turn_with_loss_on_outputs_only():
    rows, stats = to_speculator_rows([REC], seq_length=1000, min_valid_tokens=4)
    assert [r["id"] for r in rows] == ["wc-1-t0", "wc-1-t1"]
    r0 = rows[0]
    assert r0["input_ids"][:3] == [1, 2, 3] and len(r0["input_ids"]) == 33
    assert r0["loss_mask"] == [0, 0, 0] + [1] * 30
    assert stats == {"records": 1, "turns": 2, "rows": 2, "truncated": 0, "trainable_tokens": 50}


def test_truncation_and_drops():
    rows, stats = to_speculator_rows([REC], seq_length=45, min_valid_tokens=4)
    # turn 0: 3 prompt + 30 output fits; turn 1: 40 prompt leaves 5 output tokens, truncated
    assert len(rows) == 2 and rows[1]["truncated"] and sum(rows[1]["loss_mask"]) == 5
    rows, _ = to_speculator_rows([REC], seq_length=42, min_valid_tokens=4)
    assert [r["id"] for r in rows] == ["wc-1-t0"]  # turn 1 context too long
    assert all(len(r["input_ids"]) == len(r["loss_mask"]) <= 42 for r in rows)


def test_token_budget_is_seeded_nested_and_respected():
    from speed_heads.data.speculator_format import BYTES_PER_TOKEN_NANBEIGE, within_token_budget

    rows = [
        {"id": f"r{i}", "input_ids": [0] * (10 + i), "domain": "chat" if i % 2 else "code"}
        for i in range(40)
    ]
    small, s = within_token_budget(rows, 200, seed=1)
    big, b = within_token_budget(rows, 400, seed=1)
    assert s["total_tokens"] <= 200 and b["total_tokens"] <= 400
    assert {r["id"] for r in small} <= {r["id"] for r in big}
    assert within_token_budget(rows, 200, seed=1)[0] == small
    assert s["est_hidden_state_bytes"] == s["total_tokens"] * BYTES_PER_TOKEN_NANBEIGE
    assert sum(s["tokens_by_domain"].values()) == s["total_tokens"]
