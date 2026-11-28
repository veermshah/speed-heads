from speed_heads.data.select import select, select_one

WILDCHAT = {
    "language": "English",
    "conversation": [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "second"},
    ],
}

ARENA = {
    "category_tag": {"math_v0.1": {"math": True}},
    "conversation_a": [
        {
            "role": "user",
            "content": [{"type": "image", "image": "x"}, {"type": "text", "text": "solve it"}],
        }
    ],
}


def test_first_and_all_user_turns():
    assert select_one(WILDCHAT, "conversation[role=user][0].content") == "first"
    assert select(WILDCHAT, "conversation[role=user][*].content") == ["first", "second"]
    assert select(WILDCHAT, "conversation[role=user][-1].content") == ["second"]


def test_nested_filters_and_dotted_keys():
    path = "conversation_a[role=user][0].content[type=text].text"
    assert select_one(ARENA, path) == "solve it"
    assert select_one(ARENA, "category_tag.math_v0.1.math") is True


def test_missing_paths_return_empty():
    assert select(WILDCHAT, "conversation[role=system][0].content") == []
    assert select(WILDCHAT, "nope.deeper") == []
    assert select_one(WILDCHAT, "conversation[9].content", "d") == "d"


def test_plain_fields_and_indices():
    assert select_one({"input": "hi"}, "input") == "hi"
    assert select_one({"a": [{"b": 3}]}, "a.0.b") == 3


def test_mixed_schemas_and_string_values_in_filters():
    rows = [{"a": {"b": 2}}, {"a.b": 1}]
    assert select(rows, "[*].a.b") == [2, 1]
    assert select_one({"t": [{"turn": "1", "x": "ok"}]}, "t[turn=1].x") == "ok"
