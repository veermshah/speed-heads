import pytest

from speed_heads.bench.eval_prompts import (
    gsm8k_items,
    humaneval_items,
    mtbench_items,
    render_items,
)


def fake_render(messages, enable_thinking):
    tag = "<think>" if enable_thinking else "<no_think>"
    return f"<user>{messages[0]['content']}</user><assistant>{tag}"


def test_mtbench_uses_first_turn():
    items = mtbench_items([{"prompt_id": 81, "prompt": ["t1", "t2"], "category": "writing"}])
    assert items == [{"id": "mtbench-81", "user": "t1", "category": "writing"}]


def test_humaneval_wraps_prompt():
    items = humaneval_items([{"task_id": "HumanEval/0", "prompt": "def f():\n"}])
    assert items[0]["id"] == "humaneval-HumanEval/0"
    assert "```python\ndef f():\n```" in items[0]["user"]


def test_gsm8k_sample_is_seeded_and_ordered():
    rows = [{"question": f"q{i}"} for i in range(50)]
    a, b = gsm8k_items(rows, 10, seed=0), gsm8k_items(rows, 10, seed=0)
    assert a == b and len(a) == 10
    nums = [int(x["id"].split("-")[1]) for x in a]
    assert nums == sorted(nums)
    assert gsm8k_items(rows, 10, seed=1) != a


def test_render_items():
    rows = render_items([{"id": "x", "user": "hi"}], fake_render, True, 512)
    assert rows == [
        {"id": "x", "prompt": "<user>hi</user><assistant><think>", "output_tokens": 512}
    ]
    with pytest.raises(ValueError):
        render_items([{"id": "x", "user": "a"}, {"id": "x", "user": "b"}], fake_render, True, 1)
