import pytest

from speed_heads.data.conversations import (
    messages_for_turn,
    request_seed,
    sampling_for,
    thinking_for,
)

REC = {"id": "wc-1", "system": "sys", "user_turns": ["u0", "u1"], "thinking": "mixed"}


def test_messages_for_turns():
    assert messages_for_turn(REC, []) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u0"},
    ]
    m = messages_for_turn(REC, ["a0"])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert m[-1]["content"] == "u1"
    with pytest.raises(ValueError):
        messages_for_turn(REC, ["a0", "a1"])


def test_thinking_modes_are_stable():
    assert thinking_for({"id": "x", "thinking": "on"}) is True
    assert thinking_for({"id": "x", "thinking": "off"}) is False
    mixed = [thinking_for({"id": f"r{i}", "thinking": "mixed"}) for i in range(400)]
    assert 150 < sum(mixed) < 250  # roughly half
    assert thinking_for(REC) == thinking_for(dict(REC))


def test_sampling_and_seeds():
    assert sampling_for({"tools": [{"name": "bash"}]})["temperature"] == 1.0
    assert sampling_for({})["temperature"] == 0.6
    assert request_seed(1, "a", 0) == request_seed(1, "a", 0) != request_seed(1, "a", 1)
