import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("sa", ROOT / "scripts/bench/self_agreement.py")
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


def run(texts, lens):
    return {"generated_texts": texts, "input_lens": lens}


def test_counts_over_shared_prefix():
    assert sa.agreement(run(["a", "b"], [1, 2]), run(["a", "x", "c"], [1, 2, 3])) == (1, 2)


def test_rejects_different_prompts():
    with pytest.raises(ValueError):
        sa.agreement(run(["a"], [1]), run(["a"], [9]))
