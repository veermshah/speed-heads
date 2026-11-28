from speed_heads.data.decontam import Decontaminator, ngrams, normalize, words


def test_normalize_ignores_case_punctuation_whitespace():
    assert normalize("Hello,   World!\n") == "hello world"
    assert words("It's 3.5") == ["it", "s", "3", "5"]


def test_ngrams_short_input_is_empty():
    assert ngrams(["a", "b"], 3) == set()
    assert ngrams(["a", "b", "c", "d"], 3) == {("a", "b", "c"), ("b", "c", "d")}


EVAL = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
    "clips in May. How many clips did Natalia sell altogether in April and May?",
    "Compose a haiku.",  # shorter than n
]


def test_exact_match_after_normalization():
    d = Decontaminator(EVAL)
    assert d.is_contaminated(EVAL[0].upper())


def test_ngram_overlap_inside_longer_prompt():
    d = Decontaminator(EVAL)
    leaked = (
        "Please solve: Natalia sold clips to 48 of her friends in April, and then she sold "
        "half as many clips in May. Show your work."
    )
    assert d.is_contaminated(leaked)


def test_short_eval_prompt_matched_as_whole_phrase():
    d = Decontaminator(EVAL)
    assert d.is_contaminated("Hey, compose a haiku. Thanks")
    assert not d.is_contaminated("Recompose a haikus collection")


def test_clean_prompt_passes():
    d = Decontaminator(EVAL)
    assert not d.is_contaminated("Write a Python function that reverses a linked list.")
    assert len(d) == 2
