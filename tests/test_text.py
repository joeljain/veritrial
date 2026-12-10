from src.retrieval.text import tokenize


def test_polarity_signs_stay_distinct():
    assert tokenize("HER2+ breast cancer") == ["her2pos", "breast", "cancer"]
    assert tokenize("HR+/HER2- breast cancer") == ["hrpos", "her2neg", "breast", "cancer"]


def test_polarity_words_match_signs():
    assert tokenize("HER2-positive") == tokenize("HER2 positive") == tokenize("HER2+")
    assert tokenize("ER-negative") == ["erneg"]


def test_low_expression_is_left_alone():
    assert tokenize("ER-low and HER2-low") == ["er", "low", "and", "her2", "low"]


def test_triple_negative_matches_tnbc():
    forms = ["Triple-negative", "triple negative", "TNBC"]
    assert all(tokenize(f) == ["tnbc"] for f in forms)
