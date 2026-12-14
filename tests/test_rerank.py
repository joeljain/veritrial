from src.retrieval.rerank import rerank, trial_text


def length_scorer(pairs):
    return [float(len(text)) for _, text in pairs]


def test_head_is_reordered_by_score_and_tail_is_kept():
    texts = {"a": "x", "b": "xx", "c": "xxx", "d": "z"}
    result = rerank("q", ["a", "b", "c", "d"], texts, length_scorer, top=3)
    assert result == ["c", "b", "a", "d"]


def test_trial_text_skips_missing_parts():
    assert trial_text("Title", float("nan"), "Criteria") == "Title | Criteria"
