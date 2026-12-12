from src.retrieval.fusion import reciprocal_rank_fusion


def test_item_in_both_lists_wins():
    assert reciprocal_rank_fusion([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]


def test_single_list_keeps_its_order():
    assert reciprocal_rank_fusion([["x", "y", "z"]]) == ["x", "y", "z"]
