from fractions import Fraction as F

import pytest

from hybrid_catalog_adaptive import weighted_rrf, weighted_score_fusion


def test_rrf_uses_full_one_based_positions_and_exact_components():
    r = ("a", "b", "c", "d", "e", "f")
    ca = ("f", "b", "a", "c", "d", "e")
    fused = weighted_rrf(dict.fromkeys(r, .8), r, ca, alpha=F(7, 20), k=10)
    assert fused["f"] == (F(13, 320), F(7, 220))
    assert list(fused) == ["a", "b", "c", "f", "d", "e"]


def test_minmax_scales_each_method_independently():
    pool = {"a": .9, "b": .8, "c": .7}
    fused = weighted_score_fusion(
        pool, {"a": .25, "b": .375, "c": .5}, {"a": .75, "b": .5, "c": 0}, alpha=F(7, 20)
    )
    assert fused == {"c": (F(13, 20), F(0)), "b": (F(13, 40), F(7, 30)), "a": (F(0), F(7, 20))}
    assert list(fused) == ["c", "b", "a"]


def test_flat_base_scores_use_zero_and_tie_break():
    pool = {"z": .9, "b": .6, "a": .6}
    flat = dict.fromkeys(pool, .25)
    assert list(weighted_score_fusion(pool, flat, flat, alpha=F(7, 20))) == ["z", "a", "b"]
    result = weighted_score_fusion(pool, flat, {"z": 0, "b": 1, "a": .5}, alpha=F(7, 20))
    assert list(result) == ["b", "a", "z"]
    assert all(left == 0 for left, _ in result.values())


@pytest.mark.parametrize("pool", [{}, {"only": .4}])
def test_empty_and_singleton_pools(pool):
    order = tuple(pool)
    assert list(weighted_rrf(pool, order, order, alpha=F(1, 2), k=10)) == list(pool)
    assert list(weighted_score_fusion(pool, pool, pool, alpha=F(7, 20))) == list(pool)


def test_rrf_keeps_identical_orders_and_breaks_exact_ties():
    pool = {"b": .8, "a": .8, "c": .9}
    order = ("b", "a", "c")
    assert list(weighted_rrf(pool, order, order, alpha=F(1, 2), k=10)) == list(order)
    assert list(weighted_rrf(pool, order, order[::-1], alpha=F(1, 2), k=10)) == ["c", "b", "a"]
    tied = weighted_rrf({"b": .8, "a": .8}, ("b", "a"), ("a", "b"), alpha=F(1, 2), k=10)
    assert list(tied) == ["a", "b"]


@pytest.mark.parametrize("alpha", [F(0), F(1)])
def test_endpoints_match_base_ranking_including_score_ties(alpha):
    pool = {"b": .7, "a": .7, "c": .9, "d": .8}
    r = {"a": 1., "b": 1., "c": .5, "d": .5}
    ca = {"a": 0., "b": .4, "c": 1., "d": 1.}
    first, second = ("a", "b", "c", "d"), ("c", "d", "b", "a")
    expected = list(second if alpha else first)
    assert list(weighted_rrf(pool, first, second, alpha=alpha, k=10)) == expected
    assert list(weighted_score_fusion(pool, r, ca, alpha=alpha)) == expected


def test_mismatched_or_duplicate_candidates_are_rejected():
    with pytest.raises(ValueError, match="entire shared"):
        weighted_rrf({"a": .8, "b": .7}, ("a", "b"), ("a", "c"), alpha=F(1, 2), k=10)
    with pytest.raises(ValueError, match="Duplicate"):
        weighted_rrf({"a": .8, "b": .7}, ("a", "a"), ("a", "b"), alpha=F(1, 2), k=10)
    with pytest.raises(ValueError, match="entire shared"):
        weighted_score_fusion({"a": .8}, {"a": .1}, {}, alpha=F(7, 20))


def test_gold_is_outside_both_fusion_interfaces():
    from inspect import signature

    for fuse in (weighted_rrf, weighted_score_fusion):
        assert set(signature(fuse).parameters) <= {"retrieval", "renorm", "ca_b10", "alpha", "k"}
    pool = {"unknown": .8, "known": .7}
    scores = {"unknown": 1., "known": 0.}
    assert next(iter(weighted_score_fusion(pool, scores, scores, alpha=F(7, 20)))) == "unknown"
