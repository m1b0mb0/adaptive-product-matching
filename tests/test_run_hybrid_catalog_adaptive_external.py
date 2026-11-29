import json
from collections import Counter

import numpy as np
import pytest

from catalog_adaptive_lr_data import encoded
from product_catalog import ProductOffer
from run_hybrid_catalog_adaptive_external import (
    CA, HYBRID, RENORM, _ranking, _wdc_mrr, add_fusion, bootstrap, positive_components, rr_differences,
    score_missing, validate_row, verify_metrics,
)
from run_search_abt_buy import aggregate
from search_system import TfidfCandidateRetriever


def test_positive_components_preserve_only_explicit_edges():
    qrels = {"d": {"b"}, "c": {"a"}, "g": {"f"}, "f": {"g"}, "b": {"a", "d"}, "a": {"b", "c"}}
    assert positive_components(qrels) == [("a", "b", "c", "d"), ("f", "g")]
    assert "d" not in qrels["c"] and sum(map(len, qrels.values())) == 8


def test_bootstrap_resamples_paired_components_with_variable_query_denominator():
    groups = [("a", "b"), ("c", "d", "e")]
    units = {"a": 60, "b": 0, "c": 0, "d": 0, "e": 0}
    draws, summary = bootstrap(groups, units, repetitions=130, seed=20261129)
    expected = np.random.default_rng(20261129).integers(0, 2, size=(130, 2), dtype=np.int64).tolist()
    assert draws == [sample.count(0) / (2 * sample.count(0) + 3 * sample.count(1)) for sample in expected]
    assert Counter(draws).keys() == {0, .2, .5}
    assert summary["component_size_counts"] == {2: 1, 3: 1}
    assert summary["point_estimate"] == .2
    assert summary["interval_95"] == [0, .5]
    assert summary["interval_includes_zero"]
    assert bootstrap(groups, units, repetitions=130, seed=20261129) == (draws, summary)


def test_no_improvement_in_every_component_returns_zero_interval():
    draws, summary = bootstrap([("a", "b")], {"a": 0, "b": 0}, repetitions=3)
    assert draws == [0, 0, 0] and summary["interval_95"] == [0, 0]


def test_score_only_missing_method_on_saved_pools_then_fuse(monkeypatch):
    catalog = {k: ProductOffer(k, title, source=source) for k, title, source in
               (("q", "query", "X"), ("a", "query A", "Y"), ("b", "query B", "Y"), ("c", "query C", "Y"))}
    qrels = {"q": {"a"}}
    stored = _ranking(("c", "a", "b"), qrels["q"])
    row = {"query": "q", "candidate_ids": ["b", "a", "c"], "retrieval_scores": [.9, .8, .7],
           "ranking": {RENORM: stored}}

    def no_retrieval(*args, **kwargs):
        pytest.fail("Replay must not retrieve")

    class Learned:
        def score_pairs(self, pairs):
            assert [p["id_right"] for p in pairs] == ["b", "a", "c"]
            assert all("label" not in p and "qrels" not in p for p in pairs)
            return [.1, .9, .2]

    monkeypatch.setattr(TfidfCandidateRetriever, "retrieve", no_retrieval)
    score_missing([row], catalog, qrels, {CA: Learned()})
    add_fusion([row], qrels)
    assert row["ranking"][RENORM] == stored
    assert row["ranking"][CA]["offer_ids"] == ("a", "c", "b")
    assert row["ranking"][HYBRID]["offer_ids"] == ("c", "a", "b")
    with pytest.raises(ValueError, match="rescore a historical method"):
        score_missing([row], catalog, qrels, {CA: Learned()})


def test_saved_pool_and_metric_validation_handles_multiple_partners():
    candidates = [f"offer-{i:02d}" for i in range(20)]
    catalog = {k: ProductOffer(k, source="Y") for k in (*candidates, "missing")}
    catalog["q"] = ProductOffer("q", source="X")
    qrels = {"q": {candidates[1], "missing"}}
    row = {"query": "q", "qrels": sorted(qrels["q"]), "source": "X", "eligible": True,
           "candidate_ids": candidates, "retrieval_scores": [.5] * 20, "candidate_recall_at_k": .5,
           "ranking": {"tfidf": _ranking(candidates, qrels["q"])}}
    result = aggregate([row])
    assert result["retrieval"]["partial_partners"] == 1
    assert result["retrieval"]["candidate_macro_recall_at_20"] == .5
    assert result["retrieval"]["candidate_hit_at_20"] == 1
    assert result["methods"]["tfidf"]["mrr_at_5"] == .5
    raw = encoded(row) + b"\n"
    assert verify_metrics(raw, result, qrels) == 1
    decoded = json.loads(raw)
    validate_row(decoded, catalog, qrels)
    decoded["ranking"]["tfidf"]["partner_ranks"]["missing"] = 20
    with pytest.raises(ValueError, match="metric contributions"):
        validate_row(decoded, catalog, qrels)


def test_pairwise_rr_uses_only_first_partner_and_keeps_retrieval_misses_at_zero():
    rows = [{"query": "a", "ranking": {HYBRID: {"first_relevant_rank": 5}, RENORM: {"first_relevant_rank": 3}}},
            {"query": "b", "ranking": {HYBRID: {"first_relevant_rank": None}, RENORM: {"first_relevant_rank": None}}},
            {"query": "c", "ranking": {HYBRID: {"first_relevant_rank": 1}, RENORM: {"first_relevant_rank": 7}}}]
    assert rr_differences(rows, HYBRID, RENORM) == {"a": -8, "b": 0, "c": 60}


def test_wdc_cross_catalog_comparison_uses_recorded_development_summaries():
    result = _wdc_mrr()
    assert round(result["wdc_clean"][RENORM], 6) == .676133
    assert round(result["wdc_masked_mean"][HYBRID], 6) == .669133
    assert "Medium-B10" in result["wdc_masked_mean"]
