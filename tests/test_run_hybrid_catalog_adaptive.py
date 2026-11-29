from collections import Counter
from fractions import Fraction as F

import pytest

from catalog_adaptive_lr_data import encoded
from run_hybrid_catalog_adaptive import (
    CA, CONFIGURATIONS, METHODS, OOF, RENORM, SCENARIOS, add_hybrid_rankings,
    assign_folds, compare_gates, grouped_evaluation, rank_metrics, select,
)


def selection_metrics(changes):
    baseline = (F(1, 2), F(1, 2))
    return {s: {m: {"mrr_at_5": changes.get(m, baseline)[int(s != "clean")]}
                 for m in (RENORM, *CONFIGURATIONS)} for s in SCENARIOS}


def test_group_assignment_balanced_stable_and_disjoint():
    clusters = [f"cluster-{i}" for i in range(250)] * 2
    folds = assign_folds(clusters)
    assert encoded(folds) == encoded(assign_folds(reversed(clusters)))
    assert Counter(folds.values()) == {i: 50 for i in range(1, 6)}
    for block in range(1, 6):
        held_out = {c for c, number in folds.items() if number == block}
        selection = {c for c, number in folds.items() if number != block}
        assert held_out.isdisjoint(selection)


def test_selection_keeps_inclusive_gates_and_uses_exact_tie_breaks():
    edge = (F(101, 200), F(99, 200))
    failed_masked = (F(9, 10), F(4949, 10000))
    assert select(selection_metrics({"H-RRF20": edge, "H-RRF50": failed_masked})) == "H-RRF20"
    assert select(selection_metrics({"H-RRF20": edge, "H-RRF35": (edge[0], F(1, 2))})) == "H-RRF35"
    assert select(selection_metrics({"H-RRF20": edge, "H-RRF35": edge})) == "H-RRF20"
    assert select(selection_metrics({"H-RRF35": edge, "H-Score35": edge})) == "H-RRF35"
    gates = compare_gates(dict(zip(("clean", "masked_mean"), edge)), dict.fromkeys(("clean", "masked_mean"), F(1, 2)))
    assert all(gate["passed"] for gate in gates.values())


def test_selection_falls_back_when_no_configuration_passes_both_thresholds():
    assert select(selection_metrics({"H-RRF20": (F(5049, 10000), F(1)),
                                     "H-RRF35": (F(1), F(4949, 10000))})) == RENORM


def grouped_fixture(config_ranks):
    folds = {"p": 1, "q": 1, "r": 2}
    return {s: [{"query": cluster, "cluster": cluster, "fold": fold,
                 "ranking": {m: {"first_relevant_rank": config_ranks[cluster] if m == "H-RRF20" else 2}
                             for m in METHODS}} for cluster, fold in folds.items()] for s in SCENARIOS}, folds


def test_group_selection_excludes_held_out_and_records_fallback():
    rows, folds = grouped_fixture({"p": 1, "q": 2, "r": 2})
    result = grouped_evaluation(rows, folds)
    assert [f["chosen"] for f in result["folds"]] == [RENORM, "H-RRF20"]
    assert result["selection_counts"][RENORM] == 1
    assert all(row["out_of_fold_method"] == RENORM for s in SCENARIOS for row in rows[s] if row["cluster"] == "p")
    assert result["pooled_metrics"]["clean"][OOF]["mrr_at_5"] == F(1, 2)


def test_oof_is_pooled_by_query_and_retrieval_misses_remain_in_denominator():
    rows, folds = grouped_fixture({"p": 1, "q": 2, "r": 1})
    result = grouped_evaluation(rows, folds)
    assert result["selection_counts"]["H-RRF20"] == 2
    assert result["pooled_metrics"]["clean"][OOF]["mrr_at_5"] == F(5, 6)
    assert result["pooled_masked"][OOF]["mrr_at_5"]["mean"] == F(5, 6)
    observed = rank_metrics([1, None, 6, 2])
    assert observed["candidate_recall_at_20"] == F(3, 4)
    assert observed["candidate_hit_at_20"] == F(3, 4)
    assert observed["mrr_at_5"] == F(3, 8)
    assert observed["conditional_mrr_at_5"] == F(1, 2)


def test_masked_queries_cannot_move_to_another_fold():
    rows, folds = grouped_fixture({"p": 1, "q": 2, "r": 1})
    rows["masked_33"][0]["fold"] = 2
    with pytest.raises(ValueError, match="cluster's fold"):
        grouped_evaluation(rows, folds)


def test_fusion_rows_depend_on_rankings_and_scores_but_not_gold_and_are_repeatable():
    def run(gold):
        row = {"query": "q", "candidate_ids": ["a", "b"], "retrieval_scores": [.8, .7],
               "ranking": {RENORM: {"offer_ids": ["a", "b"]}, CA: {"offer_ids": ["b", "a"]}}}
        scores = {("clean", "q"): {"scores": {RENORM: {"a": .4, "b": .2}, CA: {"a": .5, "b": .7}}}}
        add_hybrid_rankings({"clean": [row]}, scores, {"q": {gold}})
        return row["ranking"]

    first, other = run("a"), run("b")
    assert encoded(first) == encoded(run("a"))
    for config in CONFIGURATIONS:
        assert first[config]["offer_ids"] == other[config]["offer_ids"]
        assert first[config]["first_relevant_rank"] != other[config]["first_relevant_rank"]
