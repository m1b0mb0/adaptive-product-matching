"""Opt-in functional checks against pinned research traces and local catalogs."""

import json
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from ca_b10_runtime import load_ca_b10_model
from catalog_adaptive_lr_data import load_verified_inputs, verified_bytes
from catalog_missingness import mask_catalog
from final_evaluation import no_fit
from run_catalog_adaptive_lr_external import inputs as load_amazon_google
from run_hybrid_catalog_adaptive import _saved_scores
from run_search_abt_buy import load_inputs as load_abt_buy
from search_system import SearchEngine


def compare(engine, records, *, external):
    model = engine.pair_scorer.model
    params = (model.coef_.tobytes(), model.intercept_.tobytes())
    with no_fit():
        for query, expected_ids, expected_retrieval, expected_order, expected_scores in records:
            pool = engine.retrieve(query, candidate_k=20, other_sources_only=external)
            assert [row.offer.offer_id for row in pool] == expected_ids
            np.testing.assert_allclose([row.retrieval_score for row in pool], expected_retrieval, rtol=0, atol=1e-14)
            results = engine.rank_candidates(engine.catalog[query], pool, top_k=20)
            assert [row.offer.offer_id for row in results] == expected_order
            assert engine.search(query, candidate_k=20, top_k=20, other_sources_only=external) == results
            if expected_scores is not None:
                np.testing.assert_allclose(
                    [row.similarity_score for row in results],
                    [expected_scores[offer_id] for offer_id in expected_order], rtol=0, atol=1e-14,
                )
    assert (model.coef_.tobytes(), model.intercept_.tobytes()) == params


def sample(ids):
    ordered = sorted(ids)
    return [ordered[i * len(ordered) // 6] for i in range(6)]


@pytest.mark.parametrize("scenario", ["clean", "masked_11", "masked_22", "masked_33"])
def test_matches_saved_wdc_development(scenario):
    with threadpool_limits(limits=1):
        _, catalog, qrels, _, _ = load_verified_inputs()
        if scenario != "clean":
            catalog = mask_catalog(catalog, {"brand", "description"}, int(scenario.split("_")[1]))
        scores = _saved_scores(Path("tmp/task130/existing_scores.jsonl"))
        engine = SearchEngine(catalog, "ca-b10", ca_b10_model=load_ca_b10_model())
        records = []
        for query in sample(qrels):
            row = scores[scenario, query]
            records.append((query, row["pool_ids"], row["retrieval_scores"],
                            row["orders"]["CA-B10"], row["scores"]["CA-B10"]))
        compare(engine, records, external=False)


@pytest.mark.parametrize(("name", "load_catalog"), [("abt_buy", load_abt_buy), ("amazon_google", load_amazon_google)])
def test_matches_saved_external_search(name, load_catalog):
    reference = json.loads(Path("docs/search_system/hybrid_catalog_adaptive_external_summary.json").read_bytes())
    trace = Path(f"tmp/task132comparative/study/{name}_per_query.jsonl")
    raw = verified_bytes(trace, reference["catalogs"][name]["per_query_sha256"])
    rows = {row["query"]: row for row in map(json.loads, raw.splitlines())}
    with threadpool_limits(limits=1):
        catalog, *_ = load_catalog()
        engine = SearchEngine(catalog, "ca-b10", ca_b10_model=load_ca_b10_model())
        records = []
        for query in sample(rows):
            row = rows[query]
            ranking = row["ranking"]["CA-B10"]
            records.append((query, row["candidate_ids"], row["retrieval_scores"],
                            ranking["offer_ids"], ranking.get("scores")))
        compare(engine, records, external=True)
