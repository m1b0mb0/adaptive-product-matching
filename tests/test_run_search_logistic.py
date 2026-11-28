import hashlib
import json

import pytest

from product_catalog import ProductOffer
from run_search_logistic import canonical_results, compare, evaluate, verify_reference
from run_search_validation import canonical_json
from search_system import SearchEngine, TfidfCandidateRetriever


def test_frozen_lr_shares_one_pool_and_preserves_historical_projection(monkeypatch):
    catalog = {q: ProductOffer(q, "Canon EOS AX12345 digital camera") for q in "abcd"}
    qrels = {a: {b} for a, b in zip("abcd", "badc", strict=True)}
    original_retrieve = TfidfCandidateRetriever.retrieve
    original_rank = SearchEngine.rank_candidates
    retrieved, pools, methods = {}, {}, {}

    def retrieve(retriever, query, *args, **kwargs):
        assert query not in retrieved
        retrieved[query] = original_retrieve(retriever, query, *args, **kwargs)
        return retrieved[query]

    def rank(engine, query, pool, **kwargs):
        q = query.offer_id
        assert pool is pools.setdefault(q, pool)
        assert pool == tuple(retrieved[q])
        methods.setdefault(q, []).append(engine.method)
        return original_rank(engine, query, pool, **kwargs)

    monkeypatch.setattr(TfidfCandidateRetriever, "retrieve", retrieve)
    monkeypatch.setattr(SearchEngine, "rank_candidates", rank)
    result = evaluate(catalog, qrels)
    assert retrieved.keys() == qrels.keys()
    assert all(used == ["fixed", "renorm", "adaptive-corrected", "logistic"] for used in methods.values())
    details, hashes = canonical_results(result["per_query"], qrels)
    rows = [json.loads(line) for line in details.splitlines()]
    assert all(len(row["candidate_ids"]) == len(row["retrieval_scores"]) == 3 for row in rows)
    assert all(set(row["ranking"]) == {"tfidf", "fixed", "renorm", "adaptive-corrected", "logistic"}
               for row in rows)
    expected = []
    for row in rows:
        row.pop("retrieval_scores")
        row["ranking"].pop("logistic")
        expected.append(canonical_json(row) + b"\n")
    verify_reference({"per_query_sha256": hashlib.sha256(b"".join(expected)).hexdigest()}, hashes)
    with pytest.raises(ValueError, match="Historical reference mismatch"):
        verify_reference({"per_query_sha256": hashlib.sha256(details).hexdigest()}, hashes)


def test_comparison_counts_both_top_k_directions_and_keeps_retrieval_miss():
    def rank(n):
        return {"first_relevant_rank": n, "hit_at_k": {1: n == 1, 5: bool(n and n <= 5)},
                "mrr_at_k": 1 / n if n and n <= 5 else 0.0}

    pairs = {"a": (6, 1), "b": (1, 2), "c": (2, 7), "d": (None, None)}
    rows = {q: {"candidate_recall_at_k": int(old is not None),
                "ranking": {"renorm": rank(old), "logistic": rank(new)}}
            for q, (old, new) in pairs.items()}
    result = compare(rows, [("a", "b"), ("c", "d")], "renorm")
    assert result["rank_changes"] == {"improved": 1, "unchanged": 0, "worsened": 2}
    assert result["top_k_transitions"] == {1: {"entered": 1, "left": 1}, 5: {"entered": 1, "left": 1}}
    assert result["delta"] == dict.fromkeys(
        ("candidate_recall_at_k", "hit1", "hit5", "mrr5", "conditional_mrr5"), 0.0
    )
