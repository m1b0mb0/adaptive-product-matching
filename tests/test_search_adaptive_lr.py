import joblib
import numpy as np
import pytest

import adaptive_lr_runtime as runtime
from final_evaluation import no_fit
from frozen_v1_runtime import load_corrected_scorer, load_logistic_scorer
from product_catalog import ProductOffer
from run_search_adaptive_lr import A8ParityScorer, common_queries, evaluate, project
from search_system import SearchEngine, TfidfCandidateRetriever


def test_bundle_checksum_and_runtime_are_checked_before_deserialization(tmp_path, monkeypatch):
    def forbidden(_):
        pytest.fail("Unverified bundle reached joblib.load")

    monkeypatch.setattr(joblib, "load", forbidden)
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"invalid bundle")
    with pytest.raises(ValueError, match="checksum mismatch"):
        runtime.load_adaptive_scorers(bad)
    monkeypatch.setattr(runtime.platform, "python_version", lambda: "invalid")
    with pytest.raises(ValueError, match="runtime versions"):
        runtime.load_adaptive_scorers(bad)


def test_load_uses_verified_bytes_and_validates_fitted_metadata(tmp_path, monkeypatch):
    path = tmp_path / "adaptive_lr.joblib"
    path.write_bytes((runtime.ROOT / runtime.BUNDLE).read_bytes())
    original = joblib.load

    def replace_then_deserialize(stream):
        path.write_bytes(b"replacement")
        bundle = original(stream)
        bundle["models"]["B10"].coef_[0, 0] += 1.0
        return bundle

    monkeypatch.setattr(joblib, "load", replace_then_deserialize)
    with pytest.raises(ValueError, match="fitted estimator differs"):
        runtime.load_adaptive_scorers(path)


def test_adaptive_variants_share_verified_extractor_and_one_pool(monkeypatch):
    with no_fit():
        scorers = runtime.load_adaptive_scorers()
        old, corrected = load_logistic_scorer(), load_corrected_scorer()
        assert len({id(s.extractor) for s in scorers.values()}) == 1
        for scorer in scorers.values():
            scores = scorer.score_pairs([{}, {"brand_left": "Canon", "brand_right": "Nikon"}])
            assert scores.shape == (2,) and np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1))
            assert scorer.score_pairs([]).shape == (0,)
    catalog = {q: ProductOffer(q, title="Canon digital camera" if q != "d" else "")
               for q in "abcd"}
    qrels = {a: {b} for a, b in zip("abcd", "badc", strict=True)}
    retrieve, rank = TfidfCandidateRetriever.retrieve, SearchEngine.rank_candidates
    calls, pools, rank_calls = {}, {}, {}

    def track_retrieve(retriever, query, *args, **kwargs):
        assert query not in calls
        calls[query] = retrieve(retriever, query, *args, **kwargs)
        return calls[query]

    def track_rank(engine, query, pool, *args, **kwargs):
        q = query.offer_id
        assert pool is pools.setdefault(q, pool)
        assert pool == tuple(calls[q])
        rank_calls[q] = rank_calls.get(q, 0) + 1
        return rank(engine, query, pool, *args, **kwargs)

    monkeypatch.setattr(TfidfCandidateRetriever, "retrieve", track_retrieve)
    monkeypatch.setattr(SearchEngine, "rank_candidates", track_rank)
    result, pairs = evaluate(catalog, qrels, scorers, old, corrected)
    assert pairs == 6 and len(calls) == 4
    assert rank_calls == dict.fromkeys(catalog, 8)
    assert len(result["ranking"]) == 8 and "A8_check" not in result["ranking"]
    assert result["retrieval"]["empty_pool_count"] == 1
    row = result["per_query"]["a"]
    assert set(project(row, ("renorm", "logistic"))["ranking"]) == {"renorm", "logistic"}
    assert len(row["ranking"]) == 8


def test_a8_divergence_fails_closed():
    class Scorer:
        def __init__(self, score):
            self.score = score

        def score_pairs(self, pairs):
            return np.full(len(pairs), self.score)

    with pytest.raises(ValueError, match="A8 scores differ"):
        A8ParityScorer(Scorer(.2), Scorer(.1)).score_pairs([{}])


def test_common_queries_uses_equal_weight_for_represented_clusters():
    def row(found, score):
        return {"candidate_recall_at_k": found, "ranking": {"A10": {"mrr_at_k": score}}}

    clean = {"a": row(1, 1), "b": row(1, 1), "c": row(1, .5), "d": row(1, 1)}
    masked = {"a": row(1, .5), "b": row(1, .5), "c": row(1, 0), "d": row(0, 0)}
    assert common_queries(clean, masked, [("a", "b"), ("c", "d")]) == {
        "queries": 3, "clusters": 2, "metrics": {"A10": {"clean": {"mrr5": .75}, "masked": {"mrr5": .25}}},
    }
