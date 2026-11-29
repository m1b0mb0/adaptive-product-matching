import json
from hashlib import sha256

import pytest

import run_search_abt_buy as runner
from matching import FeatureExtractor
from prepare_abt_buy import GOLD_FILE, json_bytes, prepare_tables
from product_catalog import ProductOffer
from search_system import SearchEngine


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    tables = {"Abt.csv": [{"id": "001", "name": "Camera", "description": "Lens", "price": ""}],
              "Buy.csv": [{"id": i, "name": "Camera", "description": "", "price": "", "manufacturer": ""}
                          for i in ("001", "002")],
              GOLD_FILE: [{"idAbt": "001", "idBuy": i} for i in ("001", "002")]}
    files, metrics = prepare_tables(tables)
    archive, reference = (tmp_path / name for name in ("mock.zip", "reference.json"))
    archive.write_bytes(b"mock pinned bytes")

    def write(overrides=None):
        outputs = files | (overrides or {})
        for name, data in outputs.items():
            (tmp_path / name).write_bytes(data)
        manifest = {"archive": {"sha256": sha256(archive.read_bytes()).hexdigest()},
                    "artifacts": {name: {"sha256": sha256(data).hexdigest()} for name, data in outputs.items()}, **metrics}
        raw = json_bytes(manifest)
        (tmp_path / "manifest.json").write_bytes(raw)
        summary = json_bytes(manifest | {"reproducibility": {"manifest_sha256": sha256(raw).hexdigest()}})
        reference.write_bytes(summary)
        monkeypatch.setattr(runner, "REFERENCE_SHA256", sha256(summary).hexdigest())

    write()
    return (tmp_path, archive, reference), write


def test_verified_inputs_load_stable_ids_and_reject_changed_qrels(inputs):
    paths, _ = inputs
    catalog, qrels, _, hashes = runner.load_inputs(*paths)
    assert set(catalog) == {"abt:001", "buy:001", "buy:002"}
    assert qrels == {"abt:001": {"buy:001", "buy:002"}, "buy:001": {"abt:001"}, "buy:002": {"abt:001"}}
    assert len(hashes) == 8
    (paths[0] / "qrels.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*qrels"):
        runner.load_inputs(*paths)


def test_verified_qrels_still_require_symmetry(inputs):
    paths, write = inputs
    write({"qrels.json": json_bytes({"abt:001": ["buy:001"], "buy:001": ["abt:001"], "buy:002": ["abt:001"]})})
    with pytest.raises(ValueError, match="symmetric and cross-source"):
        runner.load_inputs(*paths)


@pytest.fixture
def evaluation_fixture():
    catalog = {key: ProductOffer(key, title=title, source=source, description=desc) for key, source, title, desc in (
        ("abt:1", "Abt.com", "Camera", "lens"), ("abt:2", "Abt.com", "Camera", ""),
        ("buy:1", "Buy.com", "Camera", "lens"), ("buy:2", "Buy.com", "zzzzz", ""),
        ("buy:3", "Buy.com", "Camera", "spare"),
    )}
    qrels = {"abt:1": {"buy:1", "buy:2"}, "abt:2": {"buy:3"}, "buy:1": {"abt:1"},
             "buy:2": {"abt:1"}, "buy:3": {"abt:2"}}
    return catalog, qrels


def test_shared_cross_source_pools_metrics_and_saved_trace(evaluation_fixture, monkeypatch, tmp_path):
    catalog, qrels = evaluation_fixture
    engines = {m: SearchEngine(catalog, m) for m in ("fixed", "renorm")}
    retriever = engines["fixed"].retriever
    original_retrieve, pools, rank_pools = retriever.retrieve, {}, {}

    def retrieve(query, *args, **opts):
        assert query not in pools and opts["other_sources_only"]
        pools[query] = tuple(original_retrieve(query, *args, **opts))
        return pools[query]

    def trace(method, rank):
        def wrapped(query, candidates, **kwargs):
            assert candidates is pools[query.offer_id]
            rank_pools[(method, query.offer_id)] = candidates
            return rank(query, candidates, **kwargs)
        return wrapped

    with monkeypatch.context() as m:
        m.setattr(retriever, "retrieve", retrieve)
        for method, engine in engines.items():
            m.setattr(engine, "rank_candidates", trace(method, engine.rank_candidates))
        rows = runner.evaluate_catalog(catalog, qrels, engines, retriever)
    assert len(pools) == 5 and len(rank_pools) == 10
    assert rows[0]["candidate_ids"] == ("buy:1", "buy:3")
    assert rows[0]["candidate_recall_at_k"] == .5
    assert rows[0]["ranking"]["renorm"]["partner_ranks"]["buy:2"] is None
    assert [r["description_stratum"] for r in rows] == ["some", "none", "all", "none", "none"]
    assert runner.evaluate_catalog(catalog, qrels, engines, retriever) == rows
    result = runner.aggregate(rows)
    assert result["queries"] == 5
    assert result["retrieval"] == {"candidate_macro_recall_at_20": .7, "candidate_hit_at_20": .8,
                                   "queries_with_partner_in_pool": 4, "empty_pools": 1, "no_partner_in_pool": 1,
                                   "partial_partners": 1, "all_partners": 3, "directed_qrels": 6,
                                   "retrieved_qrels": 4, "missed_qrels": 2}
    assert result["methods"]["tfidf"]["conditional_mrr_at_5"] > result["methods"]["tfidf"]["mrr_at_5"]
    raw = b"".join(json_bytes(row) for row in rows)
    (tmp_path / "per_query.jsonl").write_bytes(raw)
    (tmp_path / "summary.json").write_bytes(json_bytes({"per_query_sha256": sha256(raw).hexdigest(),
                                                       "overall": result, "by_source": {}, "by_description": {}}))
    assert runner.verify_saved(tmp_path) == 5


def test_evaluation_blocks_query_time_fit(evaluation_fixture):
    catalog, qrels = evaluation_fixture
    retriever = SearchEngine(catalog).retriever

    class FitsAtQueryTime:
        def score_pairs(self, pairs):
            FeatureExtractor().fit(pairs)

    ranker = SearchEngine(catalog, "logistic", pair_scorer=FitsAtQueryTime())
    with pytest.raises(RuntimeError, match="Fit is forbidden"):
        runner.evaluate_catalog(catalog, qrels, {"bad": ranker}, retriever)
