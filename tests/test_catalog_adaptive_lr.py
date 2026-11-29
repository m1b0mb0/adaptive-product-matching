"""Research-only contracts for the Catalog-Adaptive LR experiment."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from adaptive_lr import FEATURE_NAMES, design_matrix
from adaptive_lr_runtime import AdaptiveLRPairScorer
from catalog_adaptive_lr_data import catalog_and_qrels, cohort, digest, encoded, require_disjoint
from catalog_missingness import mask_catalog
from matching import FeatureExtractor
from prepare_validation import metadata_index
from run_adaptive_lr import MASK_FIELDS, MASK_SEED, augment
from run_catalog_adaptive_lr import (
    DIAGNOSTIC, METHODS, aggregate, bundle_bytes, catalog_extractor, evaluate, fit, gates,
    load_study_bundles, snapshot, trace_rows, verify_trace,
)
from run_known_methods import _representation_metadata
from search_system import TfidfCandidateRetriever


def annotations(prefix):
    offers = [
        ("1", "A", "Lens MX120 camera", "Canon glass", "Canon"),
        ("2", "A", "Lens MX120 camera pro", "Lens option", "Canon"),
        ("3", "B", "Lens BX440 camera", "Other lens kit", "Nikon"),
        ("4", "B", "Lens BX440 camera new", "Zoom glass", "Nikon"),
    ]
    fields = ("id", "cluster_id", "title", "description", "brand")
    result = []
    for a, b, label in ((0, 1, 1), (2, 3, 1), (0, 2, 0), (1, 3, 0)):
        row = {"label": label}
        for index, side in ((a, "left"), (b, "right")):
            for field, value in zip(fields, offers[index], strict=True):
                row[f"{field}_{side}"] = prefix + " " + value if field != "brand" else value
        result.append(row)
    return result


def test_unseen_cohort_excludes_all_edges_touching_old_cluster():
    train, dev = annotations("TRAIN"), annotations("DEV")
    mixed = train + dev + [{**dev[2], **{k: v for k, v in train[0].items() if k.endswith("_right")}}]
    fit_index = metadata_index(train)
    assert cohort(mixed, fit_index.cluster_ids) == dev
    with pytest.raises(ValueError, match="overlaps"):
        require_disjoint(metadata_index(mixed), {"train": fit_index})
    assert not any(require_disjoint(metadata_index(dev), {"train": fit_index})["train"].values())
    catalog, qrels = catalog_and_qrels(dev)
    assert len(qrels) == len(catalog) == 4 and all(len(v) == 1 for v in qrels.values())


def test_catalog_document_dedup_and_clean_medium_is_shared():
    rows = annotations("TRAIN")
    catalog, _ = catalog_and_qrels(rows)
    dedup = catalog_extractor(dict(reversed(list(catalog.items()))))
    baseline = FeatureExtractor().fit(rows + rows)
    assert _representation_metadata(dedup, []) == _representation_metadata(baseline, [])
    model, _, meta = fit(rows)
    assert _representation_metadata(model["extractor"], [])["vectorizers"] == meta["training_vectorizers"]["clean_shared"]
    assert meta["training_vectorizers"]["clean_shared"]["description"] != meta["training_vectorizers"]["catalog_masked"]["description"]


def test_masks_preserve_gold_and_uniform_pair_weight():
    pairs = annotations("TRAIN")
    gold = [p["label"] for p in pairs]
    catalog, qrels = catalog_and_qrels(pairs)
    copies, removed, _ = augment(pairs)
    assert [p["label"] for p in copies] == gold == [p["label"] for p in pairs]
    masked = mask_catalog(catalog, MASK_FIELDS, MASK_SEED)
    assert all(masked[q].title == offer.title for q, offer in catalog.items())
    assert set(removed) == MASK_FIELDS and all(len(ids) == 2 for ids in removed.values())
    assert all(q in qrels[p] for q, matches in qrels.items() for p in matches)
    _, _, meta = fit(pairs)
    assert meta["augmentation"]["total_weight_by_class"] == {"0": 2, "1": 2}
    assert meta["augmentation"]["weight_per_clean_view"] == meta["augmentation"]["weight_per_masked_view"] == .5


def test_fit_determinism_schema_reloading_and_effective_title(tmp_path):
    pairs = annotations("TRAIN")
    left, right = fit(pairs), fit(pairs)
    hashes = {}
    for name, a, b in zip(("medium_b10.joblib", "catalog_lr.joblib"), left[:2], right[:2], strict=True):
        data = bundle_bytes(a)
        assert data == bundle_bytes(b)
        (tmp_path / name).write_bytes(data)
        hashes[name] = digest(data)
    assert left[2] == right[2]
    medium, ca = load_study_bundles(tmp_path, hashes)
    assert medium["features"] == FEATURE_NAMES["B10"] and "extractor" not in ca
    for name, model in ca["models"].items():
        schema = name.removeprefix("CA-")
        assert ca["features"][name] == FEATURE_NAMES[schema]
        d = design_matrix(np.array([[.1, np.nan, np.nan, .1], [.2, np.nan, np.nan, .1]]), schema)
        beta = left[2]["models"][name]["effective_title_coefficient"]["description=0,brand=0"]
        np.testing.assert_allclose(np.diff(model.decision_function(d)) / .1, [beta], atol=1e-13, rtol=0)
    (tmp_path / "medium_b10.joblib").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA|checksum|hash"):
        load_study_bundles(tmp_path, hashes)


def test_development_single_retrieval_no_supervised_fit_shared_pool_and_replay(monkeypatch):
    mb, ca, _ = fit(annotations("TRAIN"))
    dev = annotations("DEV")
    catalog, qrels = catalog_and_qrels(dev)
    clusters = {p[f"id_{s}"]: p[f"cluster_id_{s}"] for p in dev for s in ("left", "right")}
    historical = {"A8": AdaptiveLRPairScorer(mb["extractor"], ca["models"]["CA-A8"], "A8"),
                  "B10": SimpleNamespace(model=mb["model"])}
    saved_models = snapshot({"medium": mb["model"], **ca["models"]})
    original, calls = TfidfCandidateRetriever.retrieve, []

    def observed(self, query, *args, **kw):
        calls.append(query)
        return original(self, query, *args, **kw)

    def forbidden(*args, **kwargs):
        pytest.fail("Development called supervised fit")

    monkeypatch.setattr(TfidfCandidateRetriever, "retrieve", observed)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    clean = evaluate(catalog, qrels, mb, ca, historical, diagnostic=True)
    assert calls == sorted(catalog)
    masked = evaluate(mask_catalog(catalog, MASK_FIELDS, 11), qrels, mb, ca, historical)
    assert calls == sorted(catalog) * 2
    assert snapshot({"medium": mb["model"], **ca["models"]}) == saved_models
    assert evaluate(catalog, qrels, mb, ca, historical, diagnostic=True) == clean
    assert set(clean["ranking"]) == {*METHODS, DIAGNOSTIC}
    for q, row in clean["per_query"].items():
        pool = row["candidate_ids"]
        other = masked["per_query"][q]
        assert (pool, row["retrieval_scores"]) == (other["candidate_ids"], other["retrieval_scores"])
        assert all(set(s["offer_ids"]) == set(pool) for s in row["ranking"].values())
    trace = trace_rows(clean, qrels, clusters)
    metrics = aggregate(clean, trace)
    raw = b"".join(encoded(r) + b"\n" for r in trace)
    assert verify_trace(raw, metrics, qrels) == len(qrels)
    bad = json.loads(raw.splitlines()[0])
    bad["qrels"] = []
    with pytest.raises(ValueError, match="qrels"):
        verify_trace(b"\n".join([encoded(bad), *raw.splitlines()[1:]]), metrics, qrels)


def test_gate_is_inclusive_at_preregistered_boundaries():
    clean = {k: {"mrr_at_5": val} for k, val in (("CA-B10", .505), ("Medium-B10", .5), ("Historical-B10", .505))}
    masked = {k: {"mrr_at_5": {"mean": val}} for k, val in (("CA-B10", .5), ("Medium-B10", .505), ("Historical-B10", .505))}
    checks = gates(clean, masked, 500)
    assert all(c["passed"] for c in checks.values())
    assert checks["clean_vs_medium"]["delta"] == .005
    assert checks["masked_vs_medium"]["delta"] == -.005
