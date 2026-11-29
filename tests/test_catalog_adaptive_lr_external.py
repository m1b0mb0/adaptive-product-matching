"""Preparation and external ranking contracts without fitting a classifier."""
from types import SimpleNamespace

import numpy as np
import pytest

from catalog_import import parse_catalog
from prepare_amazon_google import GOLD, import_files, price_fields, qrels, read
from product_catalog import ProductOffer, offer_to_pair
from run_catalog_adaptive_lr import CA_SCHEMA, DIAGNOSTIC, METHODS, catalog_extractor, evaluate
from run_catalog_adaptive_lr_external import cached_extractor, contrasts, traces
from search_system import TfidfCandidateRetriever


def offers():
    return {k: ProductOffer(k, title, description=description, brand=brand, source=source,
                           attributes={"price": "0", "priceCurrency": ""})
            for k, title, description, brand, source in (
                ("amazon:A", "camera mx100", "lens", "Canon", "Amazon.com"),
                ("amazon:B", "camera mx101", "z" * 4300, "", "Amazon.com"),
                ("google:C", "camera mx100 kit", "lens", "Canon", "Google Products"),
                ("google:D", "camera mx100 lens", "", "", "Google Products"),
                ("google:E", "camera mx101 kit", "zoom", "", "Google Products"),
            )}


def test_pinned_archive_and_import_projection(tmp_path):
    folder = tmp_path / "unexpected.zip"
    folder.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        read(folder)
    source = offers()
    files = import_files(source)
    batch = parse_catalog(files["amazon_1.json"], "json")
    assert [o.external_id for o in batch] == ["A", "B"]
    assert len(batch[1].description) == 4096 and len(source["amazon:B"].description) == 4300
    assert price_fields("12.5 gbp") == {"price": "12.5", "currency": "GBP"}
    assert price_fields("12.5") == {"price": "12.5", "currency": ""}


def test_explicit_many_partner_qrels_and_unlabeled_candidates():
    rows = [{ "idAmazon": "A", "idGoogleBase": k} for k in ("C", "D")]
    gold, stats = qrels({GOLD: rows}, offers())
    assert gold == {"amazon:A": ["google:C", "google:D"], "google:C": ["amazon:A"], "google:D": ["amazon:A"]}
    assert stats["without_qrels"] == 2 and stats["directed_qrels"] == 4
    with pytest.raises(ValueError, match="Duplicate"):
        qrels({GOLD: rows + rows}, offers())
    with pytest.raises(ValueError, match="endpoint"):
        qrels({GOLD: [{"idAmazon": "X", "idGoogleBase": "C"}]}, offers())


def test_cached_transform_keeps_sparse_values_and_masks():
    d = offers()
    extractor = catalog_extractor(d)
    pairs = [offer_to_pair(a, b) for a in d.values() for b in reversed(list(d.values()))]
    cached = cached_extractor(extractor, d, pairs)
    np.testing.assert_array_equal(extractor.transform(pairs[::-1]).matrix, cached.transform(pairs[::-1]).matrix)


def test_external_single_cross_source_retrieval_and_fixed_candidate_pools(monkeypatch):
    d = offers()
    gold = {"amazon:A": frozenset({"google:C", "google:D"}),
            "google:C": frozenset({"amazon:A"}), "google:D": frozenset({"amazon:A"})}
    extractor = catalog_extractor(d)

    class ConstantModel:
        def predict_proba(self, x):
            return np.full((len(x), 2), .5)

    model = ConstantModel()
    medium = {"extractor": extractor, "model": model}
    ca = {"models": dict.fromkeys(CA_SCHEMA, model)}
    history = dict.fromkeys(("A8", "B10"), SimpleNamespace(extractor=extractor, model=model))
    retrieve, calls = TfidfCandidateRetriever.retrieve, []

    def observed(self, query, *args, **kw):
        calls.append(query)
        assert kw["other_sources_only"]
        return retrieve(self, query, *args, **kw)

    monkeypatch.setattr(TfidfCandidateRetriever, "retrieve", observed)
    result = evaluate(d, gold, medium, ca, history, queries=sorted(gold), diagnostic=True, other_sources_only=True,
                      prepare_extractor=lambda ext: cached_extractor(ext, d, [offer_to_pair(d["amazon:A"], d["google:E"])]))
    assert calls == sorted(gold)
    rows = traces(result, d, gold)
    first = rows[0]
    assert first["brand_stratum"] == first["description_stratum"] == "some"
    assert "google:E" in first["candidate_ids"] and "amazon:B" not in first["candidate_ids"]
    assert set(first["ranking"]) == {*METHODS, DIAGNOSTIC}
    assert all(set(r["offer_ids"]) == set(first["candidate_ids"]) for r in first["ranking"].values())
    assert contrasts(rows)["CA-B10 vs Medium-B10"]["unchanged"] == 3
