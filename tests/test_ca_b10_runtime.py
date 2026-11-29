from copy import deepcopy
import json

import numpy as np
import pytest

import ca_b10_runtime as runtime
import frozen_method_artifact
from adaptive_lr_runtime import AdaptiveLRPairScorer
from final_evaluation import no_fit
from product_catalog import ProductOffer, offer_to_pair
from run_catalog_adaptive_lr import catalog_extractor, load_study_bundles
from run_catalog_adaptive_lr_external import BUNDLES, STUDY_MODELS
from search_system import SearchEngine


def test_verified_model_is_the_original_fitted_ca_estimator(monkeypatch, tmp_path):
    path = tmp_path / "verified-copy.joblib"
    path.write_bytes((runtime.ROOT / runtime.BUNDLE).read_bytes())
    monkeypatch.setenv(runtime.CA_B10_BUNDLE_ENV, str(path))
    with no_fit():
        app = runtime.load_ca_b10_model()
        _, research = load_study_bundles(STUDY_MODELS, BUNDLES)
    expected = research["models"]["CA-B10"]
    assert app.get_params() == expected.get_params()
    for name in ("coef_", "intercept_", "classes_", "n_iter_"):
        actual = getattr(app, name)
        assert np.array_equal(actual, getattr(expected, name)) and not actual.flags.writeable


@pytest.mark.parametrize("fault", ["artifact", "manifest", "runtime", "scoring"])
def test_verification_failures_stop_before_deserializing(monkeypatch, tmp_path, fault):
    def forbidden_load(*args):
        pytest.fail("CA-B10 deserialized before all checks passed")

    monkeypatch.setattr(frozen_method_artifact.joblib, "load", forbidden_load)
    method = runtime.ROOT / runtime.BUNDLE
    if fault == "artifact":
        method = tmp_path / "corrupt.joblib"
        method.write_bytes(b"not the pinned artifact")
    elif fault == "manifest":
        manifest = tmp_path / "receipt.json"
        manifest.write_bytes(b"{}")
        monkeypatch.setattr(runtime, "REFERENCE", manifest)
    elif fault == "runtime":
        monkeypatch.setattr(runtime.platform, "python_version", lambda: "0.0.0")
    else:
        monkeypatch.setattr(runtime, "_sha256", lambda *args, **kwargs: "0" * 64)
    with pytest.raises(ValueError, match="CA-B10|checksum"):
        runtime.load_ca_b10_model(method)


@pytest.mark.parametrize("broken", ["feature_order", "coefficient", "extractor"])
def test_rejects_different_fitted_metadata(broken):
    reference = json.loads((runtime.ROOT / runtime.REFERENCE).read_bytes())
    bundle = deepcopy(runtime._load_verified_bundle(runtime.ROOT / runtime.BUNDLE, runtime.BUNDLE_SHA256))
    if broken == "feature_order":
        bundle["features"]["CA-B10"] = bundle["features"]["CA-B10"][::-1]
    elif broken == "coefficient":
        bundle["models"]["CA-B10"].coef_[0, 0] = 0
    else:
        bundle["extractor"] = None
    with pytest.raises(ValueError, match="CA-B10"):
        runtime._verify_model(bundle, reference)


def test_application_exactly_matches_research_scorer_and_never_fits_during_search():
    catalog = {offer.offer_id: offer for offer in (
        ProductOffer("q", "Example MT-420 motor", "replacement motor copper windings", "Example", "A"),
        ProductOffer("b", "MT420 Example motor", "", "Example", "B"),
        ProductOffer("c", "Example MT-421 motor", "copper windings", "Different", "B"),
        ProductOffer("d", "Example MT-420 motor", "", "", "B"),
        ProductOffer("empty", "", "", "", "C"),
    )}
    model = runtime.load_ca_b10_model()
    app = SearchEngine(catalog, method="ca-b10", ca_b10_model=model)
    _, research = load_study_bundles(STUDY_MODELS, BUNDLES)
    extractor = catalog_extractor(catalog)
    expected = AdaptiveLRPairScorer(extractor, research["models"]["CA-B10"], "B10")
    reference = SearchEngine(catalog, "logistic", pair_scorer=expected)
    state = tuple(array.tobytes() for array in (model.coef_, model.intercept_, model.classes_, model.n_iter_))
    # Exercise missing, observed disagreement and a zero-vector title.
    pairs = [offer_to_pair(catalog["q"], offer) for offer in catalog.values()]
    with no_fit():
        np.testing.assert_array_equal(app.extractor.transform(pairs).matrix, extractor.transform(pairs).matrix)
        np.testing.assert_array_equal(app.pair_scorer.score_pairs(pairs), expected.score_pairs(pairs))
        pool = reference.retrieve("q", other_sources_only=True)
        assert app.retrieve("q", other_sources_only=True) == pool
        result = app.search("q", other_sources_only=True)
        assert result == reference.rank_candidates(catalog["q"], pool)
        assert app.search("q", other_sources_only=True) == result
        assert app.search("empty") == []
    assert tuple(array.tobytes() for array in (model.coef_, model.intercept_, model.classes_, model.n_iter_)) == state
