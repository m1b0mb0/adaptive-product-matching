from itertools import combinations

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from adaptive_lr import FEATURE_NAMES, INTERACTIONS, design_matrix, load_bundle
from logistic_baseline import DESIGN_FEATURE_NAMES
from matching import FeatureExtractor
from run_adaptive_lr import augment, fit_models, predict
from run_known_methods import entity_folds, sha256


@pytest.fixture
def pairs():
    def pair(a, b):
        row = {"label": int(a[0] == b[0])}
        for side, (cluster, offset) in (("left", a), ("right", b)):
            row.update({f"cluster_id_{side}": str(cluster), f"id_{side}": f"{cluster}-{offset}",
                        f"title_{side}": f"Camera model CP1234{cluster}",
                        f"brand_{side}": "Canon",
                        f"description_{side}": f"Digital camera {cluster} with lens"})
        return row

    return ([pair((i, 1), (i, 2)) for i in range(6)]
            + [pair((a, 1), (b, 1)) for a, b in combinations(range(6), 2)])


def test_design_schema_and_interaction_with_missing_context():
    similarities = np.array([[.7, np.nan, 0., np.nan], [.4, 0., np.nan, 1.],
                             [np.nan, .3, np.nan, 0.]])
    expected = [
        [.7, 0., 0., 0., 1., 0., 1., 0., .7, 0.],
        [.4, 0., 0., 1., 1., 1., 0., 1., 0., .4],
        [0., .3, 0., 0., 0., 1., 0., 1., 0., 0.],
    ]
    assert FEATURE_NAMES["A4"] == DESIGN_FEATURE_NAMES[:4]
    assert FEATURE_NAMES["A8"] == DESIGN_FEATURE_NAMES
    assert FEATURE_NAMES["A10"] == FEATURE_NAMES["B10"] == DESIGN_FEATURE_NAMES + INTERACTIONS
    for name, columns in FEATURE_NAMES.items():
        np.testing.assert_array_equal(design_matrix(similarities, name), np.array(expected)[:, :len(columns)])


def test_augmentation_stays_within_fit_entities_and_reuses_mask_per_offer(pairs):
    for split in entity_folds(pairs):
        fit = [pairs[i] for i in split["fit_indices"]]
        held = [pairs[i] for i in split["eval_indices"]]
        copies, masks, _ = augment(fit)
        held_ids = {p[f"id_{side}"] for p in held for side in ("left", "right")}
        held_clusters = {p[f"cluster_id_{side}"] for p in held for side in ("left", "right")}
        assert not held_clusters.intersection(p[f"cluster_id_{side}"] for p in fit for side in ("left", "right"))
        assert {p["label"] for p in fit} == {p["label"] for p in held} == {0, 1}
        for field, ids in masks.items():
            assert len(ids) == len({p[f"id_{side}"] for p in fit for side in ("left", "right")}) // 2
            assert held_ids.isdisjoint(ids)
        for original, copy in zip(fit, copies, strict=True):
            assert original["label"] == copy["label"]
            for side in ("left", "right"):
                offer_id = original[f"id_{side}"]
                assert copy[f"id_{side}"] == offer_id and offer_id not in held_ids
                assert copy[f"title_{side}"] == original[f"title_{side}"]
                for field, masked in masks.items():
                    assert copy[f"{field}_{side}"] == ("" if offer_id in masked else original[f"{field}_{side}"])


def test_one_original_extractor_and_preserved_training_weight(pairs, monkeypatch):
    original_fit = FeatureExtractor.fit
    estimator_fit = LogisticRegression.fit
    fitted, samples = [], []

    def fit(extractor, rows):
        fitted.append(rows)
        return original_fit(extractor, rows)

    def model_fit(model, X, y, sample_weight=None):
        samples.append((X, y, sample_weight))
        return estimator_fit(model, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(FeatureExtractor, "fit", fit)
    monkeypatch.setattr(LogisticRegression, "fit", model_fit)
    bundle, metadata, _ = fit_models(pairs)
    assert fitted == [pairs] and fitted[0] is pairs
    assert all(weights is None for _, _, weights in samples[:3])
    original = bundle["extractor"].transform(pairs).matrix
    for (X, _, _), name in zip(samples, FEATURE_NAMES):
        np.testing.assert_array_equal(X[:len(pairs)], design_matrix(original, name))
    _, y, w = samples[-1]
    a, b = np.split(w, 2)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a + b, np.ones(len(pairs)))
    np.testing.assert_array_equal(*np.split(y, 2))
    assert metadata["augmentation"]["total_weight_by_class"] == {"0": 15.0, "1": 6.0}


def test_bundle_round_trip_preserves_all_predictions(pairs, tmp_path):
    bundle, _, _ = fit_models(pairs)
    path = tmp_path / "new.joblib"
    joblib.dump(bundle, path, compress=3)
    restored = load_bundle(path, sha256(path))
    for name, scores in predict(bundle, pairs).items():
        np.testing.assert_array_equal(scores, predict(restored, pairs)[name])
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_bundle(path, "0" * 64)
