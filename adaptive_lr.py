"""Versioned input schema for the TRAIN-only adaptive LR experiment."""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from frozen_method_artifact import _load_verified_bundle
from logistic_baseline import DESIGN_FEATURE_NAMES, similarity_design_matrix
from matching import FeatureExtractor


SCHEMA_VERSION = 1
INTERACTIONS = ("similarity_title_x_missing_description", "similarity_title_x_missing_brand")
FEATURE_NAMES = {
    "A4": DESIGN_FEATURE_NAMES[:4],
    "A8": DESIGN_FEATURE_NAMES,
    "A10": DESIGN_FEATURE_NAMES + INTERACTIONS,
    "B10": DESIGN_FEATURE_NAMES + INTERACTIONS,
}
MODEL_PARAMS = {"C": 0.1, "class_weight": None, "solver": "lbfgs",
                "max_iter": 2000, "random_state": 20261101}


def design_matrix(similarities: np.ndarray, method: str) -> np.ndarray:
    size = len(FEATURE_NAMES[method])
    base = similarity_design_matrix(similarities)
    if size <= base.shape[1]:
        return base[:, :size]
    title = base[:, 0]
    return np.column_stack((base, title * (1 - base[:, 5]), title * (1 - base[:, 6])))


def load_bundle(path: Path, expected_sha256: str) -> dict:
    """Load the exact bytes identified by a trusted result manifest."""
    bundle = _load_verified_bundle(path, expected_sha256)
    if (not isinstance(bundle, dict) or bundle.get("schema_version") != SCHEMA_VERSION
            or bundle.get("feature_names") != FEATURE_NAMES
            or not isinstance(bundle.get("extractor"), FeatureExtractor)
            or not isinstance(bundle.get("models"), dict) or bundle["models"].keys() != FEATURE_NAMES.keys()):
        raise ValueError("Invalid adaptive LR bundle schema")
    bundle["extractor"].transform([])
    for method, model in bundle["models"].items():
        if (not isinstance(model, LogisticRegression)
                or getattr(model, "n_features_in_", None) != len(FEATURE_NAMES[method])
                or not np.array_equal(model.classes_, [0, 1])):
            raise ValueError(f"Invalid fitted adaptive LR estimator: {method}")
    return bundle
