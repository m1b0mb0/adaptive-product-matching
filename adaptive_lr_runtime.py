"""Load and score with the pinned Task 9.2 research artifact."""
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform

import numpy as np

import adaptive_lr
from frozen_method_artifact import _sha256
from frozen_v1_runtime import _OFFICIAL_CONFIG, _OFFICIAL_CONFIG_SHA256, _verify_runtime
from run_adaptive_lr import describe
from run_known_methods import _representation_metadata


ROOT = Path(__file__).resolve().parent
BUNDLE = Path("results/wdc_adaptive_lr/adaptive_lr.joblib")
B10_BUNDLE_ENV = "B10_BUNDLE_PATH"
BUNDLE_SHA256 = "1bcc7205befbf8b68b25503c35615ad70d6813dac114d294f163fd094fc1552b"
SUMMARY_SHA256 = "8b37ddb6dcd0cb779cc851e22bf328d7f85e4367af00eb9fff8da802061fdb8e"
ENCODER_SHA256 = "274d0a18f58c1ae454dce3dc6b97486e4c8ff9cc1ca3443d9f4fa6590dd970a3"


class AdaptiveLRCompatibilityError(ValueError):
    """The application runtime cannot use the pinned adaptive LR bundle."""


class AdaptiveLRPairScorer:
    def __init__(self, extractor, model, method):
        self.extractor = extractor
        self.model = model
        self.method = method

    def score_pairs(self, pairs: list[dict]) -> np.ndarray:
        if not pairs:
            return np.empty(0)
        design = adaptive_lr.design_matrix(self.extractor.transform(pairs).matrix, self.method)
        return self.model.predict_proba(design)[:, 1]


def load_adaptive_scorers(path: Path = ROOT / BUNDLE) -> dict[str, AdaptiveLRPairScorer]:
    summary_path = ROOT / "docs/search_system/wdc_adaptive_lr_summary.json"
    raw = summary_path.read_bytes()
    if sha256(raw).hexdigest() != SUMMARY_SHA256:
        raise ValueError("Task 9.2 result manifest checksum mismatch")
    reference = json.loads(raw)
    config = (ROOT / _OFFICIAL_CONFIG).read_bytes()
    if sha256(config).hexdigest() != _OFFICIAL_CONFIG_SHA256:
        raise ValueError("Official frozen configuration checksum mismatch")
    # The training summary pins the exact runtime. The existing v1 check
    # verifies the original extraction and similarity code used during fit.
    try:
        if (platform.python_version() != reference["python"]
                or any(version(p) != v for p, v in reference["packages"].items())):
            raise AdaptiveLRCompatibilityError("Adaptive LR runtime versions differ from Task 9.2")
    except PackageNotFoundError as error:
        raise AdaptiveLRCompatibilityError(f"Adaptive LR runtime is missing {error.name}") from error
    _verify_runtime(json.loads(config)["provenance"])
    if _sha256(Path(adaptive_lr.__file__), normalize_lf=True) != ENCODER_SHA256:
        raise ValueError("Adaptive LR feature encoder checksum mismatch")
    if (reference["artifacts"][BUNDLE.name] != BUNDLE_SHA256
            or reference["schema_version"] != adaptive_lr.SCHEMA_VERSION
            or reference["feature_names"] != {m: list(f) for m, f in adaptive_lr.FEATURE_NAMES.items()}):
        raise ValueError("Adaptive LR feature schema differs from Task 9.2")
    bundle = adaptive_lr.load_bundle(path, BUNDLE_SHA256)
    extractor = bundle["extractor"]
    if _representation_metadata(extractor, [])["vectorizers"] != reference["full_train"]["vectorizers"]:
        raise ValueError("Adaptive LR fitted extractor differs from Task 9.2")
    scorers = {}
    for name, model in bundle["models"].items():
        if (model.get_params() != reference["estimator_params"]
                or describe(model, name) != reference["full_train"]["models"][name]):
            raise ValueError(f"Adaptive LR fitted estimator differs from Task 9.2: {name}")
        scorers[name] = AdaptiveLRPairScorer(extractor, model, name)
    return scorers


def load_b10_scorer() -> AdaptiveLRPairScorer:
    """Expose only B10 from the pinned bundle, optionally at a configured path."""
    path = ROOT / Path(os.environ.get(B10_BUNDLE_ENV) or BUNDLE)
    return load_adaptive_scorers(path)["B10"]
