"""Verified application loader for the frozen Catalog-Adaptive B10 estimator."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform

import numpy as np
from sklearn.linear_model import LogisticRegression

import adaptive_lr
from frozen_method_artifact import _load_verified_bundle, _sha256


ROOT = Path(__file__).resolve().parent
CA_B10_BUNDLE_ENV = "CA_B10_BUNDLE_PATH"
BUNDLE = Path("results/wdc_catalog_adaptive_lr/catalog_lr.joblib")
BUNDLE_SHA256 = "c5220e08bb8f80ce6d0acf73523b79125840102585ec00ec06cc069c6ff885b1"
REFERENCE = Path("docs/search_system/catalog_adaptive_lr_development_summary.json")
REFERENCE_SHA256 = "c8cb0db38118c8e35c13da0c4c447aada9cb4b1b1fed75333153d001db9ebc18"
METHOD = "CA-B10"
SCORING_SHA256_LF = {
    "matching.py": "038f58693212c6eb04ed8a55e050ba43ea34270c0277f849fac953b92d6e72ab",
    "logistic_baseline.py": "0a6485677e184cf85c75551effd404dcece31ee296baf506544dc4176bcf57ec",
    "adaptive_lr.py": "274d0a18f58c1ae454dce3dc6b97486e4c8ff9cc1ca3443d9f4fa6590dd970a3",
    "adaptive_lr_runtime.py": "0ca9c96cda59cdef37616ab19ea823239c7a9028cc81d0b12903e2f58ec6bead",
    "product_catalog.py": "e36f7a4288a97b149a19f1703207009970a5bd89a8243b90ac138970bfe7036a",
}


class CAB10CompatibilityError(ValueError):
    """The runtime cannot use the pinned CA-B10 scoring contract."""


def _verify_runtime(reference: dict) -> None:
    environment = reference["environment"]
    if platform.python_version() != environment["python"]:
        raise CAB10CompatibilityError(f"CA-B10 requires Python {environment['python']}")
    for package, expected in environment["packages"].items():
        try:
            actual = version(package)
        except PackageNotFoundError as error:
            raise CAB10CompatibilityError(f"CA-B10 requires {package}=={expected}") from error
        if actual != expected:
            raise CAB10CompatibilityError(f"CA-B10 requires {package}=={expected}")
    for file, expected in SCORING_SHA256_LF.items():
        if _sha256(ROOT / file, normalize_lf=True) != expected:
            raise CAB10CompatibilityError(f"CA-B10 scoring code checksum mismatch: {file}")


def _verify_model(bundle: object, reference: dict) -> LogisticRegression:
    fields = adaptive_lr.FEATURE_NAMES["B10"]
    if (not isinstance(bundle, dict) or type(bundle.get("schema_version")) is not int
            or bundle["schema_version"] != adaptive_lr.SCHEMA_VERSION or "extractor" in bundle):
        raise ValueError("Invalid CA-B10 bundle schema")
    try:
        model = bundle["models"][METHOD]
        if (tuple(bundle["features"][METHOD]) != fields or tuple(reference["config"]["features"][METHOD]) != fields
                or not isinstance(model, LogisticRegression)
                or model.n_features_in_ != len(fields) or not np.array_equal(model.classes_, [0, 1])):
            raise ValueError("Invalid CA-B10 feature or fitted class schema")
        training = reference["training"]
        description = training["models"][METHOD]
        if (model.get_params() != training["estimator_params"]
                or not np.array_equal(model.coef_, [[description["coefficients"][name] for name in fields]])
                or not np.array_equal(model.intercept_, [description["intercept"]])
                or not np.array_equal(model.n_iter_, description["n_iter"])):
            raise ValueError("CA-B10 fitted parameters differ from Task 12.1")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Incomplete CA-B10 fitted metadata") from error
    for array in (model.coef_, model.intercept_, model.classes_, model.n_iter_):
        array.setflags(write=False)
    return model


def load_ca_b10_model(path: str | Path | None = None) -> LogisticRegression:
    """Verify the receipt, runtime, exact bytes and fitted estimator before use."""
    raw = (ROOT / REFERENCE).read_bytes()
    if sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("CA-B10 result manifest checksum mismatch")
    reference = json.loads(raw)
    if reference["bundles"][BUNDLE.name] != BUNDLE_SHA256:
        raise ValueError("CA-B10 bundle checksum differs from the pinned manifest")
    _verify_runtime(reference)
    artifact = ROOT / Path(path if path is not None else os.environ.get(CA_B10_BUNDLE_ENV) or BUNDLE)
    return _verify_model(_load_verified_bundle(artifact, BUNDLE_SHA256), reference)
