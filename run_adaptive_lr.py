"""Fit and audit the four predeclared LR variants on the original WDC TRAIN only."""
import argparse
from collections import Counter
from itertools import product
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean
import subprocess

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from adaptive_lr import FEATURE_NAMES, INTERACTIONS, MODEL_PARAMS, SCHEMA_VERSION, design_matrix, load_bundle
from audit_wdc import read_pairs, summary
from catalog_missingness import mask_catalog
from frozen_v1_runtime import load_logistic_scorer
from matching import FIELDS, FeatureExtractor, norm
from prepare_final_method import json_digest
from product_catalog import _add_offer, _wdc_offer, offer_to_pair
from run_experiment import labels
from run_known_methods import INTEGRITY_FIELDS, PARTITION_SEED, TRAIN_PATH, _representation_metadata, entity_folds, sha256


CONFIG = Path("docs/final_method/frozen_configuration.json")
MASK_FIELDS = frozenset({"brand", "description"})
MASK_SEED = 20261102
CONTRASTS = (("A8", "A4"), ("A10", "A8"), ("B10", "A10"))
CONTROL_PAIRS = (
    {},
    {"brand_left": "Canon", "brand_right": "Nikon"},
    {"title_left": "ЖЖЖЖ", "title_right": "ЖЖЖЖ"},
    {"title_left": "Canon EOS AX12345", "title_right": "Canon EOS AX12345 camera",
     "description_left": "digital camera", "description_right": "camera with lens",
     "brand_left": "Canon", "brand_right": "CANON"},
)


def augment(pairs):
    catalog = {}
    for pair in pairs:
        for side in ("left", "right"):
            _add_offer(catalog, _wdc_offer(pair, side, "TRAIN fit"), "TRAIN fit")
    masked = mask_catalog(catalog, MASK_FIELDS, MASK_SEED)
    removed = {field: sorted(key for key, offer in catalog.items()
                             if getattr(offer, field) != getattr(masked[key], field))
               for field in sorted(MASK_FIELDS)}
    affected = set().union(*removed.values())
    copies = []
    for pair in pairs:
        projected = offer_to_pair(*(masked[str(pair[f"id_{s}"]).strip()] for s in ("left", "right")))
        copies.append(projected | {"label": pair["label"]})
    unchanged = sum(not any(row[f"id_{side}"] in affected for side in ("left", "right")) for row in copies)
    return copies, removed, {
        "offers": len(catalog), "copies": len(copies), "unchanged_offer_text_pairs": unchanged,
        "mask_sha256": json_digest(removed),
        "nonempty_offers": {k: sum(bool(norm(getattr(offer, k))) for offer in catalog.values()) for k in removed},
        "masked_offers": {k: len(v) for k, v in removed.items()},
    }


def support(matrix, y):
    patterns = {"".join(map(str, map(int, mask))): {"0": 0, "1": 0}
                for mask in product((0, 1), repeat=len(FIELDS))}
    for row, label in zip(~np.isnan(matrix), y, strict=True):
        patterns["".join(map(str, map(int, row)))][str(label)] += 1
    design = design_matrix(matrix, "A10")
    interactions = {}
    for column, name in enumerate(INTERACTIONS, 8):
        active = design[:, column] != 0
        interactions[name] = {
            str(label): int(np.count_nonzero(active & (y == label))) for label in (0, 1)
        }
    return {"availability_patterns": patterns, "nonzero_interactions": interactions}


def fit_models(pairs):
    # The extractor sees only original fit rows. Every variant shares it.
    extractor = FeatureExtractor().fit(pairs)
    original = extractor.transform(pairs).matrix
    copies, mask, augmentation = augment(pairs)
    masked = extractor.transform(copies).matrix
    y = labels(pairs)
    copy_y = labels(copies)
    np.testing.assert_array_equal(copy_y, y)
    unchanged = np.all((original == masked) | (np.isnan(original) & np.isnan(masked)), axis=1)
    augmentation["unchanged_feature_pairs"] = int(unchanged.sum())
    weights = np.full(2 * len(pairs), 0.5)
    augmentation["weight_per_original"] = 1.0
    augmentation["weight_per_copy"] = 0.5
    augmentation["weight_per_clean_view"] = 0.5
    augmentation["total_weight_by_class"] = {
        str(label): float(weights[np.concatenate((y, copy_y)) == label].sum()) for label in (0, 1)
    }
    models = {}
    for method in FEATURE_NAMES:
        model = LogisticRegression(**MODEL_PARAMS)
        if method == "B10":
            model.fit(design_matrix(np.concatenate((original, masked)), method), np.concatenate((y, copy_y)),
                      sample_weight=weights)
        else:
            model.fit(design_matrix(original, method), y)
        if np.any(model.n_iter_ >= model.max_iter):
            raise ValueError(f"{method} reached the iteration limit")
        models[method] = model
    metadata = {
        "augmentation": augmentation, "original_fit_support": support(original, y),
        "masked_fit_support": support(masked, copy_y),
        "models": {name: describe(model, name) for name, model in models.items()},
        "vectorizers": _representation_metadata(extractor, pairs)["vectorizers"],
    }
    bundle = {"schema_version": SCHEMA_VERSION, "feature_names": FEATURE_NAMES,
              "extractor": extractor, "models": models}
    return bundle, metadata, mask


def describe(model, method):
    weights = dict(zip(FEATURE_NAMES[method], model.coef_[0].tolist(), strict=True))
    context = {
        f"description={description},brand={brand}": (
            weights["similarity_title"] + (1 - description) * weights.get(INTERACTIONS[0], 0)
            + (1 - brand) * weights.get(INTERACTIONS[1], 0)
        ) for description, brand in product((0, 1), repeat=2)
    }
    return {"intercept": float(model.intercept_[0]), "coefficients": weights,
            "effective_title_coefficient": context, "n_iter": model.n_iter_.tolist()}


def predict(bundle, pairs):
    matrix = bundle["extractor"].transform(pairs).matrix
    return {name: model.predict_proba(design_matrix(matrix, name))[:, 1]
            for name, model in bundle["models"].items()}


def metrics(y, scores):
    return {"average_precision": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "log_loss": float(log_loss(y, scores, labels=[0, 1]))}


def evaluation(y, scores):
    table = {method: metrics(y, result) for method, result in scores.items()}
    return {"metrics": table, "contrasts": {
        f"{a}-{b}": {name: value - table[b][name] for name, value in table[a].items()}
        for a, b in CONTRASTS
    }}


def verify_historical_a8(bundle, pairs, reference, historical):
    expected = reference["full_train_fit"]
    actual = _representation_metadata(bundle["extractor"], pairs)
    if actual != expected["representation"]:
        raise ValueError("A8 TRAIN vocabulary, IDF or fit membership differs from the historical LR")
    if list(FEATURE_NAMES["A8"]) != expected["logistic"]["feature_order"]:
        raise ValueError("A8 feature order differs from the historical LR")
    model = bundle["models"]["A8"]
    if model.get_params() != historical.model._fitted_model().get_params():
        raise ValueError("A8 parameters differ from the historical LR")
    reference_coef = np.r_[expected["logistic"]["intercept"], expected["logistic"]["coefficients"]]
    fitted_coef = np.r_[model.intercept_, model.coef_[0]]
    np.testing.assert_allclose(fitted_coef, reference_coef, rtol=0, atol=1e-12)
    comparisons = {}
    for name, rows in (("synthetic_controls", list(CONTROL_PAIRS)), ("original_train", pairs)):
        old = historical.score_pairs(rows)
        new = predict(bundle, rows)["A8"]
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-12)
        comparisons[name] = {"n": len(rows), "max_abs_difference": float(np.max(np.abs(old - new))),
                             "exact": bool(np.array_equal(old, new))}
    return {"representation_exact": True, "feature_order_exact": True, "parameters_exact": True,
            "coefficients_exact": bool(np.array_equal(fitted_coef, reference_coef)),
            "coefficients_max_abs_difference": float(np.max(np.abs(fitted_coef - reference_coef))),
            "prediction_comparisons": comparisons, "absolute_tolerance": 1e-12}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def run(out_dir: Path):
    if out_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {out_dir}")
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Use a clean checkout to record the experiment revision")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    historical = load_logistic_scorer()
    reference = json.loads(CONFIG.read_bytes())
    train_sha = sha256(TRAIN_PATH)
    if train_sha != reference["provenance"]["train_sha256"]:
        raise ValueError("TRAIN differs from the historical fit")
    pairs = read_pairs(TRAIN_PATH)
    audit = summary(pairs)
    if (audit["pairs"] != 2500 or audit["labels"] != {"0": 2000, "1": 500}
            or audit["unique_offers"] != 1000 or audit["unique_clusters"] != 500
            or any(audit[key] for key in INTEGRITY_FIELDS)):
        raise ValueError("Historical TRAIN counts or integrity checks failed")
    splits = entity_folds(pairs)
    folds, masks, oof = [], {}, {}
    for split in splits:
        fit = [pairs[i] for i in split["fit_indices"]]
        held_indices = split["eval_indices"]
        if set(oof).intersection(held_indices):
            raise ValueError("An original pair occurs in multiple held-out folds")
        held = [pairs[i] for i in held_indices]
        y = labels(held)
        bundle, info, masks[f"fold_{split['fold']}"] = fit_models(fit)
        scores = predict(bundle, held)
        folds.append({
            **{key: split[key] for key in ("fold", "fit_summary", "eval_summary", "excluded_summary", "overlaps")},
            **info, "held_out_support": support(bundle["extractor"].transform(held).matrix, y),
            **evaluation(y, scores),
        })
        oof.update({idx: {"fold": split["fold"], "label": int(y[j]),
                          "scores": {name: float(values[j]) for name, values in scores.items()}}
                    for j, idx in enumerate(held_indices)})

    pooled = [oof[index] for index in sorted(oof)]
    y = np.array([row["label"] for row in pooled])
    pooled_report = evaluation(y, {name: [row["scores"][name] for row in pooled] for name in FEATURE_NAMES})
    pooled_report.update(pairs=len(pooled), positives=int(y.sum()), negatives=int((y == 0).sum()),
                         pairs_never_held_out=len(pairs) - len(pooled))
    macro = {name: {key: mean(fold["metrics"][name][key] for fold in folds)
                    for key in pooled_report["metrics"][name]} for name in FEATURE_NAMES}
    bundle, full, masks["full_train"] = fit_models(pairs)
    historical_check = verify_historical_a8(bundle, pairs, reference, historical)
    full_scores = predict(bundle, pairs)
    out_dir.mkdir(parents=True)
    artifact = out_dir / "adaptive_lr.joblib"
    joblib.dump(bundle, artifact, compress=3)
    bundle_sha = sha256(artifact)
    reloaded = predict(load_bundle(artifact, bundle_sha), pairs)
    for name in FEATURE_NAMES:
        np.testing.assert_array_equal(full_scores[name], reloaded[name])
    write_json(out_dir / "splits.json", splits)
    write_json(out_dir / "masks.json", masks)
    write_json(out_dir / "predictions.json", {
        "oof_by_input_index": oof, "full_train_in_input_order": {k: v.tolist() for k, v in full_scores.items()},
    })
    packages = {name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn", "joblib")}
    result = {
        "implementation_git_sha": revision, "train_sha256": train_sha, "python": platform.python_version(),
        "packages": packages, "schema_version": SCHEMA_VERSION, "feature_names": FEATURE_NAMES,
        "estimator_params": bundle["models"]["A8"].get_params(), "effective_penalty": "l2",
        "partition_seed": PARTITION_SEED, "split_sha256": json_digest(splits),
        "mask_seed": MASK_SEED, "mask_fields": sorted(MASK_FIELDS), "mask_sha256": json_digest(masks),
        "audit": audit, "folds": folds, "pooled_oof": pooled_report, "fold_macro_metrics": macro,
        "full_train": full, "historical_a8": historical_check, "reload_predictions_exact": True,
        "artifacts": {path.name: sha256(path) for path in sorted(out_dir.iterdir())},
    }
    write_json(out_dir / "summary.json", result)
    print(f"Verified {len(pooled)} held-out pairs, full-TRAIN A8 parity and saved estimator predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args().out_dir)
