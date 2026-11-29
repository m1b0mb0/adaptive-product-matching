"""Train and evaluate the predeclared WDC medium Catalog-Adaptive LR study."""
import argparse
import json
import platform
import subprocess
from collections import defaultdict
from fractions import Fraction
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from statistics import mean

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from adaptive_lr import FEATURE_NAMES, MODEL_PARAMS, design_matrix
from adaptive_lr_runtime import BUNDLE_SHA256, AdaptiveLRPairScorer, load_adaptive_scorers
from catalog_adaptive_lr_data import REFERENCE, catalog_and_qrels, digest, encoded, load_verified_inputs
from catalog_missingness import mask_catalog
from final_evaluation import no_fit
from frozen_method_artifact import _load_verified_bundle
from matching import FeatureExtractor, norm
from product_catalog import offer_to_pair
from run_adaptive_lr import MASK_FIELDS, MASK_SEED, augment, describe, support
from run_known_methods import _representation_metadata
from search_evaluation import evaluate_search
from search_system import SearchEngine


PROTOCOL = Path("docs/search_system/catalog_adaptive_lr_protocol.md")
CANDIDATE_K, TOP_K = 20, 5
SEEDS = (11, 22, 33)
CA_SCHEMA = {f"CA-{m}": m for m in ("A4", "A8", "A10", "B10")}
METHODS = ("tfidf", "fixed", "renorm", "Historical-A8", "Historical-B10", "Medium-B10", *CA_SCHEMA)
DIAGNOSTIC = "CA-A10/fixed-medium-extractor"
CONTRASTS = (("Medium-B10", "Historical-B10"), ("CA-B10", "Medium-B10"), ("CA-B10", "Historical-B10"),
             ("CA-A8", "CA-A4"), ("CA-A10", "CA-A8"), ("CA-B10", "CA-A10"), ("CA-B10", "renorm"))
METRICS = ("candidate_recall_at_20", "candidate_hit_at_20", "hit_at_1", "hit_at_5", "mrr_at_5", "conditional_mrr_at_5")


def catalog_extractor(catalog):
    return FeatureExtractor().fit([offer_to_pair(o, o) for _, o in sorted(catalog.items())])


def fit(medium):
    """Fit only on explicit TRAIN annotations with one clean view per offer."""
    catalog, _ = catalog_and_qrels(medium)
    masked = mask_catalog(catalog, MASK_FIELDS, MASK_SEED)
    clean_extractor, masked_extractor = catalog_extractor(catalog), catalog_extractor(masked)
    copies, _, augmentation = augment(medium)
    clean = clean_extractor.transform(medium).matrix
    frozen_copy = clean_extractor.transform(copies).matrix
    local_copy = masked_extractor.transform(copies).matrix
    y = np.array([int(row["label"]) for row in medium])
    np.testing.assert_array_equal(y, [int(row["label"]) for row in copies])
    if len(copies) != len(medium):
        raise ValueError("Augmentation must preserve one copy per medium TRAIN pair")
    weights = np.full(2 * len(y), .5)
    models = {}
    for name, schema in {"Medium-B10": "B10", **CA_SCHEMA}.items():
        model = LogisticRegression(**MODEL_PARAMS)
        if schema == "B10":
            copy = frozen_copy if name == "Medium-B10" else local_copy
            model.fit(design_matrix(np.concatenate((clean, copy)), schema), np.tile(y, 2), sample_weight=weights)
        else:
            model.fit(design_matrix(clean, schema), y)
        if not np.array_equal(model.classes_, [0, 1]) or np.any(model.n_iter_ >= model.max_iter):
            raise ValueError(f"{name} failed convergence or class validation")
        models[name] = model
    medium_bundle = {"schema_version": 1, "features": FEATURE_NAMES["B10"],
                     "model": models["Medium-B10"], "extractor": clean_extractor}
    ca_bundle = {"schema_version": 1, "features": {k: FEATURE_NAMES[v] for k, v in CA_SCHEMA.items()},
                 "models": {k: models[k] for k in CA_SCHEMA}}
    metadata = {
        "models": {n: describe(m, CA_SCHEMA.get(n, "B10")) for n, m in models.items()},
        "estimator_params": models["Medium-B10"].get_params(),
        "fit_support": {name: support(array, y) for name, array in (
            ("clean", clean), ("fixed_masked", frozen_copy), ("catalog_masked", local_copy))},
        "augmentation": augmentation | {
            "weight_per_clean_view": .5, "weight_per_masked_view": .5,
            "total_weight_by_class": {str(label): float(weights[np.tile(y, 2) == label].sum()) for label in (0, 1)},
            "unchanged_feature_pairs": {
                name: int(np.all((array == clean) | (np.isnan(array) & np.isnan(clean)), axis=1).sum())
                for name, array in (("fixed_masked", frozen_copy), ("catalog_masked", local_copy))
            },
        },
        "training_vectorizers": {name: _representation_metadata(extractor, [])["vectorizers"]
                                 for name, extractor in (("clean_shared", clean_extractor), ("catalog_masked", masked_extractor))},
    }
    return medium_bundle, ca_bundle, metadata


def bundle_bytes(bundle):
    buffer = BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    return buffer.getvalue()


def load_study_bundles(out, hashes):
    medium, ca = (_load_verified_bundle(out / name, hashes[name]) for name in ("medium_b10.joblib", "catalog_lr.joblib"))
    if (medium["schema_version"], ca["schema_version"], medium["features"], ca["features"]) != (
        1, 1, FEATURE_NAMES["B10"], {k: FEATURE_NAMES[v] for k, v in CA_SCHEMA.items()}
    ) or set(ca["models"]) != set(CA_SCHEMA) or "extractor" in ca:
        raise ValueError("Unexpected study bundle schema")
    medium["extractor"].transform([])
    for name, model in {"Medium-B10": medium["model"], **ca["models"]}.items():
        if (not isinstance(model, LogisticRegression) or not np.array_equal(model.classes_, [0, 1])
                or model.n_features_in_ != len(FEATURE_NAMES[CA_SCHEMA.get(name, "B10")])):
            raise ValueError(f"Invalid fitted model: {name}")
    return medium, ca


class SharedPairFeatures:
    """Reuse one extractor transform across rankers on the same query/pool."""
    def __init__(self, extractor):
        self.extractor = extractor
        self.pairs = None
        self.features = None

    def transform(self, pairs):
        if pairs != self.pairs:
            self.features = self.extractor.transform(pairs)
            self.pairs = pairs
        return self.features


def evaluate(catalog, qrels, medium, ca, historical, *, queries=None, diagnostic=False, other_sources_only=False,
             prepare_extractor=None):
    engines = {name: SearchEngine(catalog, name) for name in ("fixed", "renorm")}

    def features(extractor):
        return SharedPairFeatures(prepare_extractor(extractor) if prepare_extractor else extractor)

    cat = features(engines["renorm"].extractor)
    medium_features = features(medium["extractor"])
    historical_features = features(historical["A8"].extractor)
    for engine in engines.values():
        engine.extractor = cat
    scorers = {
        "Historical-A8": AdaptiveLRPairScorer(historical_features, historical["A8"].model, "A8"),
        "Historical-B10": AdaptiveLRPairScorer(historical_features, historical["B10"].model, "B10"),
        "Medium-B10": AdaptiveLRPairScorer(medium_features, medium["model"], "B10"),
        **{n: AdaptiveLRPairScorer(cat, ca["models"][n], schema) for n, schema in CA_SCHEMA.items()},
    }
    if diagnostic:
        scorers[DIAGNOSTIC] = AdaptiveLRPairScorer(medium_features, ca["models"]["CA-A10"], "A10")
    engines.update({name: SearchEngine(catalog, "logistic", pair_scorer=scorer) for name, scorer in scorers.items()})
    with no_fit():
        result = evaluate_search(catalog, sorted(catalog) if queries is None else queries, qrels, engines["fixed"].retriever,
                                 engines, candidate_k=CANDIDATE_K, hit_ks=(1, TOP_K), mrr_k=TOP_K,
                                 other_sources_only=other_sources_only, include_retrieval_scores=True)
    return result


def trace_rows(result, qrels, clusters):
    return [{"query": q, "cluster": clusters[q], "qrels": sorted(qrels[q]), **row}
            for q, row in result["per_query"].items()]


def aggregate(result, rows):
    eligible = [row for row in rows if row["eligible"]]
    covered = [row for row in eligible if set(row["qrels"]) & set(row["candidate_ids"])]
    retrieved = sum(len(set(row["qrels"]) & set(row["candidate_ids"])) for row in eligible)
    recall = result["retrieval"]["candidate_recall_at_k"]
    hit = len(covered) / len(eligible)
    methods = {}
    for name, values in result["ranking"].items():
        cluster_values = defaultdict(list)
        for row in eligible:
            cluster_values[row["cluster"]].append(row["ranking"][name]["mrr_at_k"])
        methods[name] = {
            "candidate_recall_at_20": recall, "candidate_hit_at_20": hit,
            "hit_at_1": values["hit_at_k"][1], "hit_at_5": values["hit_at_k"][5], "mrr_at_5": values["mrr_at_k"],
            "conditional_mrr_at_5": mean(row["ranking"][name]["mrr_at_k"] for row in covered) if covered else None,
            "cluster_macro_mrr_at_5": mean(mean(v) for v in cluster_values.values()),
        }
    return {"methods": methods, "queries": len(eligible), "queries_with_partner_in_pool": len(covered),
            "empty_pools": result["retrieval"]["empty_pool_count"], "retrieved_directed_qrels": retrieved}


def paired(left, right, target, reference):
    pairs = [(a["ranking"][target], b["ranking"][reference]) for a, b in zip(left, right, strict=True)]
    ranks = [(a["first_relevant_rank"], b["first_relevant_rank"]) for a, b in pairs
             if a["first_relevant_rank"] is not None and b["first_relevant_rank"] is not None]
    cluster_delta = defaultdict(list)
    for row, (a, b) in zip(left, pairs, strict=True):
        cluster_delta[row["cluster"]].append(a["mrr_at_k"] - b["mrr_at_k"])
    return {
        "delta_hit_at_1": mean(a["hit_at_k"][1] - b["hit_at_k"][1] for a, b in pairs),
        "delta_hit_at_5": mean(a["hit_at_k"][5] - b["hit_at_k"][5] for a, b in pairs),
        "delta_mrr_at_5": mean(a["mrr_at_k"] - b["mrr_at_k"] for a, b in pairs),
        "cluster_macro_delta_mrr_at_5": mean(mean(v) for v in cluster_delta.values()),
        "within_pool_queries": len(ranks), "rank_improved": sum(a < b for a, b in ranks),
        "rank_unchanged": sum(a == b for a, b in ranks), "rank_worsened": sum(a > b for a, b in ranks),
        **{f"top_{k}_{label}": sum(a["hit_at_k"][k] == hit and b["hit_at_k"][k] != hit for a, b in pairs)
           for k in (1, TOP_K) for label, hit in (("entered", 1), ("exited", 0))},
    }


def verify_trace(raw, stored, qrels):
    """Recalculate metrics independently using saved IDs, qrels and fractions."""
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != len(qrels) or {row["query"] for row in rows} != qrels.keys():
        raise ValueError("Saved queries do not match the frozen cohort")
    eligible = [row for row in rows if qrels[row["query"]]]
    counts = []
    for row in eligible:
        gold = qrels[row["query"]]
        if set(row["qrels"]) != gold:
            raise ValueError("Saved qrels differ from the frozen cohort")
        counts.append(len(gold & set(row["candidate_ids"])))
    n, covered = len(eligible), sum(c > 0 for c in counts)
    recall = sum(Fraction(c, len(r["qrels"])) for c, r in zip(counts, eligible, strict=True)) / n
    if (n, covered, sum(counts)) != (stored["queries"], stored["queries_with_partner_in_pool"], stored["retrieved_directed_qrels"]):
        raise ValueError("Incorrect saved query or qrel denominators")
    for name, numbers in stored["methods"].items():
        ranks = []
        for row in eligible:
            order = row["ranking"][name]["offer_ids"]
            if len(order) != len(row["candidate_ids"]) or set(order) != set(row["candidate_ids"]):
                raise ValueError(f"{name} ranking changed the candidate pool")
            ranks.append(next((i for i, pid in enumerate(order[:TOP_K], 1) if pid in row["qrels"]), None))
        rr = [Fraction(1, rank) if rank else Fraction() for rank in ranks]
        values = (float(recall), covered / n, ranks.count(1) / n, sum(rank is not None for rank in ranks) / n,
                  float(sum(rr) / n), float(sum(rr) / covered) if covered else None)
        for metric, value in zip(METRICS, values, strict=True):
            actual = numbers[metric]
            if actual != value and (actual is None or value is None or abs(actual - value) > 1e-15):
                raise ValueError(f"Independent recap differs for {name} {metric}")
    return n


def gates(clean, masked, queries):
    decisions = {}
    for view, methods, scenarios in (("clean", clean, 1), ("masked", masked, len(SEEDS))):
        # 60 is the common denominator of rank reciprocals 1 through 5.
        # Reconstruct exact rationals so equality at a gate is inclusive.
        scores = {name: Fraction(methods[name]["mrr_at_5"] if view == "clean"
                                 else methods[name]["mrr_at_5"]["mean"]).limit_denominator(60 * queries * scenarios)
                  for name in ("CA-B10", "Medium-B10", "Historical-B10")}
        for reference, name, threshold in (("Medium-B10", "medium", Fraction(1, 200)),
                                           ("Historical-B10", "historical", Fraction())):
            minimum = threshold if view == "clean" else Fraction(-1, 200)
            delta = scores["CA-B10"] - scores[reference]
            decisions[f"{view}_vs_{name}"] = {"delta": float(delta), "minimum": float(minimum), "passed": delta >= minimum}
    return decisions


def snapshot(models):
    return {name: (scorer.coef_.tobytes(), scorer.intercept_.tobytes(), scorer.n_iter_.tobytes())
            for name, scorer in models.items()}


def run(out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Commit the protocol and runner in the research branch before execution")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    protocol_sha = digest(PROTOCOL.read_bytes())
    medium, catalog, qrels, clusters, inputs = load_verified_inputs()
    with no_fit():
        historical = load_adaptive_scorers()
    print(f"Verified precommitted inputs. {len(medium)} TRAIN pairs, {len(catalog)} development offers.", flush=True)
    left = fit(medium)
    right = fit(medium)
    blobs = {n: bundle_bytes(b) for n, b in zip(("medium_b10.joblib", "catalog_lr.joblib"), left[:2], strict=True)}
    if left[2] != right[2] or tuple(blobs.values()) != tuple(bundle_bytes(b) for b in right[:2]):
        raise ValueError("Deterministic training replay differed")
    del medium, right
    out.mkdir(parents=True)
    for name, data in blobs.items():
        (out / name).write_bytes(data)
    hashes = {name: digest(data) for name, data in blobs.items()}
    with no_fit():
        mb, ca = load_study_bundles(out, hashes)
    classifiers = {"Medium-B10": mb["model"], **ca["models"], "Historical-A8": historical["A8"].model,
                   "Historical-B10": historical["B10"].model}
    before = snapshot(classifiers)
    eval_rows, runs = {}, {}
    clean_pool_hash = None
    for seed in (None, *SEEDS):
        name = "clean" if seed is None else f"masked_{seed}"
        view = catalog if seed is None else mask_catalog(catalog, MASK_FIELDS, seed)
        result = evaluate(view, qrels, mb, ca, historical, diagnostic=seed is None)
        rows = trace_rows(result, qrels, clusters)
        pool_hash = digest(encoded([(r["query"], r["candidate_ids"], r["retrieval_scores"]) for r in rows]))
        if clean_pool_hash is None:
            clean_pool_hash = pool_hash
        if pool_hash != clean_pool_hash:
            raise ValueError("Brand/description masks changed the candidate pools")
        stats = aggregate(result, rows)
        trace = b"".join(encoded(row) + b"\n" for row in rows)
        path = out / f"per_query_{name}.jsonl"
        path.write_bytes(trace)
        stats["independently_verified_queries"] = verify_trace(path.read_bytes(), stats, qrels)
        replay_queries = sorted(view) if seed is None else sorted(view)[:32]
        repeat = evaluate(view, qrels, mb, ca, historical, queries=replay_queries, diagnostic=seed is None)
        if trace_rows(repeat, qrels, clusters) != rows[:len(replay_queries)]:
            raise ValueError(f"{name} deterministic evaluation replay differed")
        stats["replayed_queries"] = len(replay_queries)
        stats["trace_sha256"] = digest(trace)
        stats["pool_sha256"] = pool_hash
        stats["removed"] = {field: sum(bool(norm(getattr(o, field))) and not norm(getattr(view[q], field))
                                      for q, o in catalog.items()) for field in sorted(MASK_FIELDS)}
        stats["contrasts"] = {f"{a} vs {b}": paired(rows, rows, a, b) for a, b in CONTRASTS}
        if seed is None:
            stats["contrasts"][f"CA-A10 vs {DIAGNOSTIC}"] = paired(rows, rows, "CA-A10", DIAGNOSTIC)
        else:
            stats["versus_clean"] = {method: paired(rows, eval_rows["clean"], method, method) for method in METHODS}
        eval_rows[name], runs[name] = rows, stats
        print(f"{name}: {stats['queries']} queries; independent metric check and exact replay passed.", flush=True)
    if snapshot(classifiers) != before or _representation_metadata(mb["extractor"], [])["vectorizers"] != left[2]["training_vectorizers"]["clean_shared"]:
        raise ValueError("Evaluation modified fitted model parameters or the medium extractor")

    masked = {}
    for method in METHODS:
        masked[method] = {}
        for metric in METRICS:
            v = [runs[f"masked_{seed}"]["methods"][method][metric] for seed in SEEDS]
            masked[method][metric] = {"mean": mean(v), "min": min(v), "max": max(v), "range": max(v) - min(v),
                                      "delta_from_clean": mean(v) - runs["clean"]["methods"][method][metric]}
    decision = gates(runs["clean"]["methods"], masked, runs["clean"]["queries"])
    summary = {
        "revision": revision, "protocol_sha256": protocol_sha, "inputs_sha256": digest(REFERENCE.read_bytes()),
        "inputs": inputs["source"], "dev_qrels_sha256": inputs["qrels_sha256"], "dev_rows_sha256": inputs["dev_rows_sha256"],
        "historic_bundle_sha256": BUNDLE_SHA256, "bundles": hashes, "deterministic_training_replay": True,
        "reproduction_command": f"python -B -X utf8 run_catalog_adaptive_lr.py --out {out.as_posix()}",
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "blas_threads": 1,
                        "packages": {p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl")}},
        "config": {"methods": METHODS, "diagnostic_clean_only": DIAGNOSTIC, "candidate_k": CANDIDATE_K, "top_k": TOP_K,
                   "train_mask_seed": MASK_SEED, "mask_fields": sorted(MASK_FIELDS), "eval_mask_seeds": SEEDS,
                   "other_sources_only": False, "features": {"Medium-B10": FEATURE_NAMES["B10"],
                                                           **{n: FEATURE_NAMES[v] for n, v in CA_SCHEMA.items()}}},
        "training": left[2], "runs": runs, "masked_seed_summary": masked, "criteria": decision,
        "eligible_for_external": all(c["passed"] for c in decision.values()),
    }
    (out / "summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
