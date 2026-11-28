"""Compare the pinned LR variants on the seven predeclared WDC catalogs."""
import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np

from adaptive_lr_runtime import BUNDLE_SHA256, ENCODER_SHA256, SUMMARY_SHA256, load_adaptive_scorers
from catalog_missingness import TEXT_FIELDS, mask_catalog, summarize_masked_validation
from final_evaluation import no_fit
from frozen_v1_runtime import load_corrected_scorer, load_logistic_scorer
from matching import norm
from run_adaptive_lr import write_json
from run_search_logistic import DOCS, compare, verify_reference
from run_search_missingness import SCENARIOS, SEEDS, aggregate, digest
from run_search_validation import CANDIDATE_K, CONFIG, TOP_K, canonical_json, load_inputs, summarize
from search_evaluation import evaluate_search
from search_system import SearchEngine


SCENARIO_NAMES = ("clean", "brand_description", "all_fields")
BASELINE = "logistic"
PAIRINGS = (("logistic", "A4"), ("A10", "logistic"), ("B10", "A10"),
            ("B10", "logistic"), ("A10", "renorm"), ("B10", "renorm"))


class A8ParityScorer:
    def __init__(self, scorer, historical):
        self.scorer = scorer
        self.historical = historical
        self.pairs_checked = 0

    def score_pairs(self, pairs):
        scores = self.scorer.score_pairs(pairs)
        original = self.historical.score_pairs(pairs)
        if not np.array_equal(scores, original):
            raise ValueError("A8 scores differ from the historical LR")
        self.pairs_checked += len(pairs)
        return scores


def evaluate(catalog, qrels, adaptive, historical, corrected):
    parity = A8ParityScorer(adaptive["A8"], historical)
    scorers = {"adaptive-corrected": corrected, BASELINE: historical, "A8_check": parity,
               **{name: adaptive[name] for name in ("A4", "A10", "B10")}}
    engines = {name: SearchEngine(catalog, name) for name in ("fixed", "renorm")}
    engines.update({name: SearchEngine(catalog, "adaptive-corrected" if name == "adaptive-corrected" else "logistic",
                                       pair_scorer=scorer) for name, scorer in scorers.items()})
    with no_fit():
        result = evaluate_search(
            catalog, sorted(catalog), qrels, engines["fixed"].retriever, engines,
            candidate_k=CANDIDATE_K, hit_ks=(1, TOP_K), mrr_k=TOP_K,
            other_sources_only=False, include_retrieval_scores=True,
        )
    for row in result["per_query"].values():
        if row["ranking"].pop("A8_check") != row["ranking"][BASELINE]:
            raise ValueError("A8 ranking differs from historical LR")
    result["ranking"].pop("A8_check")
    if parity.pairs_checked != sum(len(row["candidate_ids"]) for row in result["per_query"].values()):
        raise ValueError("A8 score parity did not cover every candidate pair")
    return result, parity.pairs_checked


def project(record: dict, methods) -> dict:
    return record | {"ranking": {name: record["ranking"][name] for name in methods}}


def summarize_run(clean, catalog, qrels, result, reference, lr_reference):
    summary = summarize(result, qrels)
    diagnostic = summarize_masked_validation(clean, catalog, qrels, result)
    metrics = {
        name: {"recall20": summary["candidate_recall_at_k"], "hit1": values["hit_at_k"][1],
               "hit5": values["hit_at_k"][5], "mrr5": values["mrr_at_k"],
               "conditional_mrr5": diagnostic["conditional_mrr_at_5"][name]}
        for name, values in summary["methods"].items()
    }
    mask = {field: sorted(q for q in clean if getattr(clean[q], field) != getattr(catalog[q], field))
            for field in TEXT_FIELDS}
    mask_bytes = canonical_json(mask)
    groups = dict.fromkeys(("missing_title", "both_titles_missed", "retrieved"), 0)
    details, legacy, lr_legacy, pools = [], [], [], []
    for q, row in result["per_query"].items():
        partner, = qrels[q]
        both_titles = bool(norm(catalog[q].title) and norm(catalog[partner].title))
        found = bool(row["candidate_recall_at_k"])
        if found and not both_titles:
            raise ValueError("Known partner with a missing title entered the retrieval pool")
        group = "retrieved" if found else ("both_titles_missed" if both_titles else "missing_title")
        groups[group] += 1
        record = {"query_id": q, "relevant_ids": [partner], **row}
        pools.append(canonical_json([q, row["candidate_ids"], row["retrieval_scores"]]) + b"\n")
        details.append(canonical_json(record | {"group": group}) + b"\n")
        legacy.append(canonical_json(project(record, reference["metrics"]) | {"group": group}) + b"\n")
        if lr_reference is not None:
            lr_legacy.append(canonical_json(project(record, lr_reference["methods"])) + b"\n")
    historical = {
        "mask_sha256": digest(mask_bytes), "pools_sha256": digest(b"".join(pools)),
        "per_query_sha256": digest(b"".join(legacy)),
        "metrics": {name: metrics[name] for name in reference["metrics"]},
    }
    verify_reference(historical, reference)
    if lr_reference is not None:
        historical_lr = summary["methods"][BASELINE] | {"conditional_mrr5": metrics[BASELINE]["conditional_mrr5"]}
        verify_reference(historical_lr, lr_reference["methods"][BASELINE])
        verify_reference({"per_query_sha256": digest(b"".join(lr_legacy))}, lr_reference)
    diagnostic.update(
        groups=groups, recall_ceiling=2 * diagnostic["clusters_with_both_titles"] / len(clean),
        outside_top20=summary["missed_at_20"],
        retrieved_outside_top5={name: v["retrieved_outside_top5"] for name, v in summary["methods"].items()},
    )
    verify_reference({k: diagnostic[k] for k in ("groups", "outside_top20", "empty_pool_count", "recall_ceiling")},
                     reference["diagnostics"])
    detail_bytes = b"".join(details)
    return {
        "metrics": metrics, "diagnostics": diagnostic,
        "mask_sha256": historical["mask_sha256"], "pools_sha256": historical["pools_sha256"],
        "task82_projection_sha256": historical["per_query_sha256"],
        "task91_projection_sha256": digest(b"".join(lr_legacy)) if lr_reference is not None else None,
        "per_query_sha256": digest(detail_bytes),
    }, mask_bytes, detail_bytes


def common_queries(clean, masked, clusters):
    common = {q for q in clean if clean[q]["candidate_recall_at_k"] and masked[q]["candidate_recall_at_k"]}
    groups = [tuple(q for q in pair if q in common) for pair in clusters]
    groups = [group for group in groups if group]
    scores = {}
    for method in next(iter(clean.values()))["ranking"]:
        conditions = {}
        for label, rows in (("clean", clean), ("masked", masked)):
            conditions[label] = {
                "mrr5": mean(mean(rows[q]["ranking"][method]["mrr_at_k"] for q in group) for group in groups)
                if groups else None
            }
        scores[method] = conditions
    return {"queries": len(common), "clusters": len(groups), "metrics": scores}


def run(out_dir: Path):
    if out_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {out_dir}")
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Record the implementation in a clean checkout before running")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    missingness = json.loads((DOCS / "wdc_missingness_summary.json").read_bytes())
    lr_reference = json.loads((DOCS / "wdc_frozen_logistic_summary.json").read_bytes())
    task82 = {r["directory"]: r for r in missingness["runs"]}
    clean, qrels, inputs = load_inputs()
    config = CONFIG.read_bytes()
    provenance = {
        **inputs, "candidate_k": CANDIDATE_K, "top_k": TOP_K, "other_sources_only": False,
        "frozen_config_sha256": digest(config),
        "verified_bundle_sha256": json.loads(config)["artifacts"]["model_bundle"]["sha256"],
    }
    for reference in (missingness, lr_reference):
        verify_reference(provenance, reference)
    clusters = [(q, p) for q, matches in qrels.items() for p in matches if q < p]
    if len(clusters) != 500 or {q for pair in clusters for q in pair} != clean.keys():
        raise ValueError("Expected 500 disjoint clusters of two queries each")
    with no_fit():
        adaptive = load_adaptive_scorers()
        historical, corrected = load_logistic_scorer(), load_corrected_scorer()

    runs, clean_rows = [], None
    for scenario in SCENARIO_NAMES:
        fields = SCENARIOS[scenario]
        for seed in SEEDS if fields else (None,):
            label = scenario if seed is None else f"{scenario}_{seed}"
            catalog = mask_catalog(clean, fields, seed) if fields else clean
            result, checked = evaluate(catalog, qrels, adaptive, historical, corrected)
            record, mask, details = summarize_run(clean, catalog, qrels, result, task82[label],
                                                   lr_reference if seed is None else None)
            rows = result["per_query"]
            pair_stats = {f"{m}-{b}": compare(rows, clusters, b, method=m) for m, b in PAIRINGS}
            clean_metrics = runs[0]["metrics"] if runs else record["metrics"]
            delta_clean = {m: {k: v - clean_metrics[m][k] if v is not None else None for k, v in values.items()}
                           for m, values in record["metrics"].items()}
            directory = out_dir / label
            directory.mkdir(parents=True)
            (directory / "mask.json").write_bytes(mask)
            (directory / "per_query.jsonl").write_bytes(details)
            runs.append({
                "scenario": scenario, "seed": seed, "directory": label, **record,
                "a8_parity_candidate_pairs": checked, "paired": pair_stats, "delta_clean": delta_clean,
                "common_with_clean": common_queries(clean_rows, rows, clusters) if seed is not None else None,
            })
            if seed is None:
                clean_rows = rows
            print(f"Verified {label}: {checked} exact A8 score matches and historical projections", flush=True)
    write_json(out_dir / "summary.json", {
        "experiment": "Frozen adaptive LR comparison on WDC seen-validation small",
        "implementation_git_sha": revision, **provenance,
        "adaptive_bundle_sha256": BUNDLE_SHA256, "training_summary_sha256": SUMMARY_SHA256,
        "encoder_sha256_lf": ENCODER_SHA256, "python": lr_reference["python"],
        "packages": lr_reference["packages"], "clusters": len(clusters), "seeds": SEEDS,
        "fields": {s: sorted(SCENARIOS[s]) for s in SCENARIO_NAMES}, "runs": runs,
        "aggregate": aggregate(runs, SCENARIO_NAMES),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args().out_dir)
