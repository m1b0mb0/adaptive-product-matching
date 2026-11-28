"""Evaluate the official frozen LR on the unchanged Task 6.3 search protocol."""
import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from final_evaluation import no_fit
from frozen_v1_runtime import load_corrected_scorer, load_logistic_scorer
from run_search_validation import CANDIDATE_K, CONFIG, TOP_K, canonical_json, load_inputs, summarize
from search_evaluation import TFIDF_BASELINE, evaluate_search
from search_system import SearchEngine


DOCS = Path("docs/search_system")
METHOD = "logistic"


def evaluate(catalog, qrels):
    with no_fit():
        corrected, logistic = load_corrected_scorer(), load_logistic_scorer()
    engines = {
        "fixed": SearchEngine(catalog, "fixed"),
        "renorm": SearchEngine(catalog, "renorm"),
        "adaptive-corrected": SearchEngine(catalog, "adaptive-corrected", pair_scorer=corrected),
        METHOD: SearchEngine(catalog, METHOD, pair_scorer=logistic),
    }
    with no_fit():
        return evaluate_search(
            catalog, sorted(catalog), qrels, engines["fixed"].retriever, engines,
            candidate_k=CANDIDATE_K, hit_ks=(1, TOP_K), mrr_k=TOP_K,
            other_sources_only=False, include_retrieval_scores=True,
        )


def verify_reference(values, reference):
    for key, value in values.items():
        if canonical_json(value) != canonical_json(reference[key]):
            raise ValueError(f"Historical reference mismatch: {key}")


def canonical_results(rows, qrels):
    details, legacy, pools = [], [], []
    for query, row in rows.items():
        ids = {"query_id": query, "relevant_ids": sorted(qrels[query])}
        details.append(canonical_json(ids | row) + b"\n")
        pool = [query, row["candidate_ids"], row["retrieval_scores"]]
        pools.append(canonical_json(pool) + b"\n")
        historical = {key: value for key, value in row.items() if key != "retrieval_scores"}
        historical["ranking"] = {key: value for key, value in row["ranking"].items() if key != METHOD}
        legacy.append(canonical_json(ids | historical) + b"\n")
    return b"".join(details), {
        "per_query_sha256": hashlib.sha256(b"".join(legacy)).hexdigest(),
        "pools_sha256": hashlib.sha256(b"".join(pools)).hexdigest(),
    }


def compare(rows, clusters, baseline, *, method=METHOD):
    ranks = [(row["ranking"][baseline]["first_relevant_rank"],
              row["ranking"][method]["first_relevant_rank"]) for row in rows.values()
             if row["candidate_recall_at_k"]]
    movements = {
        "improved": sum(new < old for old, new in ranks),
        "unchanged": sum(new == old for old, new in ranks),
        "worsened": sum(new > old for old, new in ranks),
    }
    changes = {k: {"entered": sum(new <= k < old for old, new in ranks),
                   "left": sum(old <= k < new for old, new in ranks)} for k in (1, TOP_K)}
    paired = {}
    for name, key, cutoff in (("hit1", "hit_at_k", 1), ("hit5", "hit_at_k", TOP_K),
                              ("mrr5", "mrr_at_k", None)):
        deltas = {}
        for query, row in rows.items():
            old, new = (row["ranking"][name][key] for name in (baseline, method))
            deltas[query] = new - old if cutoff is None else new[cutoff] - old[cutoff]
        paired[name] = mean(mean(deltas[q] for q in cluster) for cluster in clusters)
    found = len(ranks)
    return {"rank_changes": movements, "top_k_transitions": changes,
            "delta": {"candidate_recall_at_k": 0.0, **paired,
                      "conditional_mrr5": paired["mrr5"] * len(rows) / found if found else None}}


def run(out_dir: Path):
    if out_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {out_dir}")
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Record the implementation in a clean checkout before running")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    reference = json.loads((DOCS / "wdc_validation_search_summary.json").read_bytes())
    pool_reference = json.loads((DOCS / "wdc_missingness_summary.json").read_bytes())["runs"][0]
    catalog, qrels, inputs = load_inputs()
    config = CONFIG.read_bytes()
    provenance = {
        **inputs, "candidate_k": CANDIDATE_K, "top_k": TOP_K, "other_sources_only": False,
        "frozen_config_sha256": hashlib.sha256(config).hexdigest(),
        "verified_bundle_sha256": json.loads(config)["artifacts"]["model_bundle"]["sha256"],
        "python": platform.python_version(),
        "packages": {p: version(p) for p in reference["packages"]},
    }
    verify_reference(provenance, reference)
    clusters = [(q, partner) for q, matches in qrels.items() for partner in matches if q < partner]
    if len(clusters) != 500 or {q for pair in clusters for q in pair} != catalog.keys():
        raise ValueError("Expected 500 disjoint clusters of two queries each")
    evaluation = evaluate(catalog, qrels)
    rows = evaluation["per_query"]
    results = summarize(evaluation, qrels)
    historical = results | {"methods": {k: v for k, v in results["methods"].items() if k != METHOD}}
    details, hashes = canonical_results(rows, qrels)
    verify_reference(historical | {"per_query_sha256": hashes["per_query_sha256"]}, reference)
    verify_reference({"pools_sha256": hashes["pools_sha256"]}, pool_reference)
    found = [row for row in rows.values() if row["candidate_recall_at_k"]]
    for method, metrics in results["methods"].items():
        metrics["conditional_mrr5"] = mean(row["ranking"][method]["mrr_at_k"] for row in found)
    summary = {
        "experiment": "Historical frozen LR ranking on WDC seen-validation small",
        "implementation_git_sha": revision, **provenance, "clusters": len(clusters),
        "reference_task63_per_query_sha256": hashes["per_query_sha256"],
        "pools_sha256": hashes["pools_sha256"], "per_query_file": "per_query.jsonl",
        "per_query_sha256": hashlib.sha256(details).hexdigest(),
        **results, "logistic_vs": {m: compare(rows, clusters, m) for m in (TFIDF_BASELINE, "renorm")},
    }
    out_dir.mkdir(parents=True)
    (out_dir / "per_query.jsonl").write_bytes(details)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"Verified historical projection and retrieval pools for {len(rows)} queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args().out_dir)
