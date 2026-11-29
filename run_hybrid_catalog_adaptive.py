"""Evaluate the four preregistered fusions from saved WDC development rankings."""

import argparse
import json
import platform
import subprocess
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from adaptive_lr_runtime import BUNDLE, BUNDLE_SHA256
from catalog_adaptive_lr_data import REFERENCE, digest, encoded, load_verified_inputs, verified_bytes
from hybrid_catalog_adaptive import weighted_rrf, weighted_score_fusion
from matching import FIELDS
from run_catalog_adaptive_lr import CANDIDATE_K, TOP_K, paired, verify_trace
from run_catalog_adaptive_lr_external import BUNDLES, DEVELOPMENT, DOCS, STUDY_MODELS
from search_evaluation import _ranking_metrics


PROTOCOL = DOCS / "hybrid_catalog_adaptive_protocol.md"
PROTOCOL_REVISION = "dbfcff9eb9b754180273c03a263b8bd5c478a290"
PROTOCOL_SHA = "ca8c3debe0a1b0b9bafcd93c58f5c71dbe1a34c44168bce2593e58c5688610d4"
MAIN_REVISION = "863c397c6191b9ce697f9b113cdce83fb677d838"
REFERENCE_SHA = "03718edac64e14ef73442a49084a5cf92df3b55e4e10d621813c23b5404e1d34"
DEVELOPMENT_SHA = "c8cb0db38118c8e35c13da0c4c447aada9cb4b1b1fed75333153d001db9ebc18"
SCORES_SHA = "f40c6514090ee6384e2b2a7a08f0028c29362d1830d327a64bab87761761c210"
POOL_SHA = "dd515aeeb41317650e0158be14c2a9895ddff6349bad936bb6017764d3141a42"
FOLDS_SHA = "b42cf9db62367403fd4a56555c674d39e32efbae98bf5d481ecbfd002fd86206"
SCENARIOS = ("clean", "masked_11", "masked_22", "masked_33")
RENORM, CA, OOF = "renorm", "CA-B10", "out_of_fold"
BASELINES = ("tfidf", "fixed", RENORM, "Historical-B10", CA)
# k=None denotes the only score-fusion control.
CONFIGURATIONS = {
    "H-RRF20": (Fraction(1, 5), 10),
    "H-RRF35": (Fraction(7, 20), 10),
    "H-RRF50": (Fraction(1, 2), 10),
    "H-Score35": (Fraction(7, 20), None),
}
METHODS = (*BASELINES, *CONFIGURATIONS)
MINIMUM = {"clean": Fraction(1, 200), "masked_mean": Fraction(-1, 200)}


def assign_folds(clusters: Iterable[str], count: int = 5) -> dict[str, int]:
    ordered = sorted(set(clusters), key=lambda c: (digest(f"130:{c}".encode("utf-8")), c))
    if not ordered or count < 2 or len(ordered) % count:
        raise ValueError("Expected equal nonempty cluster folds")
    return {cluster: i % count + 1 for i, cluster in enumerate(ordered)}


def _model_hashes():
    models = {STUDY_MODELS / name: sha for name, sha in BUNDLES.items()} | {BUNDLE: BUNDLE_SHA256}
    return {path.name: digest(verified_bytes(path, expected)) for path, expected in models.items()}


def _saved_scores(path):
    raw = verified_bytes(path, SCORES_SHA)
    records = [json.loads(line) for line in raw.splitlines()]
    scores = {(record["scenario"], record["query"]): record for record in records}
    if len(scores) != len(records) or set(s for s, _ in scores) != set(SCENARIOS):
        raise ValueError("Duplicate or invalid Task 13.0 score rows")
    return scores


def _validate_row(row, saved, catalog, qrels, clusters):
    query = row["query"]
    ids, retrieval = row["candidate_ids"], row["retrieval_scores"]
    if (len(ids) != CANDIDATE_K or len(set(ids)) != CANDIDATE_K or query in ids
            or not set(ids) <= catalog.keys() or len(retrieval) != CANDIDATE_K):
        raise ValueError(f"Invalid candidate pool for {query}")
    if (saved["pool_ids"], saved["retrieval_scores"], saved["cluster"], row["cluster"]) != (
        ids, retrieval, clusters[query], clusters[query]
    ) or {saved["gold"]} != qrels[query] or saved["features"].keys() != set(ids):
        raise ValueError(f"Task 13.0 scores and features do not match Task 12.1 for {query}")
    retrieval_map = dict(zip(ids, retrieval, strict=True))
    for method in (RENORM, CA):
        base = saved["scores"][method]
        if base.keys() != retrieval_map.keys() or any(not 0 <= score <= 1 for score in base.values()):
            raise ValueError(f"Missing or invalid base scores for {method} / {query}")
        order = sorted(ids, key=lambda offer: (-base[offer], -retrieval_map[offer], offer))
        if order != saved["orders"][method] or order != row["ranking"][method]["offer_ids"]:
            raise ValueError(f"Base scores changed the historical order for {method} / {query}")


def load_inputs(score_path):
    verified_bytes(REFERENCE, REFERENCE_SHA)
    historical = json.loads(verified_bytes(DEVELOPMENT, DEVELOPMENT_SHA))
    scores = _saved_scores(score_path)
    _, catalog, qrels, clusters, source = load_verified_inputs()
    if not (len(catalog) == len(qrels) == len(clusters) == 500
            and Counter(Counter(clusters.values()).values()) == {2: 250}):
        raise ValueError("Expected 500 offers in 250 paired clusters")
    if not all(len(gold) == 1 and all(query in qrels[partner] and clusters[query] == clusters[partner]
                                     for partner in gold) for query, gold in qrels.items()):
        raise ValueError("Expected symmetric, same-cluster qrels with one partner per query")
    folds = assign_folds(clusters.values())
    if digest(encoded(folds)) != FOLDS_SHA or scores.keys() != {(s, q) for s in SCENARIOS for q in qrels}:
        raise ValueError("Scores or folds differ from the preregistered cohort")
    models = _model_hashes()
    snapshots = {}
    pool_reference = None
    for scenario in SCENARIOS:
        receipt = historical["runs"][scenario]
        raw = verified_bytes(STUDY_MODELS / f"per_query_{scenario}.jsonl", receipt["trace_sha256"])
        verify_trace(raw, receipt, qrels)
        rows = [json.loads(line) for line in raw.splitlines()]
        triples = [(row["query"], row["candidate_ids"], row["retrieval_scores"]) for row in rows]
        if digest(encoded(triples)) != POOL_SHA or (pool_reference is not None and triples != pool_reference):
            raise ValueError(f"Pools differ in {scenario}")
        pool_reference = triples
        for row in rows:
            _validate_row(row, scores[scenario, row["query"]], catalog, qrels, clusters)
            row["fold"] = folds[row["cluster"]]
            actual = {m: _ranking_metrics(tuple(row["ranking"][m]["offer_ids"]), qrels[row["query"]],
                                          (1, TOP_K), TOP_K) for m in BASELINES}
            for method, ranking in actual.items():
                if ranking["first_relevant_rank"] != row["ranking"][method]["first_relevant_rank"]:
                    raise ValueError(f"Saved full rank differs for {method} / {row['query']}")
            row["ranking"] = actual
        snapshots[scenario] = rows
    provenance = {
        "development_summary_sha256": DEVELOPMENT_SHA, "input_manifest_sha256": REFERENCE_SHA,
        "inputs": source["source"], "dev_rows_sha256": source["dev_rows_sha256"],
        "qrels_sha256": source["qrels_sha256"], "cluster_map_sha256": source["dev_cluster_map_sha256"],
        "pool_sha256": POOL_SHA, "fold_map_sha256": FOLDS_SHA, "base_scores_sha256": SCORES_SHA,
        "baseline_traces_sha256": {s: historical["runs"][s]["trace_sha256"] for s in SCENARIOS},
        "models_sha256": models, "main_revision_at_start": MAIN_REVISION,
        "protocol_sha256_lf": PROTOCOL_SHA, "protocol_revision": PROTOCOL_REVISION,
        "baseline_evaluation_revision": historical["revision"],
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {p: version(p) for p in historical["environment"]["packages"]}},
    }
    return snapshots, scores, qrels, folds, catalog, historical, provenance


def _fuse(config, retrieval, renorm, ca_b10, scores):
    alpha, k = CONFIGURATIONS[config]
    if k is not None:
        return weighted_rrf(retrieval, renorm, ca_b10, alpha=alpha, k=k)
    return weighted_score_fusion(retrieval, scores[RENORM], scores[CA], alpha=alpha)


def _components(row, config, scores):
    base = row["ranking"]
    retrieval = dict(zip(row["candidate_ids"], row["retrieval_scores"], strict=True))
    return _fuse(config, retrieval, base[RENORM]["offer_ids"], base[CA]["offer_ids"], scores)


def add_hybrid_rankings(snapshots, scores, qrels):
    for scenario, rows in snapshots.items():
        for row in rows:
            query = row["query"]
            components = scores[scenario, query]["scores"]
            for config in CONFIGURATIONS:
                order = tuple(_components(row, config, components))
                row["ranking"][config] = _ranking_metrics(order, qrels[query], (1, TOP_K), TOP_K)


def _rr(rank: int | None) -> Fraction:
    return Fraction(1, rank) if rank is not None and rank <= TOP_K else Fraction()


def rank_metrics(ranks: Iterable[int | None]) -> dict[str, Fraction | None]:
    """Aggregate full-pool ranks for this one-positive-per-query study."""
    ranks = tuple(ranks)
    n = len(ranks)
    covered = n - ranks.count(None)
    if not n:
        raise ValueError("At least one eligible query is required")
    total_rr = sum(map(_rr, ranks), Fraction())
    recall = Fraction(covered, n)
    return {"candidate_recall_at_20": recall, "candidate_hit_at_20": recall,
            "hit_at_1": Fraction(ranks.count(1), n), "hit_at_5": Fraction(sum(bool(_rr(r)) for r in ranks), n),
            "mrr_at_5": total_rr / n, "conditional_mrr_at_5": total_rr / covered if covered else None}


def summarize(snapshots, methods):
    return {s: {m: rank_metrics(row["ranking"][m]["first_relevant_rank"] for row in rows)
                for m in methods} for s, rows in snapshots.items()}


def masked_stats(metrics):
    methods = metrics["clean"]
    summary = {}
    for method, reference in methods.items():
        summary[method] = {}
        for key, clean in reference.items():
            values = [metrics[s][method][key] for s in SCENARIOS[1:]]
            # Conditional MRR alone can be undefined in a cohort with no retrieved gold.
            if None in values:
                summary[method][key] = dict.fromkeys(("mean", "min", "max", "range", "delta_from_clean"))
                continue
            low, high, avg = min(values), max(values), mean(values)
            summary[method][key] = {"mean": avg, "min": low, "max": high, "range": high - low,
                                    "delta_from_clean": avg - clean if clean is not None else None}
    return summary


def mrr_pair(metrics, method):
    return {"clean": metrics["clean"][method]["mrr_at_5"],
            "masked_mean": mean(metrics[s][method]["mrr_at_5"] for s in SCENARIOS[1:])}


def compare_gates(candidate, reference):
    return {key: {"delta": candidate[key] - reference[key], "minimum": minimum,
                  "passed": candidate[key] - reference[key] >= minimum} for key, minimum in MINIMUM.items()}


def select(metrics):
    """Return an admissible fixed config or the preregistered Renormalization fallback."""
    reference = mrr_pair(metrics, RENORM)
    candidates = {m: mrr_pair(metrics, m) for m in CONFIGURATIONS}
    eligible = [m for m, scores in candidates.items() if all(g["passed"] for g in compare_gates(scores, reference).values())]
    return min(eligible, key=lambda m: (-candidates[m]["clean"], -candidates[m]["masked_mean"],
                                       CONFIGURATIONS[m][0], CONFIGURATIONS[m][1] is None, m),
               default=RENORM)


def grouped_evaluation(snapshots, folds):
    """Select only on other clusters and aggregate one held-out order per query."""
    if any(row["fold"] != folds[row["cluster"]] for rows in snapshots.values() for row in rows):
        raise ValueError("A query's fold differs from its cluster's fold")
    blocks = []
    for fold in sorted(set(folds.values())):
        selection = {s: [row for row in rows if row["fold"] != fold] for s, rows in snapshots.items()}
        held = {s: [row for row in rows if row["fold"] == fold] for s, rows in snapshots.items()}
        chosen_clusters = {row["cluster"] for row in selection["clean"]}
        held_clusters = {row["cluster"] for row in held["clean"]}
        if chosen_clusters & held_clusters or chosen_clusters | held_clusters != folds.keys():
            raise ValueError("Fold assignment leaked or lost clusters")
        selection_metrics = summarize(selection, (RENORM, *CONFIGURATIONS))
        chosen = select(selection_metrics)
        for rows in held.values():
            for row in rows:
                row["ranking"][OOF] = row["ranking"][chosen]
                row["out_of_fold_method"] = chosen
        held_metrics = summarize(held, (RENORM, CA, OOF))
        blocks.append({"fold": fold, "selection_clusters": len(chosen_clusters), "held_out_clusters": len(held_clusters),
                       "selection_queries_per_scenario": len(selection["clean"]), "held_out_queries_per_scenario": len(held["clean"]),
                       "chosen": chosen, "selection_mrr": {m: mrr_pair(selection_metrics, m) for m in (RENORM, *CONFIGURATIONS)},
                       "held_out": held_metrics, "held_out_mrr_gates": compare_gates(mrr_pair(held_metrics, OOF),
                                                                                  mrr_pair(held_metrics, RENORM))})
    pooled = summarize(snapshots, (RENORM, CA, OOF))
    counts = Counter(block["chosen"] for block in blocks)
    return {"folds": blocks, "selection_counts": {m: counts[m] for m in (*CONFIGURATIONS, RENORM)},
            "pooled_metrics": pooled, "pooled_masked": masked_stats(pooled)}


def verify_baselines(snapshots, historical):
    numbers = summarize(snapshots, BASELINES)
    for scenario, methods in numbers.items():
        for method, metrics in methods.items():
            for key, value in metrics.items():
                if abs(float(value) - historical["runs"][scenario]["methods"][method][key]) > 1e-15:
                    raise ValueError(f"Baseline changed for {scenario} / {method} / {key}")
    for method, wanted in ((RENORM, (0.676133, 0.667211)), (CA, (0.668233, 0.665067))):
        values = mrr_pair(numbers, method)
        if tuple(round(float(value), 6) for value in values.values()) != wanted:
            raise ValueError(f"Task 13.1 baseline receipt differs for {method}")


def comparisons(snapshots, metrics):
    all_comparisons = {}
    for scenario, rows in snapshots.items():
        by_method = {}
        reference = metrics[scenario]
        for method in CONFIGURATIONS:
            by_baseline = {}
            for baseline in (RENORM, CA):
                result = paired(rows, rows, method, baseline)
                delta = reference[method]["mrr_at_5"] - reference[baseline]["mrr_at_5"]
                result["delta_mrr_at_5"] = delta
                result["relative_delta_mrr_at_5"] = delta / reference[baseline]["mrr_at_5"]
                for k in (1, TOP_K):
                    key = f"hit_at_{k}"
                    result[f"delta_{key}"] = reference[method][key] - reference[baseline][key]
                by_baseline[baseline] = result
            overlap = {}
            for k in (1, TOP_K):
                hits = [{row["query"] for row in rows if row["ranking"][m]["hit_at_k"][k]}
                        for m in (RENORM, CA, method)]
                renorm, ca, hybrid = hits
                overlap[str(k)] = {"unique_ca_total": len(ca - renorm),
                                   "unique_ca_retained": len((ca - renorm) & hybrid),
                                   "renorm_hits_lost": len(renorm - hybrid)}
            by_method[method] = {"vs": by_baseline, "preservation": overlap}
        all_comparisons[scenario] = by_method
    return all_comparisons


def oracle(snapshots, numbers):
    result = {}
    for scenario, rows in snapshots.items():
        ranks = [min((row["ranking"][m]["first_relevant_rank"] for m in (RENORM, CA)
                      if row["ranking"][m]["first_relevant_rank"] is not None), default=None) for row in rows]
        result[scenario] = {"oracle": rank_metrics(ranks)}
    masked = masked_stats(result)["oracle"]
    values = {s: {k: result[s]["oracle"][k] for k in ("hit_at_1", "hit_at_5", "mrr_at_5")} for s in SCENARIOS}
    values["masked_mean"] = {k: masked[k]["mean"] for k in values["clean"]}
    for key, expected in (("clean", Fraction(20963, 30000)), ("masked_mean", Fraction(61541, 90000))):
        if values[key]["mrr_at_5"] != expected:
            raise ValueError(f"Oracle differs from Task 13.0 / {key}")
    return {"metrics": values,
            "mrr_gap_to_configurations": {s: {m: values[s]["mrr_at_5"] - scores["mrr_at_5"]
                                             for m, scores in numbers[s].items() if m in CONFIGURATIONS}
                                          for s in SCENARIOS}}


def examples(snapshots, scores, catalog, config):
    methods = (RENORM, CA, config)
    cases = (
        ("recovers_renorm_miss", lambda r, c, h: h and not r),
        ("worsens_renorm_hit", lambda r, c, h: r and not h),
        ("preserves_unique_ca_hit", lambda r, c, h: c and not r and h),
        ("loses_base_hit", lambda r, c, h: (r or c) and not h),
    )
    ordered = [(s, r) for s, rows in snapshots.items() for r in sorted(rows, key=lambda r: r["query"])]
    result, used = {}, set()
    for case, predicate in cases:
        matched = [(s, r) for s, r in ordered
                   if predicate(*(r["ranking"][m]["hit_at_k"][TOP_K] for m in methods))]
        if not matched:
            result[case] = None
            continue
        scenario, row = next(((s, r) for s, r in matched if r["cluster"] not in used), matched[0])
        used.add(row["cluster"])
        query, (gold,) = row["query"], row["qrels"]
        saved = scores[scenario, query]
        fused = _components(row, config, saved["scores"])
        ids = [gold]
        for m in methods:
            order = row["ranking"][m]["offer_ids"]
            ids.extend((next(offer for offer in order if offer != gold), order[TOP_K - 1]))
        candidates = []
        for offer in dict.fromkeys(ids):
            channels = dict(zip(FIELDS, saved["features"][offer], strict=True))
            candidates.append({
                "offer_id": offer, "title": catalog[offer].title, "known_partner": offer == gold,
                "feature_similarities": channels, "feature_availability": {k: v is not None for k, v in channels.items()},
                "base_scores": {m: saved["scores"][m][offer] for m in methods[:2]},
                "ranks": {m: row["ranking"][m]["offer_ids"].index(offer) + 1 for m in methods},
                "fusion_components": dict(zip(methods[:2], fused[offer], strict=True)), "fusion_score": sum(fused[offer]),
            })
        result[case] = {"scenario": scenario, "query": query, "query_title": catalog[query].title,
                        "query_attribute_presence": {k.removeprefix("query_has_"): v for k, v in saved["runtime"].items()
                                                     if k.startswith("query_has_")},
                        "candidates": candidates, "eligible_scenario_queries": len(matched)}
    return {"configuration": config, "cases": result}


def _git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def _check_protocol():
    if _git("status", "--porcelain"):
        raise ValueError("Commit the protocol and runner before evaluating")
    if digest(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")) != PROTOCOL_SHA:
        raise ValueError("Preregistered protocol has changed")
    subprocess.run(["git", "merge-base", "--is-ancestor", PROTOCOL_REVISION, "HEAD"], check=True)
    return _git("log", "-1", "--format=%H", "--", "run_hybrid_catalog_adaptive.py", "hybrid_catalog_adaptive.py")


def _write_traces(out, snapshots, qrels, folds, metrics, group):
    paths = {}
    fold_path = out / "folds.json"
    fold_path.write_bytes(encoded(folds))
    paths[fold_path.name] = digest(fold_path.read_bytes())
    for scenario, rows in snapshots.items():
        path = out / f"per_query_{scenario}.jsonl"
        path.write_bytes(b"".join(encoded(row) + b"\n" for row in rows))
        raw = path.read_bytes()
        retrieved = sum(bool(qrels[row["query"]] & set(row["candidate_ids"])) for row in rows)
        reference = {"queries": len(rows), "queries_with_partner_in_pool": retrieved,
                     "retrieved_directed_qrels": retrieved,
                     "methods": {m: {k: None if v is None else float(v) for k, v in values.items()}
                                 for m, values in (metrics[scenario] | {OOF: group["pooled_metrics"][scenario][OOF]}).items()}}
        verify_trace(raw, reference, qrels)
        # Independently validate held-out routing within the persisted result.
        policies = {block["fold"]: block["chosen"] for block in group["folds"]}
        for row in map(json.loads, raw.splitlines()):
            chosen = policies[folds[row["cluster"]]]
            if row["out_of_fold_method"] != chosen or row["ranking"][OOF] != row["ranking"][chosen]:
                raise ValueError("Saved held-out row differs from the selection policy")
        paths[path.name] = digest(raw)
    return paths


def run(out: Path, scores_path: Path):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    revision = _check_protocol()
    snapshots, scores, qrels, folds, catalog, historical, provenance = load_inputs(scores_path)
    verify_baselines(snapshots, historical)
    print("Verified frozen inputs and all baseline rankings and metrics", flush=True)
    add_hybrid_rankings(snapshots, scores, qrels)
    group = grouped_evaluation(snapshots, folds)
    full = summarize(snapshots, METHODS)
    selected = select(full)
    full_checks = compare_gates(mrr_pair(full, selected), mrr_pair(full, RENORM))
    pooled = group["pooled_metrics"]
    oof_checks = compare_gates(mrr_pair(pooled, OOF), mrr_pair(pooled, RENORM))
    admitted = selected != RENORM and all(g["passed"] for g in (*full_checks.values(), *oof_checks.values()))
    if _model_hashes() != provenance["models_sha256"]:
        raise ValueError("Fitted artifact changed during the evaluation")
    out.mkdir(parents=True)
    hashes = _write_traces(out, snapshots, qrels, folds, full, group)
    summary = {
        "revision": revision, "provenance": provenance, "local_result_sha256": hashes,
        "settings": {"candidate_k": CANDIDATE_K, "top_k": TOP_K, "other_sources_only": False,
                     "scenarios": SCENARIOS, "queries_per_scenario": len(qrels), "clusters": len(folds),
                     "qrels": sum(map(len, qrels.values()))},
        "configurations": {m: {"alpha": a, "k": k, "fusion": "rrf" if k else "min_max_scores"}
                           for m, (a, k) in CONFIGURATIONS.items()},
        "full_development": full, "masked_statistics": masked_stats(full),
        "comparisons": comparisons(snapshots, full), "grouped_evaluation": group, "oracle": oracle(snapshots, full),
        "gates": {"full_development": full_checks, "pooled_out_of_fold": oof_checks},
        "full_selection": selected, "eligible_for_external": admitted,
        "final_configuration": selected if admitted else None,
        "examples": examples(snapshots, scores, catalog, "H-RRF35" if selected == RENORM else selected),
    }
    (out / "summary.json").write_bytes((json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2,
                                                allow_nan=False, default=float) + "\n").encode("utf-8"))
    print(f"Full selection={selected}, external eligibility={admitted}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=Path("tmp/task130/existing_scores.jsonl"))
    args = parser.parse_args()
    run(args.out, args.scores)
