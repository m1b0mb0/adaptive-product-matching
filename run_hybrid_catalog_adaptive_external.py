"""Compare fixed H-RRF35 on the saved Abt-Buy and Amazon-Google pools."""

import argparse
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from adaptive_corrected import FrozenCorrectedScorer
from adaptive_lr_runtime import BUNDLE, BUNDLE_SHA256, AdaptiveLRPairScorer
from catalog_adaptive_lr_data import digest, encoded, verified_bytes
from final_evaluation import no_fit
from frozen_v1_runtime import (
    _OFFICIAL_BUNDLE, _OFFICIAL_BUNDLE_SHA256, _OFFICIAL_CONFIG, _OFFICIAL_CONFIG_SHA256, load_corrected_scorer,
)
from hybrid_catalog_adaptive import weighted_rrf
from product_catalog import offer_to_pair
from run_catalog_adaptive_lr import CA_SCHEMA, CANDIDATE_K, TOP_K, SharedPairFeatures, catalog_extractor, paired, snapshot, verify_trace
from run_catalog_adaptive_lr_external import BUNDLES, DEVELOPMENT, DOCS, INPUTS, STUDY_MODELS, cached_extractor, inputs, load_models
from run_hybrid_catalog_adaptive import CA, CONFIGURATIONS, MAIN_REVISION, RENORM
from run_search_abt_buy import aggregate, load_inputs
from search_evaluation import _ranking_metrics
from search_metrics import candidate_recall_at_k
from search_system import Candidate, SearchEngine, TfidfCandidateRetriever


PROTOCOL = DOCS / "hybrid_catalog_adaptive_external_protocol.md"
PROTOCOL_REVISION = "fc0252448e4f38e04a8fdb9b141806dc08c2ed17"
PROTOCOL_SHA = "f93bf8e577d923acb9380445c5be3752a766a3d114f1e5632dca72736653ec0b"
STUDIES = {
    "abt_buy": ("abt_buy_evaluation_summary.json", "5554e534c00a3dec40d1901871be35785b5e9feaa5f202e654681efee6a15332",
                "a480f830ae4a072694a1da8bb6e1d140beaab3bac475166452b0b531fc2fed0a", (2173, 2173, 2194)),
    "amazon_google": ("catalog_adaptive_lr_external_summary.json", "b154e5e55f14b9322a03537b99d56714ef65090c622e9fef1b039ef0d61040be",
                      "90adc9f16255054a658e71bef6a3aa722c75ff9824320f7f19f49618b01741ed", (4589, 2404, 2600)),
}
HYBRID = "H-RRF35"
CORRECTED = "adaptive-corrected"
METHODS = ("tfidf", "fixed", RENORM, CORRECTED, "Historical-A8", "Historical-B10", "Medium-B10", *CA_SCHEMA, HYBRID)
NEW_SCORERS = {"abt_buy": ("Medium-B10", *CA_SCHEMA), "amazon_google": (CORRECTED,)}
CONTRASTS = tuple((HYBRID, m) for m in (RENORM, CA, "tfidf", "fixed"))
ABT_CONTRASTS = ((CA, "Historical-B10"), (CA, "Medium-B10"))
BOOTSTRAP_SEED = 20261129
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_BATCH = 128


def _model_hashes():
    expected = {STUDY_MODELS / name: sha for name, sha in BUNDLES.items()} | {
        BUNDLE: BUNDLE_SHA256, _OFFICIAL_BUNDLE: _OFFICIAL_BUNDLE_SHA256,
        _OFFICIAL_CONFIG: _OFFICIAL_CONFIG_SHA256,
    }
    return {path.name: digest(verified_bytes(path, sha)) for path, sha in expected.items()}


def _ranking(order, relevant):
    positions = {offer: rank for rank, offer in enumerate(order, 1)}
    return _ranking_metrics(tuple(order), relevant, (1, TOP_K), TOP_K) | {
        "partner_ranks": {partner: positions.get(partner) for partner in sorted(relevant)},
    }


def _pool_hash(rows):
    return digest(encoded([(r["query"], r["candidate_ids"], r["retrieval_scores"]) for r in rows]))


def verify_metrics(raw, aggregate_, qrels):
    retrieval = aggregate_["retrieval"]
    stats = {
        "queries": aggregate_["queries"], "queries_with_partner_in_pool": retrieval["queries_with_partner_in_pool"],
        "retrieved_directed_qrels": retrieval["retrieved_qrels"],
        "methods": {m: v | {"candidate_recall_at_20": retrieval["candidate_macro_recall_at_20"],
                           "candidate_hit_at_20": retrieval["candidate_hit_at_20"]}
                    for m, v in aggregate_["methods"].items()},
    }
    return verify_trace(raw, stats, qrels)


def validate_row(row, catalog, qrels):
    query = row["query"]
    relevant = qrels[query]
    ids = row["candidate_ids"]
    scores = row["retrieval_scores"]
    pool = dict(zip(ids, scores, strict=True))
    if (len(ids) != CANDIDATE_K or len(pool) != len(ids) or row["source"] != catalog[query].source
            or not row["eligible"] or row["qrels"] != sorted(relevant)):
        raise ValueError(f"Invalid candidate pool, source or judgments for {query}")
    if (any(type(s) not in (float, int) or not 0 < s <= 1 for s in scores)
            or any(offer not in catalog or catalog[offer].source == catalog[query].source for offer in ids)
            or sorted(ids, key=lambda offer: (-pool[offer], offer)) != ids
            or row["ranking"]["tfidf"]["offer_ids"] != ids
            or candidate_recall_at_k(ids, relevant, CANDIDATE_K) != row["candidate_recall_at_k"]):
        raise ValueError(f"Saved retrieval differs for {query}")
    for method, ranking in row["ranking"].items():
        order = ranking["offer_ids"]
        if len(order) != len(ids) or set(order) != pool.keys():
            raise ValueError(f"{method} is not a full ranking of the saved pool for {query}")
        expected = _ranking(order, relevant)
        expected["offer_ids"] = list(expected["offer_ids"])
        expected["hit_at_k"] = {str(k): v for k, v in expected["hit_at_k"].items()}
        if expected != ranking:
            raise ValueError(f"Saved rankings or metric contributions differ for {method} / {query}")


def load_study(name):
    summary_name, summary_sha, pool_sha, counts = STUDIES[name]
    prior = json.loads(verified_bytes(DOCS / summary_name, summary_sha))
    if name == "abt_buy":
        catalog, qrels, _, hashes = load_inputs()
        old_metrics = prior["overall"]
        aliases = {"Historical-A8": "A8", "Historical-B10": "B10"}
        if hashes != prior["inputs_sha256"]:
            raise ValueError("Prepared Abt-Buy inputs differ from Task 11.2")
    else:
        catalog, qrels, manifest = inputs()
        verified_bytes(INPUTS, prior["inputs_sha256"])
        hashes = {"archive": manifest["archive_sha256"], "manifest.json": prior["inputs_sha256"],
                  **{n: meta["sha256"] for n, meta in manifest["artifacts"].items()}}
        old_metrics = prior["cohorts"]["overall"]
        aliases = {}
    root = Path("results") / f"{name}_external"
    local = json.loads((root / "summary.json").read_bytes())
    if {k: v for k, v in prior.items() if k != "verification"} != local:
        raise ValueError(f"Published and local historical receipts differ for {name}")
    if (len(catalog), len(qrels), sum(map(len, qrels.values()))) != counts or not all(
        prior["config"][key] == expected for key, expected in (
            ("candidate_k", CANDIDATE_K), ("top_k", TOP_K), ("other_sources_only", True)
        )
    ):
        raise ValueError(f"Unexpected catalog, qrels or configuration for {name}")
    raw = verified_bytes(root / "per_query.jsonl", prior["per_query_sha256"])
    verify_metrics(raw, old_metrics, qrels)
    rows = [json.loads(line) for line in raw.splitlines()]
    retained = [m for m in METHODS if m != HYBRID and m not in NEW_SCORERS[name]]
    if [r["query"] for r in rows] != sorted(qrels) or _pool_hash(rows) != pool_sha:
        raise ValueError(f"Pinned query order, candidate IDs or retrieval scores differ for {name}")
    for row in rows:
        validate_row(row, catalog, qrels)
        row["ranking"] = {m: _ranking(row["ranking"][aliases.get(m, m)]["offer_ids"], qrels[row["query"]])
                          for m in retained}
    provenance = {
        "inputs_sha256": hashes, "baseline_summary_sha256": summary_sha, "baseline_trace_sha256": prior["per_query_sha256"],
        "pools_sha256": pool_sha, "baseline_revision": prior.get("revision", prior.get("git_sha")),
        "reused_rankings": retained, "new_scoring_methods": NEW_SCORERS[name],
    }
    return catalog, qrels, rows, provenance


def _sample_pairs(rows, catalog):
    return [offer_to_pair(catalog[row["query"]], catalog[row["candidate_ids"][0]])
            for row in rows[::max(1, len(rows) // 32)] if row["candidate_ids"]]


def score_missing(rows, catalog, qrels, scorers):
    """Rerank only the missing methods on the immutable input pools."""
    if any(set(row["ranking"]) & scorers.keys() for row in rows):
        raise ValueError("Refusing to rescore a historical method")
    engine = SearchEngine(catalog, "logistic", pair_scorer=next(iter(scorers.values())))
    with no_fit():
        for row in rows:
            query = row["query"]
            pool = [Candidate(catalog[k], s) for k, s in zip(row["candidate_ids"], row["retrieval_scores"], strict=True)]
            for name, scorer in scorers.items():
                engine.pair_scorer = scorer
                results = engine.rank_candidates(catalog[query], pool, top_k=CANDIDATE_K)
                order = [r.offer.offer_id for r in results]
                row["ranking"][name] = _ranking(order, qrels[query]) | {
                    "scores": {r.offer.offer_id: r.similarity_score for r in results},
                }


def add_fusion(rows, qrels):
    alpha, k = CONFIGURATIONS[HYBRID]
    for row in rows:
        base = row["ranking"]
        retrieval = dict(zip(row["candidate_ids"], row["retrieval_scores"], strict=True))
        components = weighted_rrf(retrieval, base[RENORM]["offer_ids"], base[CA]["offer_ids"], alpha=alpha, k=k)
        base[HYBRID] = _ranking(tuple(components), qrels[row["query"]]) | {
            "scores": {offer: float(sum(terms)) for offer, terms in components.items()},
        }


def positive_components(qrels):
    """Group the explicit gold graph without adding any edge to qrels."""
    remaining = set(qrels)
    groups = []
    for start in sorted(qrels):
        if start not in remaining:
            continue
        group = {start}
        pending = [start]
        while pending:
            neighbors = qrels[pending.pop()] - group
            group.update(neighbors)
            pending.extend(neighbors)
        remaining.difference_update(group)
        groups.append(tuple(sorted(group)))
    return groups


def _rr_units(rank):
    return 60 // rank if rank is not None and rank <= TOP_K else 0


def bootstrap(components, differences, *, repetitions=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED):
    sizes = np.array([len(group) for group in components], dtype=np.int64)
    sums = np.array([sum(differences[q] for q in group) for group in components], dtype=np.int64)
    n = len(components)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for start in range(0, repetitions, BOOTSTRAP_BATCH):
        sample = rng.integers(0, n, size=(min(BOOTSTRAP_BATCH, repetitions - start), n), dtype=np.int64)
        draws.extend((sums[sample].sum(axis=1) / (60 * sizes[sample].sum(axis=1))).tolist())
    low, high = np.percentile(draws, [2.5, 97.5], method="linear").tolist()
    return draws, {
        "repetitions": repetitions, "seed": seed, "rng": "NumPy PCG64",
        "component_count": n, "component_size_counts": dict(Counter(sizes.tolist())),
        "interval_95": [low, high], "interval_includes_zero": low <= 0 <= high,
        "point_estimate": int(sums.sum()) / (60 * int(sizes.sum())),
    }


def rr_differences(rows, method, reference):
    return {r["query"]: _rr_units(r["ranking"][method]["first_relevant_rank"])
                         - _rr_units(r["ranking"][reference]["first_relevant_rank"]) for r in rows}


def contrasts(rows, overall, pairs):
    answer = {}
    for method, reference in pairs:
        delta = sum(rr_differences(rows, method, reference).values()) / (60 * len(rows))
        baseline = overall["methods"][reference]["mrr_at_5"]
        values = paired(rows, rows, method, reference)
        answer[f"{method}-{reference}"] = values | {
            "delta_mrr_at_5": delta, "relative_delta_mrr_at_5": delta / baseline if baseline else None,
        }
    return answer


def _write_result(out, name, catalog, qrels, rows, provenance):
    if _pool_hash(rows) != provenance["pools_sha256"]:
        raise ValueError(f"Candidate pools changed for {name}")
    components = positive_components(qrels)
    group_of = {q: group[0] for group in components for q in group}
    for row in rows:
        row["cluster"] = group_of[row["query"]]
        if set(row["ranking"]) != set(METHODS):
            raise ValueError(f"Incomplete results for {row['query']}")
    overall = aggregate(rows)
    measures = contrasts(rows, overall, CONTRASTS + (ABT_CONTRASTS if name == "abt_buy" else ()))
    draws, interval = bootstrap(components, rr_differences(rows, HYBRID, RENORM))
    if interval["point_estimate"] != measures[f"{HYBRID}-{RENORM}"]["delta_mrr_at_5"]:
        raise ValueError("Paired and bootstrap point estimates differ")
    trace = out / f"{name}_per_query.jsonl"
    trace.write_bytes(b"".join(encoded(row) + b"\n" for row in rows))
    body = trace.read_bytes()
    verify_metrics(body, overall, qrels)
    bootstrap_path = out / f"{name}_bootstrap.json"
    bootstrap_path.write_bytes(encoded(draws) + b"\n")
    return {
        "provenance": provenance, "catalog_offers": len(catalog), "queries_without_qrels": len(catalog) - len(qrels),
        "overall": overall, "paired_contrasts": measures,
        "bootstrap_primary": interval | {"draws_sha256": digest(bootstrap_path.read_bytes())},
        "per_query_sha256": digest(body), "independently_verified_queries": len(qrels),
    }


def _wdc_mrr():
    ca = json.loads(verified_bytes(DEVELOPMENT, "c8cb0db38118c8e35c13da0c4c447aada9cb4b1b1fed75333153d001db9ebc18"))
    hpath = DOCS / "hybrid_catalog_adaptive_development_summary.json"
    raw = hpath.read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != "c0c26ef706763c0af8900d391bd51589f431867b6f73eb274fa621ab85a1b161":
        raise ValueError("The Task 13.1 summary differs from the recorded result")
    h = json.loads(raw)
    baselines = ("tfidf", "fixed", RENORM, "Historical-B10", "Medium-B10", CA)
    return {
        "wdc_clean": {m: ca["runs"]["clean"]["methods"][m]["mrr_at_5"] for m in baselines}
                     | {HYBRID: h["full_development"]["clean"][HYBRID]["mrr_at_5"]},
        "wdc_masked_mean": {m: ca["masked_seed_summary"][m]["mrr_at_5"]["mean"] for m in baselines}
                           | {HYBRID: h["masked_statistics"][HYBRID]["mrr_at_5"]["mean"]},
    }


def _check_protocol():
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Use a clean research checkout")
    subprocess.run(["git", "merge-base", "--is-ancestor", PROTOCOL_REVISION, "HEAD"], check=True)
    if digest(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")) != PROTOCOL_SHA:
        raise ValueError("Preregistered protocol has changed")
    return subprocess.check_output(["git", "log", "-1", "--format=%H", "--", Path(__file__).name], text=True).strip()


def _refuse(*args, **kwargs):
    raise RuntimeError("Retrieval and supervised fit are forbidden in this replay")


def run(out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    revision = _check_protocol()
    pinned = _model_hashes()
    wdc = _wdc_mrr()
    studies = {name: load_study(name) for name in STUDIES}
    with no_fit():
        medium, ca, historical, packages = load_models()
        corrected = load_corrected_scorer()
    models = {"Medium-B10": medium["model"], **ca["models"], **{m: p.model for m, p in historical.items()}}
    before = snapshot(models), corrected.informativeness.tobytes()
    results = {}
    out.mkdir(parents=True)
    with patch.object(TfidfCandidateRetriever, "retrieve", _refuse), patch.object(LogisticRegression, "fit", _refuse):
        for name, (catalog, qrels, rows, provenance) in studies.items():
            sample = _sample_pairs(rows, catalog)
            if name == "abt_buy":
                cat_features = SharedPairFeatures(cached_extractor(catalog_extractor(catalog), catalog, sample))
                train_features = cached_extractor(medium["extractor"], catalog, sample)
                scorers = {"Medium-B10": AdaptiveLRPairScorer(train_features, medium["model"], "B10"),
                           **{m: AdaptiveLRPairScorer(cat_features, ca["models"][m], schema)
                              for m, schema in CA_SCHEMA.items()}}
            else:
                train_features = cached_extractor(corrected.extractor, catalog, sample)
                scorers = {CORRECTED: FrozenCorrectedScorer(train_features, corrected.informativeness)}
            if tuple(scorers) != NEW_SCORERS[name]:
                raise ValueError(f"Unexpected scorers for {name}")
            print(f"{name}: verified {len(rows)} pools, scoring only {list(scorers)}", flush=True)
            score_missing(rows, catalog, qrels, scorers)
            add_fusion(rows, qrels)
            results[name] = _write_result(out, name, catalog, qrels, rows, provenance)
    if before != (snapshot(models), corrected.informativeness.tobytes()) or pinned != _model_hashes():
        raise ValueError("Fitted artifacts changed during the study")
    alpha, k = CONFIGURATIONS[HYBRID]
    summary = {
        "revision": revision, "main_revision_at_start": MAIN_REVISION, "protocol_revision": PROTOCOL_REVISION,
        "protocol_sha256_lf": PROTOCOL_SHA, "models_sha256": pinned,
        "environment": {"python": platform.python_version(), "os": platform.platform(), "packages": packages,
                        "blas_threads": 1},
        "configuration": {"id": HYBRID, "alpha": float(alpha), "k": k, "candidate_k": CANDIDATE_K,
                          "top_k": TOP_K, "other_sources_only": True, "methods": METHODS},
        "catalogs": results, "mrr_at_5_by_catalog": wdc | {
            name: {m: metrics["mrr_at_5"] for m, metrics in result["overall"]["methods"].items()}
            for name, result in results.items()
        },
        "reproduction_command": "python -B -X utf8 run_hybrid_catalog_adaptive_external.py --out tmp/task132comparative/study",
    }
    (out / "summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False,
                                                allow_nan=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
