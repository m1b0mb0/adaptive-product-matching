"""Evaluate the seven frozen Abt-Buy search modes under the Task 11.1 protocol."""

import argparse
import json
import math
import platform
import subprocess
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from adaptive_lr_runtime import BUNDLE_SHA256, load_adaptive_scorers
from catalog_import import parse_catalog
from final_evaluation import no_fit
from frozen_v1_runtime import (
    _OFFICIAL_BUNDLE_SHA256, _OFFICIAL_CONFIG_SHA256, load_corrected_scorer, load_logistic_scorer,
)
from matching import FIELDS, norm, pair_field
from prepare_abt_buy import DEFAULT_ARCHIVE, DEFAULT_OUTPUT, SOURCES, json_bytes, research_id
from product_catalog import ProductOffer, offer_to_pair
from run_search_adaptive_lr import A8ParityScorer
from search_evaluation import evaluate_search
from search_system import SearchEngine


REFERENCE = Path("docs/search_system/abt_buy_dataset_summary.json")
REFERENCE_SHA256 = "eeec9fa76673f85d1fa4f640392419fc9c7b68beda06d4d37b969fffa0e71351"
PROTOCOL = Path("docs/search_system/abt_buy_evaluation_protocol.md")
METHODS = ("tfidf", "fixed", "renorm", "adaptive-corrected", "A8", "A10", "B10")
CONTRASTS = (("B10", "tfidf"), ("A8", "renorm"), ("A10", "renorm"), ("B10", "renorm"),
             ("A10", "A8"), ("B10", "A8"), ("B10", "A10"))
STRATA = ("all", "none", "some")
CANDIDATE_K, TOP_K = 20, 5


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def pinned_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def load_inputs(data_dir=DEFAULT_OUTPUT, archive=DEFAULT_ARCHIVE, reference=REFERENCE):
    summary = json.loads(pinned_bytes(reference, REFERENCE_SHA256))
    pinned_bytes(archive, summary["archive"]["sha256"])
    expected_manifest = summary["reproducibility"]["manifest_sha256"]
    manifest = json.loads(pinned_bytes(data_dir / "manifest.json", expected_manifest))
    if any(manifest[key] != summary[key] for key in ("archive", "artifacts", "gold", "sources", "offers_total")):
        raise ValueError("Prepared manifest differs from the Task 11.1 summary")
    files = {name: pinned_bytes(data_dir / name, meta["sha256"]) for name, meta in manifest["artifacts"].items()}
    catalog, stored = {}, json.loads(files["research_catalog.json"])
    for prefix, source in SOURCES.items():
        records = parse_catalog(files[f"{prefix}.json"], "json")
        if len(records) != manifest["sources"][prefix]["offers"]:
            raise ValueError(f"Wrong offer count for {source}")
        for record in records:
            key = research_id(source, record.external_id)
            if record.source != source or key in catalog or stored[key]["external_id"] != record.external_id:
                raise ValueError("Canonical file and research IDs disagree")
            offer = record.to_offer(key)
            if offer != ProductOffer(**stored[key]["offer"]):
                raise ValueError("Canonical and research ProductOffer differ")
            catalog[key] = offer
    if catalog.keys() != stored.keys() or len(catalog) != manifest["offers_total"]:
        raise ValueError("Research projection does not cover the complete catalog")

    raw_qrels = json.loads(files["qrels.json"])
    if raw_qrels.keys() != catalog.keys() or any(not ids or ids != sorted(set(ids)) for ids in raw_qrels.values()):
        raise ValueError("Qrels must cover every query with ordered, distinct partners")
    qrels = {query: frozenset(ids) for query, ids in raw_qrels.items()}
    if any(partner not in catalog or catalog[query].source == catalog[partner].source or query not in qrels[partner]
           for query, ids in qrels.items() for partner in ids):
        raise ValueError("Qrels must be symmetric and cross-source with existing IDs")
    degrees = Counter(str(len(ids)) for ids in qrels.values())
    if degrees != manifest["gold"]["partner_count"] or sum(map(len, qrels.values())) != manifest["gold"]["directed_qrels"]:
        raise ValueError("Qrels aggregates differ from Task 11.1")
    hashes = {"Abt-Buy.zip": summary["archive"]["sha256"], "manifest.json": expected_manifest,
              "abt_buy_dataset_summary.json": REFERENCE_SHA256,
              **{name: item["sha256"] for name, item in manifest["artifacts"].items()}}
    return catalog, qrels, json.loads(files["buy_duplicate_cards.json"]), hashes


def description_stratum(query: ProductOffer, partners: list[ProductOffer]) -> str:
    comparable = sum(bool(norm(query.description) and norm(partner.description)) for partner in partners)
    return "all" if comparable == len(partners) else "some" if comparable else "none"


def evaluate_catalog(catalog, qrels, engines, retriever):
    with no_fit():
        result = evaluate_search(catalog, sorted(catalog), qrels, retriever, engines, candidate_k=CANDIDATE_K,
                                 hit_ks=(1, TOP_K), mrr_k=TOP_K, other_sources_only=True,
                                 include_retrieval_scores=True)
    rows = []
    for query, row in result["per_query"].items():
        partners = sorted(qrels[query])
        source = catalog[query].source
        if any(catalog[candidate].source == source for candidate in row["candidate_ids"]):
            raise ValueError("Same-source candidate reached the shared pool")
        for values in row["ranking"].values():
            ranks = {candidate: rank for rank, candidate in enumerate(values["offer_ids"], 1)}
            values["partner_ranks"] = {partner: ranks.get(partner) for partner in partners}
        rows.append({"query": query, "source": source, "qrels": partners,
                     "description_stratum": description_stratum(catalog[query], [catalog[p] for p in partners]),
                     **row})
    return rows


def aggregate(rows):
    if not rows:
        return {"queries": 0, "retrieval": None, "methods": None}
    hits = [len(set(row["candidate_ids"]).intersection(row["qrels"])) for row in rows]
    in_pool = [row for row, found in zip(rows, hits, strict=True) if found]
    known = sum(len(row["qrels"]) for row in rows)
    metrics = {"candidate_macro_recall_at_20": mean(row["candidate_recall_at_k"] for row in rows),
               "candidate_hit_at_20": len(in_pool) / len(rows), "queries_with_partner_in_pool": len(in_pool),
               "empty_pools": sum(not row["candidate_ids"] for row in rows),
               "no_partner_in_pool": len(rows) - len(in_pool),
               "partial_partners": sum(0 < h < len(r["qrels"]) for r, h in zip(rows, hits, strict=True)),
               "all_partners": sum(h == len(r["qrels"]) for r, h in zip(rows, hits, strict=True)),
               "directed_qrels": known, "retrieved_qrels": sum(hits), "missed_qrels": known - sum(hits)}
    methods = {}
    for method in rows[0]["ranking"]:
        values = [row["ranking"][method] for row in rows]
        counts = {k: sum(v["hit_at_k"][k] for v in values) for k in (1, TOP_K)}
        methods[method] = {"hit_at_1": counts[1] / len(rows), "hit_at_5": counts[TOP_K] / len(rows),
                           "hit_at_1_count": counts[1], "hit_at_5_count": counts[TOP_K],
                           "mrr_at_5": mean(v["mrr_at_k"] for v in values),
                           "conditional_mrr_at_5": mean(r["ranking"][method]["mrr_at_k"] for r in in_pool) if in_pool else None}
    return {"queries": len(rows), "retrieval": metrics, "methods": methods}


def paired_contrasts(rows):
    result = {}
    for better, reference in CONTRASTS:
        pairs = [(r["ranking"][better], r["ranking"][reference]) for r in rows]
        ranks = [(a["first_relevant_rank"], b["first_relevant_rank"]) for a, b in pairs if a["first_relevant_rank"] is not None]
        result[f"{better}-{reference}"] = {
            "delta_hit_at_1": mean(a["hit_at_k"][1] - b["hit_at_k"][1] for a, b in pairs),
            "delta_hit_at_5": mean(a["hit_at_k"][TOP_K] - b["hit_at_k"][TOP_K] for a, b in pairs),
            "delta_mrr_at_5": mean(a["mrr_at_k"] - b["mrr_at_k"] for a, b in pairs),
            "comparison_queries_in_pool": len(ranks),
            "rank_improved": sum(a < b for a, b in ranks), "rank_unchanged": sum(a == b for a, b in ranks),
            "rank_worsened": sum(a > b for a, b in ranks),
            **{f"top_{k}_{label}": sum(a["hit_at_k"][k] == hit and b["hit_at_k"][k] != hit for a, b in pairs)
               for k in (1, TOP_K) for label, hit in (("entered", 1), ("exited", 0))},
        }
    return result


def positive_evidence(catalog, qrels, extractor):
    ids = [(q, p) for q in sorted(qrels) if q.startswith("abt:") for p in sorted(qrels[q])]
    pairs = [offer_to_pair(catalog[q], catalog[p]) for q, p in ids]
    features = extractor.transform(pairs).matrix
    stats = {field: {"comparable_pairs": sum(math.isfinite(row[i]) for row in features)} for i, field in enumerate(FIELDS)}
    for field in ("title", "description", "brand"):
        present = [[bool(norm(pair_field(pair, field, side))) for pair in pairs] for side in ("left", "right")]
        both = [a and b for a, b in zip(*present, strict=True)]
        stats[field].update({"abt_text_present": sum(present[0]), "buy_text_present": sum(present[1]),
                             "both_text_present": sum(both)})
        if field in ("title", "description"):
            vec = extractor.vectorizers[field]
            if vec is None:
                raise ValueError(f"Missing pinned vectorizer for {field}")
            zeros = [(vec.transform([norm(pair_field(pair, field, side)) for pair in pairs]).getnnz(axis=1) == 0)
                     for side in ("left", "right")]
            stats[field].update({"abt_present_but_zero_vector": sum(bool(p and z) for p, z in zip(present[0], zeros[0], strict=True)),
                                 "buy_present_but_zero_vector": sum(bool(p and z) for p, z in zip(present[1], zeros[1], strict=True)),
                                 "both_text_at_least_one_zero_vector": sum(bool(p and (a or b)) for p, a, b in zip(both, *zeros, strict=True))})
    by_pair = {(q, p): {field: float(value) if math.isfinite(value) else None
                        for field, value in zip(FIELDS, values, strict=True)}
               for (q, p), values in zip(ids, features, strict=True)}
    return {"positive_pairs": len(ids), "fields": stats}, by_pair


def examples(rows, groups, features):
    def first(predicate):
        return next((row for row in rows if predicate(row)), None)

    def rank(row, method):
        return row["ranking"][method]["first_relevant_rank"]

    def example(row):
        if row is None:
            return None
        q = row["query"]
        pools = dict(zip(row["candidate_ids"], row["retrieval_scores"], strict=True))
        return {"query": q, "description_stratum": row["description_stratum"], "pool_size": len(pools),
                "partners": {p: {"retrieval_score": pools.get(p), "ranks": {m: row["ranking"][m]["partner_ranks"][p] for m in METHODS},
                                  "train_fitted_similarities": features[tuple(sorted((q, p)))]} for p in row["qrels"]}}

    selected = {
        "retrieval_miss": first(lambda r: rank(r, "tfidf") is None),
        "b10_outside_top_5": first(lambda r: (rank(r, "B10") or 0) > TOP_K),
        "b10_improved_vs_a8": first(lambda r: rank(r, "A8") is not None and rank(r, "B10") < rank(r, "A8")),
        "b10_worsened_vs_a8": first(lambda r: rank(r, "A8") is not None and rank(r, "B10") > rank(r, "A8")),
        "two_known_partners": first(lambda r: len(r["qrels"]) == 2 and r["candidate_recall_at_k"] == .5)
                               or first(lambda r: len(r["qrels"]) == 2),
        "web_success": first(lambda r: len(r["qrels"]) == 1 and rank(r, "B10") == rank(r, "renorm") == 1),
    }
    return {name: example(row) for name, row in selected.items()} | {"identical_buy_cards": groups[0] if groups else None}


def verify_saved(path: Path):
    """Recalculate headline metrics from IDs only, independently of the evaluator."""
    summary = json.loads((path / "summary.json").read_bytes())
    body = pinned_bytes(path / "per_query.jsonl", summary["per_query_sha256"])
    rows = [json.loads(line) for line in body.splitlines()]
    if len(rows) != summary["overall"]["queries"] or len({r["query"] for r in rows}) != len(rows):
        raise ValueError("Saved trace query count is inconsistent")
    slices = [(rows, summary["overall"])]
    slices += [([r for r in rows if r["source"] == source], a) for source, a in summary["by_source"].items()]
    slices += [([r for r in rows if r["description_stratum"] == stratum], a)
               for stratum, a in summary["by_description"].items()]
    slices += [([r for r in rows if r["source"] == source and r["description_stratum"] == stratum], a)
               for source, strata in summary.get("by_source_description", {}).items() for stratum, a in strata.items()]
    for subset, aggregate_ in slices:
        n = len(subset)
        if not n and aggregate_ == {"queries": 0, "retrieval": None, "methods": None}:
            continue
        hits = [len(set(row["qrels"]) & set(row["candidate_ids"])) for row in subset]
        if not n or n != aggregate_["queries"]:
            raise ValueError("Saved trace aggregate has wrong denominator")
        recalled = sum(Fraction(count, len(r["qrels"])) for count, r in zip(hits, subset, strict=True)) / n
        retrieval = aggregate_["retrieval"]
        hit_n = sum(h > 0 for h in hits)
        if (not math.isclose(float(recalled), retrieval["candidate_macro_recall_at_20"], abs_tol=1e-15, rel_tol=0)
                or hit_n / n != retrieval["candidate_hit_at_20"] or sum(hits) != retrieval["retrieved_qrels"]
                or sum(0 < h < len(r["qrels"]) for r, h in zip(subset, hits, strict=True)) != retrieval["partial_partners"]):
            raise ValueError("Independent retrieval metrics differ from the stored aggregate")
        for method, stats in aggregate_["methods"].items():
            ranks = [next((i for i, p in enumerate(row["ranking"][method]["offer_ids"][:TOP_K], 1)
                           if p in row["qrels"]), None) for row in subset]
            reciprocal = sum(Fraction(1, rank) for rank in ranks if rank is not None)
            if ((sum(rank == 1 for rank in ranks) / n, sum(rank is not None for rank in ranks) / n)
                    != (stats["hit_at_1"], stats["hit_at_5"])
                    or not math.isclose(float(reciprocal / n), stats["mrr_at_5"], abs_tol=1e-15, rel_tol=0)
                    or (hit_n and not math.isclose(float(reciprocal / hit_n), stats["conditional_mrr_at_5"], abs_tol=1e-15, rel_tol=0))):
                raise ValueError("Independent ranking metrics differ from the stored aggregate")
    return len(rows)


def run(out: Path):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Record the runner in a clean checkout before execution")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    catalog, qrels, groups, hashes = load_inputs()
    print(f"Verified pinned Abt-Buy inputs at {revision}. Evaluating {len(catalog)} queries.", flush=True)
    with no_fit():
        adaptive = load_adaptive_scorers()
        historical, corrected = load_logistic_scorer(), load_corrected_scorer()
    extractor = adaptive["A8"].extractor
    if any(adaptive[m].extractor is not extractor for m in ("A10", "B10")):
        raise ValueError("A8, A10 and B10 must share their pinned extractor")
    parity = A8ParityScorer(adaptive["A8"], historical)
    engines = {"fixed": SearchEngine(catalog, "fixed"), "renorm": SearchEngine(catalog, "renorm"),
               "adaptive-corrected": SearchEngine(catalog, "adaptive-corrected", pair_scorer=corrected),
               **{m: SearchEngine(catalog, "logistic", pair_scorer=s)
                  for m, s in (("A8", parity), ("A10", adaptive["A10"]), ("B10", adaptive["B10"]))}}
    rows = evaluate_catalog(catalog, qrels, engines, engines["fixed"].retriever)
    if parity.pairs_checked != sum(len(row["candidate_ids"]) for row in rows):
        raise ValueError("Exact A8/Frozen LR parity did not cover all candidate pairs")
    with no_fit():
        evidence, features = positive_evidence(catalog, qrels, extractor)
    descriptions = {s: [r for r in rows if r["description_stratum"] == s] for s in STRATA}
    directions = {s: [r for r in rows if r["source"] == s] for s in SOURCES.values()}
    trace = b"".join(json_bytes(row) for row in rows)
    summary = {"revision": revision, "protocol_sha256": digest(PROTOCOL.read_bytes()), "inputs_sha256": hashes,
               "adaptive_lr_sha256": BUNDLE_SHA256, "historical_bundle_sha256": _OFFICIAL_BUNDLE_SHA256,
               "historical_config_sha256": _OFFICIAL_CONFIG_SHA256,
               "environment": {"python": platform.python_version(), "os": platform.platform(),
                               "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas", "joblib")}},
               "reproduction_command": "python -B -X utf8 run_search_abt_buy.py --out results/abt_buy_external",
               "config": {"candidate_k": CANDIDATE_K, "top_k": TOP_K, "other_sources_only": True, "methods": METHODS},
               "a8_lr_exact_pairs_checked": parity.pairs_checked, "queries_without_qrels": 0,
               "overall": aggregate(rows), "by_source": {s: aggregate(group) for s, group in directions.items()},
               "by_description": {s: aggregate(group) for s, group in descriptions.items()},
               "by_source_description": {s: {col: aggregate([row for row in group if row["description_stratum"] == col])
                                              for col in STRATA} for s, group in directions.items()},
               "contrasts": paired_contrasts(rows),
               "contrasts_by_source": {s: paired_contrasts(group) for s, group in directions.items()},
               "positive_evidence": evidence, "per_query_sha256": digest(trace)}
    diagnostic = json_bytes(examples(rows, groups, features))
    summary["diagnostic_examples_sha256"] = digest(diagnostic)
    out.mkdir(parents=True)
    (out / "per_query.jsonl").write_bytes(trace)
    (out / "diagnostic_examples.json").write_bytes(diagnostic)
    (out / "summary.json").write_bytes(json_bytes(summary))
    print(f"Independently verified metrics from {verify_saved(out)} saved queries in {out}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--out", type=Path)
    args.add_argument("--verify", type=Path)
    options = parser.parse_args()
    if options.verify:
        print(f"Independently verified {verify_saved(options.verify)} queries.")
    else:
        run(options.out)
