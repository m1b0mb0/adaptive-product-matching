"""Evaluate the pinned Task 12.1 models on original Leipzig Amazon-Google."""
import argparse
import json
import platform
import subprocess
from copy import copy
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from unittest.mock import patch

from adaptive_lr import FEATURE_NAMES, design_matrix
from adaptive_lr_runtime import BUNDLE, BUNDLE_SHA256, load_adaptive_scorers
from catalog_adaptive_lr_data import digest, encoded, verified_bytes
from final_evaluation import no_fit
from matching import FIELDS, evidence_scores, identifiers, norm
from prepare_abt_buy import json_bytes
from prepare_amazon_google import ARCHIVE, EXPECTED, OUTPUT
from product_catalog import ProductOffer, offer_to_pair
from run_adaptive_lr import describe
from run_catalog_adaptive_lr import (
    CA_SCHEMA, CONTRASTS, DIAGNOSTIC, METHODS, TOP_K, catalog_extractor, evaluate, load_study_bundles, snapshot,
    verify_trace,
)
from run_known_methods import _representation_metadata
from run_search_abt_buy import aggregate


DOCS = Path("docs/search_system")
PROTOCOL = DOCS / "catalog_adaptive_lr_external_protocol.md"
INPUTS = DOCS / "amazon_google_inputs.json"
DEVELOPMENT = DOCS / "catalog_adaptive_lr_development_summary.json"
STUDY_MODELS = Path("results/wdc_catalog_adaptive_lr")
BUNDLES = {"catalog_lr.joblib": "c5220e08bb8f80ce6d0acf73523b79125840102585ec00ec06cc069c6ff885b1",
           "medium_b10.joblib": "2f7bbe9dfcdefe4e89308feebdbc2a200fa6e931c80d56fbd21871ca116be04a"}
PAIRED = (*CONTRASTS, ("CA-B10", "tfidf"), ("CA-A10", DIAGNOSTIC))
STRATA = ("all", "some", "none")
PROVENANCE = "04f38f800b8c55779d3ee86183d3b9fdcc9c593d"


def inputs():
    reference = INPUTS.read_bytes()
    manifest = json.loads(reference)
    if reference != (OUTPUT / "manifest.json").read_bytes():
        raise ValueError("Amazon-Google manifest differs from the preregistered inputs")
    verified_bytes(ARCHIVE, EXPECTED)
    files = {n: verified_bytes(OUTPUT / n, a["sha256"]) for n, a in manifest["artifacts"].items()}
    catalog = {k: ProductOffer(**v) for k, v in json.loads(files["research_catalog.json"]).items()}
    qrels = {k: frozenset(v) for k, v in json.loads(files["qrels.json"]).items()}
    if (len(catalog), len(qrels), sum(map(len, qrels.values()))) != (4589, 2404, 2600) or any(
        not p or k not in catalog or any(v not in catalog or k not in qrels.get(v, ()) or
                                       catalog[k].source == catalog[v].source for v in p)
        for k, p in qrels.items()
    ):
        raise ValueError("Unexpected Amazon-Google catalog or qrels")
    return catalog, qrels, manifest


def load_models():
    receipt = json.loads(DEVELOPMENT.read_bytes())
    packages = receipt["environment"]["packages"]
    if (receipt["bundles"] != BUNDLES or not receipt["eligible_for_external"]
            or receipt["historic_bundle_sha256"] != BUNDLE_SHA256
            or platform.python_version() != receipt["environment"]["python"]
            or any(version(n) != v for n, v in packages.items())):
        raise ValueError("Model hashes or runtime differ from Task 12.1")
    with no_fit():
        medium, ca = load_study_bundles(STUDY_MODELS, BUNDLES)
        historical = load_adaptive_scorers()
    for method, model in {"Medium-B10": medium["model"], **ca["models"]}.items():
        if (model.get_params() != receipt["training"]["estimator_params"]
                or describe(model, CA_SCHEMA.get(method, "B10")) != receipt["training"]["models"][method]):
            raise ValueError(f"Fitted parameters differ: {method}")
    if _representation_metadata(medium["extractor"], [])["vectorizers"] != receipt["training"]["training_vectorizers"]["clean_shared"]:
        raise ValueError("Medium vectorizers differ from Task 12.1")
    return medium, ca, historical, packages


class CachedRows:
    """Look up unchanged sparse TF-IDF rows for normalized catalog texts."""
    def __init__(self, vectorizer, texts):
        values = sorted(set(texts))
        self.positions = {text: i for i, text in enumerate(values)}
        self.rows = vectorizer.transform(values)

    def transform(self, texts):
        return self.rows[[self.positions[t] for t in texts]]


def cached_extractor(extractor, catalog, check_pairs):
    clone = copy(extractor)
    clone.vectorizers = {field: CachedRows(vec, (norm(getattr(o, field)) for o in catalog.values())) if vec else None
                         for field, vec in extractor.vectorizers.items()}
    np.testing.assert_array_equal(clone.transform(check_pairs).matrix, extractor.transform(check_pairs).matrix)
    return clone


def stratum(query, partners, field):
    n = sum(bool(norm(getattr(query, field)) and norm(getattr(p, field))) for p in partners)
    return "all" if n == len(partners) else "some" if n else "none"


def traces(result, catalog, qrels):
    rows = []
    for q, record in result["per_query"].items():
        partners = [catalog[p] for p in sorted(qrels[q])]
        if any(catalog[c].source == catalog[q].source for c in record["candidate_ids"]):
            raise ValueError("Same-source candidate in the external pool")
        for ranking in record["ranking"].values():
            positions = {k: i for i, k in enumerate(ranking["offer_ids"], 1)}
            ranking["partner_ranks"] = {p.offer_id: positions.get(p.offer_id) for p in partners}
        rows.append({"query": q, "qrels": [p.offer_id for p in partners], "source": catalog[q].source, **record,
                     **{f"{f}_stratum": stratum(catalog[q], partners, f) for f in ("description", "brand")}})
    return rows


def contrasts(rows):
    answer = {}
    for left, right in PAIRED:
        pairs = [(r["ranking"][left], r["ranking"][right]) for r in rows]
        ranks = [(a["first_relevant_rank"], b["first_relevant_rank"]) for a, b in pairs
                 if a["first_relevant_rank"] is not None and b["first_relevant_rank"] is not None]
        answer[f"{left} vs {right}"] = {
            "delta_hit_at_1": mean(a["hit_at_k"][1] - b["hit_at_k"][1] for a, b in pairs),
            "delta_hit_at_5": mean(a["hit_at_k"][5] - b["hit_at_k"][5] for a, b in pairs),
            "delta_mrr_at_5": mean(a["mrr_at_k"] - b["mrr_at_k"] for a, b in pairs),
            "comparison_queries": len(ranks), "improved": sum(a < b for a, b in ranks),
            "unchanged": sum(a == b for a, b in ranks), "worsened": sum(a > b for a, b in ranks),
            **{f"top_{k}_{verb}": sum(a["hit_at_k"][k] == hit and b["hit_at_k"][k] != hit for a, b in pairs)
               for k in (1, TOP_K) for verb, hit in (("entered", 1), ("exited", 0))},
        }
    return answer


def availability(catalog, pairs, extractors):
    result = {}
    raw = {}
    for field in ("title", "description", "brand", "identifier"):
        fn = (lambda o: bool(identifiers(o.title))) if field == "identifier" else (lambda o: bool(norm(getattr(o, field))))
        values = [(fn(catalog[p["id_left"]]), fn(catalog[p["id_right"]])) for p in pairs]
        raw[field] = {"amazon": sum(a for a, _ in values), "google": sum(b for _, b in values),
                      "both": sum(a and b for a, b in values)}
    for name, ext in extractors.items():
        matrix = ext.transform(pairs).matrix
        result[name] = {f: {"comparable": int(np.isfinite(col).sum()), "zero_similarity": int((col == 0).sum()),
                            "unavailable": int(np.isnan(col).sum())}
                        for f, col in zip(FIELDS, matrix.T, strict=True)}
        for field in ("title", "description"):
            vec = ext.vectorizers[field]
            for side, source in (("left", "amazon"), ("right", "google")):
                texts = [norm(p[f"{field}_{side}"]) for p in pairs]
                zeros = vec.transform(texts).getnnz(axis=1) == 0
                result[name][field][f"{source}_nonempty_zero"] = int(sum(z and bool(t) for z, t in zip(zeros, texts, strict=True)))
    return {"positive_pairs": len(pairs), "raw": raw, "representations": result}


def diagnostics(rows, catalog, extractors, fitted):
    used, chosen = set(), {}
    categories = (("better_historical", "CA-B10", "Historical-B10"),
                  ("worse_historical", "Historical-B10", "CA-B10"),
                  ("better_medium", "CA-B10", "Medium-B10"),
                  ("worse_renorm", "renorm", "CA-B10"),
                  ("retrieval_miss", None, None), ("missing", None, None))
    for name, better, worse in categories:
        matches = []
        for row in rows:
            q, rel, ranks = row["query"], row["qrels"], row["ranking"]
            unknown = None
            if better:
                a, b = (ranks[m]["first_relevant_rank"] for m in (better, worse))
                if a is None or a >= b:
                    continue
                high, low = (ranks[m]["offer_ids"] for m in (better, worse))
                gold = high[a - 1]
                before = [k for k in low[:low.index(gold)] if k not in rel]
                unknown = next((k for k in before if high.index(k) > high.index(gold)), before[0] if before else None)
            elif name == "retrieval_miss":
                if ranks["tfidf"]["first_relevant_rank"] is not None:
                    continue
                gold = rel[0]
            else:
                gold = next((p for p in rel if any(not norm(getattr(catalog[k], f))
                            for k in (q, p) for f in ("description", "brand"))), None)
                if gold is None:
                    continue
            matches.append((row, gold, unknown))
        if not matches:
            chosen[name] = None
            continue
        row, gold, unknown = next((v for v in matches if v[0]["query"] not in used), matches[0])
        q = row["query"]
        used.add(q)
        values = {}
        for k in (gold, unknown) if unknown else (gold,):
            pair = [offer_to_pair(catalog[q], catalog[k])]
            arrays = {n: ext.transform(pair).matrix for n, ext in extractors.items()}
            logits = {}
            for m, (rep, schema, model) in fitted.items():
                terms = (design_matrix(arrays[rep], schema)[0] * model.coef_[0]).tolist()
                logits[m] = {"intercept": float(model.intercept_[0]), "terms": dict(zip(FEATURE_NAMES[schema], terms, strict=True)),
                             "logit": sum(terms) + float(model.intercept_[0])}
            values[k] = {
                "title": catalog[k].title, "ranks": {m: (r["offer_ids"].index(k) + 1 if k in r["offer_ids"] else None)
                                                    for m, r in row["ranking"].items()},
                "features": {n: [float(v) if np.isfinite(v) else None for v in x[0]] for n, x in arrays.items()},
                "renormalization": float(evidence_scores(arrays["catalog"], "renorm")[0]), "logits": logits,
            }
        chosen[name] = {"query": q, "query_title": catalog[q].title, "matches": len(matches),
                        "known_partner": gold, "unknown_competitor": unknown, "pairs": values}
    return chosen


def groups(rows):
    return {"overall": rows, **{f"{field}/{key}": [r for r in rows if r[field] == key]
            for field, keys in (("source", ("Amazon.com", "Google Products")), ("description_stratum", STRATA),
                                ("brand_stratum", STRATA)) for key in keys}}


def verify(out, qrels):
    summary = json.loads((out / "summary.json").read_bytes())
    raw = verified_bytes(out / "per_query.jsonl", summary["per_query_sha256"])
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != len(qrels) or {row["query"] for row in rows} != qrels.keys():
        raise ValueError("Incorrect external query cohort")
    for key, subset in groups(rows).items():
        result = summary["cohorts"][key]
        if not subset:
            if result["queries"] != 0:
                raise ValueError("Empty stratum has nonzero denominator")
            continue
        scores, r = result["methods"], result["retrieval"]
        reshape = {"queries": result["queries"], "queries_with_partner_in_pool": r["queries_with_partner_in_pool"],
                   "retrieved_directed_qrels": r["retrieved_qrels"],
                   "methods": {m: v | {"candidate_recall_at_20": r["candidate_macro_recall_at_20"],
                                       "candidate_hit_at_20": r["candidate_hit_at_20"]} for m, v in scores.items()}}
        verify_trace(b"".join(json_bytes(row) for row in subset), reshape, {row["query"]: qrels[row["query"]] for row in subset})
    verified_bytes(out / "examples.json", summary["examples_sha256"])
    return len(rows)


def run(out):
    if out.exists() or subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Use a clean research revision and a new output directory")
    if subprocess.run(["git", "merge-base", "--is-ancestor", PROVENANCE, "HEAD"]).returncode:
        raise ValueError("Preregister the external protocol before its first run")
    protocol = subprocess.check_output(["git", "show", f"{PROVENANCE}:{PROTOCOL.as_posix()}"])
    if protocol != PROTOCOL.read_bytes():
        raise ValueError("External protocol was changed after registration")
    if subprocess.check_output(["git", "show", f"{PROVENANCE}:{INPUTS.as_posix()}"]) != INPUTS.read_bytes():
        raise ValueError("External input manifest was changed after registration")
    catalog, qrels, manifest = inputs()
    medium, ca, hist, packages = load_models()
    models = {"Medium-B10": medium["model"], **ca["models"], **{f"Historical-{k}": hist[k].model for k in ("A8", "B10")}}
    before = snapshot(models)
    pairs = [offer_to_pair(catalog[k], catalog[p]) for k in sorted(qrels) if k.startswith("amazon:")
             for p in sorted(qrels[k])]
    sample = pairs[::max(1, len(pairs) // 32)]
    print(f"Verified {len(catalog)} offers, {len(qrels)} queries and seven fitted estimators.", flush=True)

    def reuse(ext):
        return cached_extractor(ext, catalog, sample)

    def refuse(*args, **kwargs):
        raise RuntimeError("Supervised fit is forbidden in the external study")

    with patch.object(LogisticRegression, "fit", refuse):
        result = evaluate(catalog, qrels, medium, ca, hist, queries=sorted(qrels), diagnostic=True,
                          other_sources_only=True, prepare_extractor=reuse)
        cat = catalog_extractor(catalog)
    rows = traces(result, catalog, qrels)
    extractors = {"catalog": cat, "medium": medium["extractor"], "historical": hist["A8"].extractor}
    fitted = {"CA-B10": ("catalog", "B10", ca["models"]["CA-B10"]), "Medium-B10": ("medium", "B10", medium["model"]),
              "Historical-B10": ("historical", "B10", hist["B10"].model)}
    with no_fit():
        profiles = availability(catalog, pairs, extractors)
        examples = diagnostics(rows, catalog, extractors, fitted)
    if before != snapshot(models):
        raise ValueError("External evaluation changed fitted estimators")
    for name, checksum in BUNDLES.items():
        verified_bytes(STUDY_MODELS / name, checksum)
    verified_bytes(BUNDLE, BUNDLE_SHA256)
    trace = b"".join(json_bytes(r) for r in rows)
    example_bytes = json_bytes(examples)
    strata = {key: aggregate(subset) for key, subset in groups(rows).items()}
    scores = strata["overall"]["methods"]
    n = len(rows)
    gates = {}
    for m in ("Historical-B10", "Medium-B10"):
        diff = Fraction(scores["CA-B10"]["mrr_at_5"]).limit_denominator(60*n) - Fraction(scores[m]["mrr_at_5"]).limit_denominator(60*n)
        gates[m] = {"delta": float(diff), "minimum": .005, "passed": diff >= Fraction(1, 200)}
    summary = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "protocol_sha256": digest(protocol), "inputs_sha256": digest(INPUTS.read_bytes()),
        "preparation_command": "python -B -X utf8 prepare_amazon_google.py",
        "reproduction_command": "python -B -X utf8 run_catalog_adaptive_lr_external.py --out results/amazon_google_external",
        "environment": {"python": platform.python_version(), "os": platform.platform(), "packages": packages, "blas_threads": 1},
        "models_sha256": BUNDLES | {"adaptive_lr.joblib": BUNDLE_SHA256},
        "config": {"candidate_k": 20, "top_k": TOP_K, "other_sources_only": True, "methods": METHODS,
                   "diagnostic": DIAGNOSTIC}, "catalog_size": len(catalog), "gold": manifest["gold"],
        "cohorts": strata, "paired_contrasts": contrasts(rows), "availability": profiles, "criteria": gates,
        "per_query_sha256": digest(trace), "examples_sha256": digest(example_bytes),
        "pools_sha256": digest(encoded([(r["query"], r["candidate_ids"], r["retrieval_scores"]) for r in rows])),
    }
    out.mkdir(parents=True)
    (out / "per_query.jsonl").write_bytes(trace)
    (out / "examples.json").write_bytes(example_bytes)
    (out / "summary.json").write_bytes((json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    print(f"Independently verified {verify(out, qrels)} queries.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.verify:
            print(f"Independently verified {verify(args.verify, inputs()[1])} queries.")
        else:
            run(args.out)
