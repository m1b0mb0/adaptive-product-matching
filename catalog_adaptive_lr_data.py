"""Audit the official WDC inputs for the Catalog-Adaptive LR development study."""
import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from audit_wdc import SIDES, _read_lines, summary
from prepare_validation import SOURCE_URL, metadata_index, overlap
from product_catalog import _add_offer, _wdc_offer
from run_known_methods import TRAIN_PATH as SMALL
from run_search_validation import VALIDATION as SEEN
from wdc_qrels import build_wdc_qrels


ROOT = Path("data/external")
TRAIN_ZIP = ROOT / "80pair.zip"
DEV_ZIP = ROOT / "task12/val_pair.zip"
TRAIN_MEMBER = "wdcproducts80cc20rnd000un_train_medium.json.gz"
DEV_INNER = "80pair_addvalid.zip"
DEV_NAMES = tuple(f"wdcproducts80cc20rnd{p}un_valid_{size}.json.gz"
                  for p in ("050", "100") for size in ("small", "medium", "large"))
REFERENCE = Path("docs/search_system/catalog_adaptive_lr_inputs.json")
TRAIN_ZIP_SHA = "b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a"
MEDIUM_SHA = "b02249e1843957ebe7f25022a086a6614974eeb310f8428a1c79f957e98c8c22"


def digest(raw):
    return sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return raw


def zip_members(raw, names):
    with ZipFile(BytesIO(raw)) as archive:
        if len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Archive contains duplicate member names")
        return {name: archive.read(name) for name in names}


def annotated(raw, location):
    return _read_lines(gzip.decompress(raw).decode("utf-8").splitlines(), location)


def catalog_and_qrels(rows):
    catalog = {}
    for row in rows:
        for side in SIDES:
            _add_offer(catalog, _wdc_offer(row, side, "Catalog-Adaptive WDC"), "Catalog-Adaptive WDC")
    return catalog, build_wdc_qrels(rows, catalog)


def cohort(rows, forbidden):
    return [p for p in rows if all(str(p[f"cluster_id_{side}"]) not in forbidden for side in SIDES)]


def require_disjoint(candidate, references):
    result = {name: overlap(candidate, ref) for name, ref in references.items()}
    for name, counts in result.items():
        if any(counts[k] for k in ("offer_ids", "cluster_ids", "canonical_pairs", "text_signatures")):
            raise ValueError(f"Development overlaps {name}: {counts}")
    return result


def audit():
    frozen = json.loads(Path("docs/final_method/frozen_configuration.json").read_bytes())
    past = json.loads(Path("docs/validation_data_audit.json").read_bytes())
    past_archive = past["archive_manifest"]
    data = verified_bytes(TRAIN_ZIP, TRAIN_ZIP_SHA)
    medium_raw = zip_members(data, (TRAIN_MEMBER,))[TRAIN_MEMBER]
    if digest(medium_raw) != MEDIUM_SHA:
        raise ValueError("Medium TRAIN differs from the Task 12.0 audit")
    medium = annotated(medium_raw, TRAIN_MEMBER)
    small_sha = frozen["provenance"]["train_sha256"]
    seen_sha = past["configuration"]["validation_sha256"]
    small = annotated(verified_bytes(SMALL, small_sha), SMALL)
    seen = annotated(verified_bytes(SEEN, seen_sha), SEEN)
    references = {"medium_train": metadata_index(medium), "small_train": metadata_index(small),
                  "seen_validation": metadata_index(seen)}
    train_stats = summary(medium)
    catalog_and_qrels(medium)
    if (train_stats["pairs"], train_stats["labels"], train_stats["unique_offers"], train_stats["unique_clusters"],
            train_stats["hard_negative_counts"]) != (6000, {"0": 4500, "1": 1500}, 1500, 500, {"true": 3000, "false": 1500}):
        raise ValueError("Unexpected official medium TRAIN counts")
    forbidden = set().union(*(r.cluster_ids for r in references.values()))

    official = verified_bytes(DEV_ZIP, past_archive["sha256"])
    inner_raw = zip_members(official, (DEV_INNER,))[DEV_INNER]
    known_inner = next(m["sha256"] for m in past_archive["members"] if m["name"] == DEV_INNER)
    if digest(inner_raw) != known_inner:
        raise ValueError("Nested additional validation ZIP differs from archived manifest")
    members = zip_members(inner_raw, DEV_NAMES)
    member_hashes = {n: digest(raw) for n, raw in members.items()}
    if member_hashes != {m["name"]: m["sha256"] for m in past_archive["selected_nested_members"]}:
        raise ValueError("Additional validation members differ from archived manifest")

    records, indices, details = {}, {}, {}
    for name, raw in members.items():
        records[name] = annotated(raw, name)
        catalog_and_qrels(records[name])
        indices[name] = metadata_index(records[name])
        stats = summary(records[name])
        details[name] = {"sha256": member_hashes[name], "jsonl_sha256": digest(gzip.decompress(raw)),
                         "pairs": stats["pairs"], "labels": stats["labels"], "offers": stats["unique_offers"],
                         "clusters": stats["unique_clusters"], "cluster_overlap": len(indices[name].cluster_ids & forbidden),
                         "overlap": {k: overlap(indices[name], v) for k, v in references.items()}}
    # Prefer a verified complete 100%-unseen cohort. Otherwise use the unseen
    # portion of the documented 50% medium file, chosen before any model scores.
    full = [n for size in ("medium", "small", "large") for n in DEV_NAMES
            if n.endswith(f"100un_valid_{size}.json.gz") and not details[n]["cluster_overlap"]]
    selected = full[0] if full else "wdcproducts80cc20rnd050un_valid_medium.json.gz"
    dev = cohort(records[selected], forbidden)
    disjoint = require_disjoint(metadata_index(dev), references)
    dev_catalog, qrels = catalog_and_qrels(dev)
    eligible = sum(bool(judgments) for judgments in qrels.values())
    clusters = {str(p[f"id_{s}"]): str(p[f"cluster_id_{s}"]) for p in dev for s in SIDES}
    expected_clusters = 500 if full else 250
    if len(set(clusters.values())) != expected_clusters or eligible != 2 * expected_clusters or any(
        len(judgments) != 1 for judgments in qrels.values()
    ):
        raise ValueError("Audited development does not match the official two-offer unseen cohort structure")
    # The historical metadata audit covered the full additional small member.
    # If the same raw offers and clusters occur here it also covers our subset.
    audited_name = past["configuration"]["candidate_member"]
    same_offers = indices[selected].offer_ids == indices[audited_name].offer_ids
    same_clusters = indices[selected].cluster_ids == indices[audited_name].cluster_ids
    same_text = indices[selected].text_signatures == indices[audited_name].text_signatures
    audited_test_overlap = past["overlaps"]["unseen_validation__test_metadata_only"]
    audited_coverage = same_offers and same_clusters and same_text and not any(
        audited_test_overlap[k] for k in ("offer_ids", "cluster_ids", "text_signatures", "title_signatures"))
    dev_stats = summary(dev)
    canonical = lambda row: tuple(sorted(str(row[f"id_{s}"]) for s in SIDES))
    medium_pair_ids = {canonical(p) for p in medium}
    result = {
        "source": {"additional_url": SOURCE_URL, "train_archive": TRAIN_ZIP.as_posix(), "train_archive_sha256": TRAIN_ZIP_SHA,
                   "train_member": TRAIN_MEMBER, "train_sha256": MEDIUM_SHA, "small_sha256": small_sha, "seen_sha256": seen_sha,
                   "additional_archive": DEV_ZIP.as_posix(), "additional_archive_sha256": past_archive["sha256"],
                   "nested_zip": DEV_INNER, "nested_sha256": known_inner},
        "medium_train": train_stats, "medium_vs_small": overlap(references["medium_train"], references["small_train"]),
        "medium_vs_small_pairs_by_label": dict(Counter(str(p["label"]) for p in small if canonical(p) in medium_pair_ids)),
        "medium_vs_seen": overlap(references["medium_train"], references["seen_validation"]),
        "available_additional": details, "selected_member": selected, "selected_full_unseen_file": bool(full),
        "dev_rows_sha256": digest(encoded(dev)), "qrels_sha256": digest(encoded({q: sorted(r) for q, r in qrels.items()})),
        "dev_cluster_map_sha256": digest(encoded(clusters)),
        "dev_selected": dev_stats, "dev_catalog": len(dev_catalog), "eligible_queries": eligible,
        "known_partners_histogram": dict(sorted(Counter(len(v) for v in qrels.values()).items())),
        "directed_qrels": sum(map(len, qrels.values())), "dev_overlap": disjoint,
        "historical_test_metadata": {"same_offers": same_offers, "same_clusters": same_clusters, "same_text": same_text,
                                     "validated_subset": audited_coverage, "reference": "docs/validation_data_audit.json"},
    }
    return medium, dev_catalog, qrels, clusters, result


def load_verified_inputs():
    medium, dev, qrels, clusters, manifest = audit()
    if encoded(manifest) != encoded(json.loads(REFERENCE.read_bytes())):
        raise ValueError("Data or cohort differs from the precommitted protocol")
    return medium, dev, qrels, clusters, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    _, _, _, _, manifest = audit()
    args.out.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"Audited {manifest['eligible_queries']} eligible unseen queries: {manifest['selected_member']}")
