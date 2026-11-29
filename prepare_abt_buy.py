"""Prepare the pinned Leipzig Abt-Buy release and verify a temporary SQLite import."""

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID
from zipfile import ZipFile

from catalog_import import FIELD_LENGTHS, MAX_CATALOG_OFFERS, ImportRecord, parse_catalog
from matching import norm
from user_catalog_store import CatalogStats, UserCatalogStore


DEFAULT_ARCHIVE = Path("data/external/task11/abt-buy/Abt-Buy.zip")
DEFAULT_OUTPUT = Path("data/processed/task11/abt-buy")
ARCHIVE_URL = "https://dbs.uni-leipzig.de/files/datasets/Abt-Buy.zip"
ARCHIVE_SHA256 = "b9ff2937d97371b7a00b0a97033213bfbdee24e8f1a0718a41ea8364472a8ff8"
SOURCES = {"abt": "Abt.com", "buy": "Buy.com"}
SOURCE_CODES = {name: code for code, name in SOURCES.items()}
SOURCE_COUNTS = {"abt": 1081, "buy": 1092}
GOLD_FILE = "abt_buy_perfectMapping.csv"
FILES = {
    "Abt.csv": ("cp1252", ("id", "name", "description", "price")),
    "Buy.csv": ("ascii", ("id", "name", "description", "manufacturer", "price")),
    GOLD_FILE: ("ascii", ("idAbt", "idBuy")),
}
PRICE = re.compile(r"\$(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)\.[0-9]{2}")


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def research_id(source: str, external_id: str) -> str:
    return f"{SOURCE_CODES[source]}:{external_id}"


def read_archive(archive_bytes: bytes) -> tuple[dict, dict]:
    if sha256(archive_bytes).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Abt-Buy archive SHA-256 differs from the pinned Leipzig release")
    tables, provenance = {}, {}
    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        if sorted(archive.namelist()) != sorted(FILES):
            raise ValueError("Unexpected members in the pinned Abt-Buy archive")
        for name, (encoding, columns) in FILES.items():
            data = archive.read(name)  # ZipFile verifies the member CRC on read.
            reader = csv.DictReader(io.StringIO(data.decode(encoding), newline=""), strict=True)
            if tuple(reader.fieldnames or ()) != columns:
                raise ValueError(f"Unexpected columns in {name}")
            rows = list(reader)
            if any(None in row or None in row.values() for row in rows):
                raise ValueError(f"Invalid row width in {name}")
            tables[name] = rows
            provenance[name] = {"sha256": sha256(data).hexdigest(), "bytes": len(data), "rows": len(rows),
                                "encoding_used": encoding, "columns": list(columns)}
    return tables, provenance


def canonical_source(rows: list[dict[str, str]], source: str) -> tuple[bytes, tuple[ImportRecord, ...], dict]:
    changes = dict.fromkeys(("manufacturer_unknown", "price_with_grouping", "unsupported_price"), 0)
    projected = []
    for row in sorted(rows, key=lambda item: item["id"]):
        brand = row.get("manufacturer", "") if source == SOURCES["buy"] else ""
        if norm(brand) == "unknown":
            changes["manufacturer_unknown"] += 1
            brand = ""
        raw_price = row["price"].strip()
        price = ""
        if raw_price:
            amount = raw_price[1:].replace(",", "")
            if PRICE.fullmatch(raw_price) and len(amount) <= FIELD_LENGTHS["price"]:
                price = amount
                changes["price_with_grouping"] += int("," in raw_price)
            else:
                changes["unsupported_price"] += 1
        projected.append({"external_id": row["id"], "title": row["name"], "description": row["description"],
                          "brand": brand, "source": source, "url": "", "price": price, "currency": "",
                          "attributes": {}})

    records = parse_catalog(json_bytes(projected), "json")
    ids = [record.external_id for record in records]
    if ids != [item["external_id"] for item in projected] or len(set(ids)) != len(ids):
        raise ValueError(f"Padded or duplicated original external ID in {source}")
    output = json_bytes([{**{field: getattr(record, field) for field in FIELD_LENGTHS},
                          "attributes": dict(record.technical_attributes)} for record in records])
    if parse_catalog(output, "json") != records:
        raise ValueError(f"Canonical serialization changed records from {source}")
    stats = {"offers": len(records), "missing": {
                 field: sum(not getattr(record, field) for record in records) for field in FIELD_LENGTHS},
             "max_characters": {field: max(len(getattr(record, field)) for record in records) for field in FIELD_LENGTHS},
             "transformations": changes | {"numeric_prices_preserved": sum(bool(r.price) for r in records)},
             "whitespace_normalizations": {field: sum(getattr(record, field) != raw[field]
                                                     for record, raw in zip(records, projected, strict=True))
                                            for field in ("title", "description", "brand")}}
    return output, records, stats


def build_qrels(gold: list[dict[str, str]], catalog: dict[str, ImportRecord]) -> dict[str, list[str]]:
    qrels = defaultdict(set)
    for pair in gold:
        left = research_id(SOURCES["abt"], pair["idAbt"])
        right = research_id(SOURCES["buy"], pair["idBuy"])
        if left not in catalog or right not in catalog:
            raise ValueError("Gold pair references a missing original ID")
        if left == right or catalog[left].source == catalog[right].source:
            raise ValueError("Gold pair does not join distinct sources")
        if right in qrels[left]:
            raise ValueError("Duplicate positive pair in Abt-Buy gold")
        qrels[left].add(right)
        qrels[right].add(left)
    return {query: sorted(partners) for query, partners in qrels.items()}


def duplicate_buy_cards(rows: list[dict[str, str]], qrels: dict[str, list[str]]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        card = tuple(row[field] for field in ("name", "description", "manufacturer", "price"))
        groups[card].append(research_id(SOURCES["buy"], row["id"]))
    return [{"buy_offer_ids": ids, "explicit_abt_partners": {offer_id: qrels.get(offer_id, []) for offer_id in ids}}
            for ids in sorted(sorted(group) for group in groups.values() if len(group) > 1)]


def qrels_stats(qrels: dict[str, list[str]], catalog: dict[str, ImportRecord]) -> dict:
    degree = Counter(len(qrels.get(query, [])) for query in catalog)
    by_source = {source: Counter(len(qrels.get(query, [])) for query, offer in catalog.items() if offer.source == source)
                 for source in SOURCES.values()}
    descriptions = {source: dict.fromkeys(("all", "some", "none"), 0) for source in SOURCES.values()}
    for query, partners in qrels.items():
        record = catalog[query]
        comparable = sum(bool(norm(record.description) and norm(catalog[partner].description)) for partner in partners)
        stratum = "all" if comparable == len(partners) else "some" if comparable else "none"
        descriptions[record.source][stratum] += 1
    directed = sum(map(len, qrels.values()))
    return {"positive_pairs": directed // 2, "directed_qrels": directed, "queries_with_qrels": len(qrels),
            "queries_without_qrels": degree.get(0, 0), "partner_count": dict(sorted(degree.items())),
            "partner_count_by_source": by_source, "description_strata_by_source": descriptions}


def prepare_tables(tables: dict) -> tuple[dict[str, bytes], dict]:
    files, sources = {}, {}
    catalog = {}
    for prefix, filename in (("abt", "Abt.csv"), ("buy", "Buy.csv")):
        files[f"{prefix}.json"], records, sources[prefix] = canonical_source(tables[filename], SOURCES[prefix])
        catalog.update({research_id(record.source, record.external_id): record for record in records})
    total = sum(s["offers"] for s in sources.values())
    if len(catalog) != total or total > MAX_CATALOG_OFFERS:
        raise ValueError("Abt-Buy research IDs collide or catalog limit is exceeded")
    qrels = build_qrels(tables[GOLD_FILE], catalog)
    duplicates = duplicate_buy_cards(tables["Buy.csv"], qrels)
    files.update({"qrels.json": json_bytes(qrels), "buy_duplicate_cards.json": json_bytes(duplicates),
                  "research_catalog.json": json_bytes({key: {"external_id": record.external_id,
                                                              "offer": asdict(record.to_offer(key))}
                                                       for key, record in catalog.items()})})
    metrics = {"offers_total": total, "sources": sources, "gold": qrels_stats(qrels, catalog),
               "buy_duplicate_cards": {"groups": len(duplicates), "rows": sum(len(g["buy_offer_ids"]) for g in duplicates)}}
    return files, metrics


def verify_sqlite(files: dict[str, bytes]) -> dict:
    # The database path is always generated here and never accepted from the caller.
    batches = [parse_catalog(files[f"{prefix}.json"], "json") for prefix in SOURCES]
    research = {(row["offer"]["source"], row["external_id"]): row["offer"]
                for row in json.loads(files["research_catalog.json"]).values()}
    if len(research) != sum(map(len, batches)):
        raise ValueError("The prepared files disagree on distinct source/external ID pairs")
    expected_stats = CatalogStats(len(research), 2, 0, sum(not offer["title"] for offer in research.values()), 2)
    with TemporaryDirectory(prefix="verify-abt-buy-") as scratch:
        path = Path(scratch) / "verify.sqlite3"
        store = UserCatalogStore(path)
        catalog_id = store.create_catalog("Abt-Buy").id
        revisions, repeats = [], []
        for batch in batches:
            plan = store.prepare_import(catalog_id, batch)
            if len(plan.added) != len(batch) or plan.updated or plan.duplicates:
                raise ValueError("The first SQLite import did not insert every offer")
            revisions.append(store.confirm_import(plan).revision)
        _, before, stats = store.read_snapshot(catalog_id)
        if stats != expected_stats or revisions != [1, 2]:
            raise ValueError("Initial SQLite revisions or statistics differ from prepared catalog")
        for batch in batches:
            plan = store.prepare_import(catalog_id, batch)
            if plan.added or plan.updated or plan.duplicates != len(batch) or store.confirm_import(plan) != stats:
                raise ValueError("Repeated SQLite import changed records or revision")
            repeats.append(plan.duplicates)
        if store.read_snapshot(catalog_id)[1] != before:
            raise ValueError("Repeated SQLite import changed the stored rows or UUIDs")

        reopened = UserCatalogStore(path)
        _, after, after_stats = reopened.read_snapshot(catalog_id)
        offers = reopened.list_offers(catalog_id)
        if after != before or after_stats != stats or len(offers) != len(research):
            raise ValueError("SQLite reopen changed the stored rows, UUIDs or statistics")
        for row in after:
            app_id = row.offer_id
            offer = asdict(offers[app_id])
            expected = research[(offer["source"], row.record.external_id)]
            if UUID(app_id).version != 4 or (offer | {"offer_id": expected["offer_id"]}) != expected:
                raise ValueError("Stored ProductOffer differs from its research projection")

    return {"first_import_revisions": revisions, "repeat_duplicate_counts": repeats,
            "revision_after_repeats": stats.revision, "stats_after_reopen": asdict(stats),
            "paired_product_offers_verified": len(research), "uuids_stable_in_database": True}


def prepare(archive_path: Path, output: Path) -> dict:
    archive_bytes = archive_path.read_bytes()
    tables, source_files = read_archive(archive_bytes)
    files, metrics = prepare_tables(tables)
    if (any(metrics["sources"][key]["offers"] != size for key, size in SOURCE_COUNTS.items())
            or metrics["gold"]["positive_pairs"] != 1097 or metrics["gold"]["partner_count"] != {1: 2152, 2: 21}
            or metrics["buy_duplicate_cards"] != {"groups": 5, "rows": 17}):
        raise ValueError("Abt-Buy aggregates differ from the audited Task 11.0 release")
    manifest = {"dataset": "Abt-Buy", "schema_version": 1,
                "archive": {"name": "Abt-Buy.zip", "url": ARCHIVE_URL, "sha256": ARCHIVE_SHA256,
                            "bytes": len(archive_bytes), "license": "CC BY 4.0"},
                "source_files": source_files, **metrics,
                "sqlite_verification": verify_sqlite(files),
                "artifacts": {name: {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
                              for name, data in files.items()}}
    files["manifest.json"] = json_bytes(manifest)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        target = output / name
        if target.exists() and target.read_bytes() != data:
            raise FileExistsError(f"Existing {target} differs from prepared bytes. Use a separate output directory.")
    for name, data in files.items():
        target = output / name
        if not target.exists():
            target.write_bytes(data)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = prepare(args.archive, args.out)
    print(f"Prepared {manifest['offers_total']} offers and {manifest['gold']['directed_qrels']} directed qrels in {args.out}")


if __name__ == "__main__":
    main()
