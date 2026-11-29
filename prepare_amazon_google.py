"""Prepare the pinned Leipzig Amazon-Google release and audit prior catalogs."""
import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from catalog_adaptive_lr_data import catalog_and_qrels, digest, load_verified_inputs
from catalog_import import FIELD_LENGTHS, MAX_IMPORT_RECORDS, parse_catalog
from matching import identifiers, norm
from prepare_abt_buy import json_bytes
from product_catalog import ProductOffer, load_wdc_catalog
from run_known_methods import TRAIN_PATH
from run_search_abt_buy import load_inputs as abt_inputs
from run_search_validation import VALIDATION


ARCHIVE = Path("data/external/task12/amazon-google/Amazon-GoogleProducts.zip")
EXPECTED = "fcd72e223d51ce5b0d6b1d68034a438ba95cf2940431e209a57910b067cc4811"
OUTPUT = Path("data/processed/task12/amazon-google")
SOURCE_URL = "https://dbs.uni-leipzig.de/files/datasets/Amazon-GoogleProducts.zip"
SOURCES = {"Amazon.csv": ("amazon", "Amazon.com", "title", 1363),
           "GoogleProducts.csv": ("google", "Google Products", "name", 3226)}
GOLD = "Amzon_GoogleProducts_perfectMapping.csv"
UNKNOWN = {"unknown", "n/a", "na", "none", "null"}


def read(path=ARCHIVE):
    raw = path.read_bytes()
    if digest(raw) != EXPECTED:
        raise ValueError("Unexpected Leipzig archive checksum")
    records, members = {}, {}
    with ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist()) != sorted([*SOURCES, GOLD]):
            raise ValueError("Unexpected archive members")
        for entry in z.infolist():
            b = z.read(entry)
            enc = "ascii" if entry.filename == GOLD else "cp1252"
            r = csv.DictReader(io.StringIO(b.decode(enc), newline=""), strict=True)
            expected = ("idAmazon", "idGoogleBase") if entry.filename == GOLD else (
                "id", SOURCES[entry.filename][2], "description", "manufacturer", "price")
            if tuple(r.fieldnames or ()) != expected:
                raise ValueError("Unexpected column schema")
            rows = list(r)
            if any(None in x or None in x.values() for x in rows):
                raise ValueError("Invalid CSV row width")
            records[entry.filename] = rows
            members[entry.filename] = {"bytes": len(b), "sha256": digest(b), "rows": len(rows), "encoding": enc,
                                       "columns": r.fieldnames, "zip_timestamp": entry.date_time}
    return records, members


def brand(raw):
    return "" if norm(raw) in UNKNOWN else raw.strip()


def price_fields(raw):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(?: (gbp))?", raw.strip())
    if not match:
        raise ValueError(f"Unexpected price syntax in pinned Leipzig release: {raw!r}")
    amount, currency = match.groups()
    return {"price": amount, "currency": (currency or "").upper()}


def catalog(tables):
    catalog, profiles = {}, {}
    for filename, (code, source, title_field, expected) in SOURCES.items():
        rows = tables[filename]
        ids = {r["id"] for r in rows}
        if len(ids) != len(rows) or len(rows) != expected or any(i.strip() != i or not i for i in ids):
            raise ValueError(f"Invalid or duplicate ID in {filename}")
        cards = Counter(tuple(r[f] for f in (title_field, "description", "manufacturer", "price")) for r in rows)
        texts = Counter(tuple(norm(r[f]) for f in (title_field, "description", "manufacturer")) for r in rows)
        items = [{"external_id": r["id"], "source": source, "title": r[title_field].strip(),
                  "description": r["description"].strip(), "brand": brand(r["manufacturer"]), "price": r["price"].strip()}
                 for r in rows]
        prices = Counter("blank" if not p else "decimal" if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", p)
                         else "dollar" if re.fullmatch(r"\$[0-9,.]+", p) else "other" for p in (v["price"] for v in items))
        profiles[source] = {"rows": len(items), "missing": {f: sum(not item[f] for item in items) for f in items[0]},
                            "raw_missing_manufacturer": sum(not norm(r["manufacturer"]) for r in rows),
                            "manufacturer_placeholders": Counter(norm(r["manufacturer"]) for r in rows if norm(r["manufacturer"]) in UNKNOWN),
                            "max_lengths": {f: max(len(item[f]) for item in items) for f in items[0]},
                            "over_limits": {f: sum(len(item[f]) > FIELD_LENGTHS[f] for item in items) for f in items[0]},
                            "price_formats": prices, "price_other_examples": sorted({v["price"] for v in items
                                if v["price"] and not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\$[0-9,.]+)", v["price"])})[:12],
                            "duplicate_card_groups": sum(n > 1 for n in cards.values()),
                            "duplicate_card_offers": sum(n for n in cards.values() if n > 1),
                            "duplicate_normalized_text_groups": sum(n > 1 for n in texts.values()),
                            "duplicate_normalized_text_offers": sum(n for n in texts.values() if n > 1)}
        for item in items:
            key = f"{code}:{item['external_id']}"
            price = price_fields(item["price"])
            catalog[key] = ProductOffer(key, item["title"], description=item["description"], brand=item["brand"], source=source,
                                        attributes={"price": price["price"], "priceCurrency": price["currency"]})
    return catalog, profiles


def qrels(tables, offers):
    edges = Counter((f"amazon:{r['idAmazon']}", f"google:{r['idGoogleBase']}") for r in tables[GOLD])
    if any(count != 1 for count in edges.values()):
        raise ValueError("Duplicate Leipzig gold edge")
    q = defaultdict(set)
    for a, b in edges:
        if a not in offers or b not in offers or a == b or offers[a].source == offers[b].source:
            raise ValueError("Invalid gold endpoint or source")
        q[a].add(b)
        q[b].add(a)
    if not all(a in q[b] for a, partners in q.items() for b in partners):
        raise ValueError("Asymmetric Leipzig judgments")
    return {k: sorted(v) for k, v in q.items()}, {
            "rows": sum(edges.values()), "unique_pairs": len(edges), "duplicate_rows": sum(edges.values()) - len(edges),
            "queries": len(q), "without_qrels": len(offers) - len(q), "directed_qrels": sum(map(len, q.values())),
            "partners": Counter(len(q.get(k, ())) for k in offers),
            "by_source": {s: Counter(len(q.get(k, ())) for k, o in offers.items() if o.source == s)
                          for s in ("Amazon.com", "Google Products")}}


def signatures(offers):
    slots = {f: defaultdict(set) for f in ("title", "full", "identifier", "brand_identifier", "title_brand")}
    for k, o in offers.items():
        t, d, b = norm(o.title), norm(o.description), norm(o.brand)
        if t:
            slots["title"][t].add(k)
        if t or d or b:
            slots["full"][t, d, b].add(k)
        if t and b:
            slots["title_brand"][t, b].add(k)
        for m in identifiers(o.title):
            slots["identifier"][m].add(k)
            if b:
                slots["brand_identifier"][b, m].add(k)
    return slots


def overlaps(left, right):
    a, b = signatures(left), signatures(right)
    results = {}
    for f in a:
        common = sorted(a[f].keys() & b[f].keys())
        rows = [{"signature": sig, "amazon_google_offers": [left[k].title for k in sorted(a[f][sig])],
                 "reference_offers": [right[k].title for k in sorted(b[f][sig])]} for sig in common]
        results[f] = {"shared": len(common), "examples": rows}
    return results


def import_files(offers):
    files = {}
    for _, (code, source, _, _) in SOURCES.items():
        items = [{"external_id": k.split(":", 1)[1], "title": o.title,
                  "description": o.description[:FIELD_LENGTHS["description"]], "brand": o.brand, "source": o.source,
                  "price": o.attributes["price"], "currency": o.attributes["priceCurrency"]}
                 for k, o in sorted(offers.items()) if o.source == source]
        for i, start in enumerate(range(0, len(items), MAX_IMPORT_RECORDS), 1):
            batch = items[start:start + MAX_IMPORT_RECORDS]
            raw = json_bytes(batch)
            loaded = parse_catalog(raw, "json")
            if len(loaded) != len(batch):
                raise ValueError("Importer changed offer count")
            for row, record in zip(batch, loaded, strict=True):
                if any(getattr(record, f) != raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
                       for f, raw_text in row.items()):
                    raise ValueError("Importer changed the documented projection")
            files[f"{code}_{i}.json"] = raw
    return files


def prepare(archive, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    tables, members = read(archive)
    amazon_google, profiles = catalog(tables)
    medium, unseen, _, _, manifest = load_verified_inputs()
    small, seen = load_wdc_catalog(TRAIN_PATH), load_wdc_catalog(VALIDATION)
    abt, _, _, _ = abt_inputs()
    refs = {"small_train": small, "medium_train": catalog_and_qrels(medium)[0],
            "seen_validation": seen, "unseen_development": unseen, "abt_buy": abt}
    judgments, gold = qrels(tables, amazon_google)
    audit = {name: overlaps(amazon_google, ref) for name, ref in refs.items()}
    if any(audit[name][feature]["shared"] for name in ("medium_train", "small_train")
           for feature in ("full", "title_brand", "brand_identifier")):
        raise ValueError("Candidate duplicate TRAIN products require explicit review before evaluation")
    files = import_files(amazon_google) | {
        "research_catalog.json": json_bytes({k: asdict(v) for k, v in amazon_google.items()}),
        "qrels.json": json_bytes(judgments),
    }
    result = {"archive_url": SOURCE_URL, "archive_sha256": EXPECTED, "archive_bytes": archive.stat().st_size, "members": members,
              "profiles": profiles, "offers": len(amazon_google), "gold": gold, "import_limits": FIELD_LENGTHS,
              "reference_offers": {name: len(ref) for name, ref in refs.items()},
              "reference_wdc_inputs": manifest["source"],
              "overlaps": {name: {f: entry["shared"] for f, entry in values.items()} for name, values in audit.items()},
              "artifacts": {name: {"sha256": digest(raw), "bytes": len(raw)} for name, raw in files.items()}}
    output.mkdir(parents=True)
    for name, data in (files | {"audit_details.json": json_bytes(audit),
                               "manifest.json": (json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()}).items():
        (output / name).write_bytes(data)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = prepare(args.archive, args.out)
    print(f"Prepared {result['offers']} offers and {result['gold']['directed_qrels']} directed judgments.")
