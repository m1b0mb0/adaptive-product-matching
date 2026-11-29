import json

import pytest

from catalog_import import parse_catalog
from prepare_abt_buy import GOLD_FILE, prepare_tables, read_archive, verify_sqlite


@pytest.fixture
def tables():
    repeated = {"name": "Caf\u00e9 speaker", "description": "", "manufacturer": " UNKNOWN ", "price": "ask"}
    return {
        "Abt.csv": [
            {"id": "002", "name": "Speaker", "description": "", "price": ""},
            {"id": "001", "name": "Caf\u00e9 speaker", "description": "Coloured \u00b1 accessory", "price": "$1,239.00"},
        ],
        "Buy.csv": [
            {"id": "099", **repeated},
            {"id": "001", **repeated},
            {"id": "003", "name": "Speaker kit", "description": "Spare", "manufacturer": "Aster", "price": "$19.50"},
        ],
        GOLD_FILE: [
            {"idAbt": "001", "idBuy": "099"},
            {"idAbt": "001", "idBuy": "001"},
            {"idAbt": "002", "idBuy": "099"},
            {"idAbt": "002", "idBuy": "003"},
        ],
    }


def test_canonical_export_preserves_ids_unicode_and_natural_missingness(tables):
    files, stats = prepare_tables(tables)
    first, second = parse_catalog(files["abt.json"], "json")
    assert (first.external_id, first.title, first.description, first.price, first.source) == (
        "001", "Caf\u00e9 speaker", "Coloured \u00b1 accessory", "1239.00", "Abt.com",
    )
    assert (first.brand, first.url, first.currency, first.technical_attributes) == ("", "", "", ())
    assert (second.description, second.price) == ("", "")
    buy = parse_catalog(files["buy.json"], "json")
    assert [(row.external_id, row.brand, row.price, row.source) for row in buy] == [
        ("001", "", "", "Buy.com"), ("003", "Aster", "19.50", "Buy.com"), ("099", "", "", "Buy.com"),
    ]
    assert stats["sources"]["buy"]["transformations"] == {
        "manufacturer_unknown": 2, "unsupported_price": 2, "price_with_grouping": 0,
        "numeric_prices_preserved": 1,
    }
    research = json.loads(files["research_catalog.json"])
    assert research["abt:001"]["external_id"] == research["buy:001"]["external_id"] == "001"
    assert research["buy:001"]["offer"]["offer_id"] == "buy:001"
    assert research["buy:003"]["offer"]["attributes"] == {"price": "19.50"}
    assert all(set(row) == {"offer", "external_id"} for row in research.values())


def test_qrels_are_symmetric_explicit_and_keep_identical_cards_separate(tables):
    files, stats = prepare_tables(tables)
    qrels = json.loads(files["qrels.json"])
    assert qrels == {"abt:001": ["buy:001", "buy:099"], "abt:002": ["buy:003", "buy:099"],
                     "buy:001": ["abt:001"], "buy:003": ["abt:002"], "buy:099": ["abt:001", "abt:002"]}
    assert stats["gold"]["partner_count"] == {1: 2, 2: 3}
    assert stats["gold"]["description_strata_by_source"]["Abt.com"] == {"all": 0, "some": 0, "none": 2}
    assert json.loads(files["buy_duplicate_cards.json"]) == [{
        "buy_offer_ids": ["buy:001", "buy:099"],
        "explicit_abt_partners": {"buy:001": ["abt:001"], "buy:099": ["abt:001", "abt:002"]},
    }]


@pytest.mark.parametrize(("extra", "message"), [
    ({"idAbt": "001", "idBuy": "099"}, "Duplicate positive pair"),
    ({"idAbt": "000", "idBuy": "099"}, "missing original ID"),
    ({"idAbt": "001", "idBuy": "000"}, "missing original ID"),
])
def test_rejects_invalid_gold(tables, extra, message):
    tables[GOLD_FILE].append(extra)
    with pytest.raises(ValueError, match=message):
        prepare_tables(tables)


def test_rejects_duplicate_external_ids_within_one_source(tables):
    tables["Buy.csv"].append(tables["Buy.csv"][0])
    with pytest.raises(ValueError, match="duplicated original external ID"):
        prepare_tables(tables)


def test_preparation_and_sqlite_checks_are_reproducible_across_fresh_runs(tables):
    files, stats = prepare_tables(tables)
    reversed_files, reversed_stats = prepare_tables({name: list(reversed(rows)) for name, rows in tables.items()})
    assert (files, stats) == (reversed_files, reversed_stats)
    first = verify_sqlite(files)
    assert first == verify_sqlite(reversed_files)
    assert first == {"first_import_revisions": [1, 2], "repeat_duplicate_counts": [2, 3],
                     "revision_after_repeats": 2, "paired_product_offers_verified": 5,
                     "uuids_stable_in_database": True,
                     "stats_after_reopen": {"offers": 5, "known_sources": 2, "missing_source": 0,
                                            "missing_title": 0, "revision": 2}}


def test_rejects_wrong_archive_before_reading_zip():
    with pytest.raises(ValueError, match="pinned Leipzig release"):
        read_archive(b"not the official release")
