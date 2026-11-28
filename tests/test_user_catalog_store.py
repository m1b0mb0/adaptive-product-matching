import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import UUID

import pytest

import user_catalog_store as storage
from catalog_import import CatalogImportError, parse_catalog
from product_catalog import ProductOffer
from user_catalog_store import (
    CatalogLimitError, CatalogNotFound, CatalogSchemaError, CatalogStats,
    StaleCatalogRevision, UserCatalogStore,
)


@pytest.fixture
def catalog(tmp_path):
    store = UserCatalogStore(tmp_path / "test.sqlite3")
    return store, store.create_catalog("Example")


def records(*items):
    return parse_catalog(json.dumps(items).encode(), "json")


def test_prepare_and_confirm_project_the_same_catalog(catalog):
    store, target = catalog
    rows = records(
        {"external_id": "007", "source": "Shop A", "title": "Module", "description": "Details",
         "brand": "Example", "url": "https://example.com/a", "price": "10.00", "currency": "usd",
         "attributes": {"size": "001", "blank": None}},
        {"external_id": "007", "source": "Shop B"},
        {"external_id": "007"},
        {"external_id": "008", "source": "shop   a"},
    )
    before = store.path.read_bytes()
    plan = store.prepare_import(target.id, rows)
    assert plan.catalog == target
    assert plan.expected_revision == 0
    assert (len(plan.added), plan.updated, plan.duplicates) == (4, (), 0)
    assert store.path.read_bytes() == before
    assert store.list_offers(target.id) == {}
    assert store.get_stats(target.id) == CatalogStats(0, 0, 0, 0, 0)
    assert plan.stats == CatalogStats(4, 2, 1, 3, 1)
    offer_id = plan.added[0].offer_id
    assert UUID(offer_id).version == 4
    assert plan.offers[offer_id] == ProductOffer(
        offer_id, title="Module", description="Details", brand="Example", source="Shop A",
        url="https://example.com/a", attributes={"price": "10.00", "priceCurrency": "USD"},
        technical_attributes={"size": "001"},
    )
    assert plan.offers[plan.added[2].offer_id] == ProductOffer(plan.added[2].offer_id)
    plan.offers[offer_id].attributes["price"] = "0"
    assert store.confirm_import(plan) == plan.stats
    reopened = UserCatalogStore(store.path)
    assert reopened.list_offers(target.id) == plan.offers
    assert list(reopened.list_offers(target.id)) == sorted(plan.offers)
    assert reopened.get_stats(target.id) == plan.stats
    assert reopened.list_catalogs() == (reopened.get_catalog(target.id),)


@pytest.mark.parametrize("item", [
    {"external_id": "single", "title": "Title", "brand": "Brand"},
    {"external_id": "single", "title": "Title", "description": "Description"},
    {"external_id": "single", "description": "Description", "brand": "Brand"},
    {"external_id": "single"},
])
def test_single_offer_with_missing_attributes(catalog, item):
    store, target = catalog
    plan = store.prepare_import(target.id, records(item))
    store.confirm_import(plan)
    offer, = store.list_offers(target.id).values()
    assert offer == ProductOffer(offer.offer_id, **{k: v for k, v in item.items() if k != "external_id"})


def test_repeated_import_is_a_noop_and_updates_clear_previous_values(catalog):
    store, target = catalog
    first = records(
        {"external_id": "007", "source": "Shop", "title": "Title", "brand": "Brand",
         "description": "Description", "price": "2.00", "currency": "USD",
         "attributes": {"size": "3", "code": "10"}},
    )
    plan = store.prepare_import(target.id, first + first)
    assert (len(plan.added), plan.duplicates) == (1, 1)
    store.confirm_import(plan)
    offer_id = plan.added[0].offer_id
    equivalent = parse_catalog(
        b"external_id,source,title,description,brand,price,currency,attr.code,attr.size\n"
        b"007,Shop,Title,Description,Brand,2.00,usd,10,3\n", "csv",
    )
    no_change = store.prepare_import(target.id, equivalent + first)
    assert (no_change.added, no_change.updated, no_change.duplicates) == ((), (), 2)
    assert store.confirm_import(no_change).revision == 1
    assert store.list_offers(target.id) == plan.offers

    different = records({"external_id": "007", "source": "SHOP", "title": "Revised"})
    with pytest.raises(CatalogImportError, match="explicit replacement"):
        store.prepare_import(target.id, different)
    update = store.prepare_import(target.id, different, replace_existing=True)
    assert update.added == ()
    assert [row.offer_id for row in update.updated] == [offer_id]
    assert store.confirm_import(update).revision == 2
    assert store.list_offers(target.id) == {offer_id: ProductOffer(offer_id, title="Revised", source="SHOP")}

    new_source = store.prepare_import(target.id, records({"external_id": "007", "source": "Other"}))
    assert len(new_source.added) == 1
    assert new_source.added[0].offer_id != offer_id
    assert store.confirm_import(new_source).offers == 2


@pytest.mark.parametrize("source", ["", "Shop"])
def test_conflicting_rows_in_file_reject_even_with_explicit_replacement(catalog, source):
    store, target = catalog
    same_key = {"external_id": "1", "source": source}
    rows = records(same_key, {**same_key, "title": "different"})
    with pytest.raises(CatalogImportError, match="JSON record 2.*conflicting records"):
        store.prepare_import(target.id, rows, replace_existing=True)
    assert store.get_stats(target.id) == CatalogStats(0, 0, 0, 0, 0)


def test_unknown_source_exact_duplicate_and_nonreplaceable_conflict(catalog):
    store, target = catalog
    rows = records({"external_id": "7"})
    store.confirm_import(store.prepare_import(target.id, rows))
    assert store.prepare_import(target.id, rows).duplicates == 1
    with pytest.raises(CatalogImportError, match="source.*unknown source"):
        store.prepare_import(target.id, records({"external_id": "7", "title": "Changed"}), replace_existing=True)
    assert store.get_stats(target.id) == CatalogStats(1, 0, 1, 1, 1)


def test_valid_earlier_rows_never_persist_when_parse_or_prepare_fails(catalog):
    store, target = catalog
    store.confirm_import(store.prepare_import(target.id, records({"external_id": "known", "source": "Shop"})))
    original = store.list_offers(target.id)
    with pytest.raises(CatalogImportError, match="JSON record 2"):
        store.prepare_import(target.id, records({"external_id": "new"}, {"external_id": 123}))
    with pytest.raises(CatalogImportError, match="JSON record 2"):
        store.prepare_import(target.id, records(
            {"external_id": "new"}, {"external_id": "known", "source": "Shop", "title": "Conflict"},
        ))
    assert store.list_offers(target.id) == original
    assert store.get_catalog(target.id).revision == 1


def test_prepared_plans_reject_stale_revisions_even_for_noop(catalog):
    store, target = catalog
    store.confirm_import(store.prepare_import(target.id, records({"external_id": "base"})))
    no_change = store.prepare_import(target.id, records({"external_id": "base"}))
    add = store.prepare_import(target.id, records({"external_id": "stale"}))
    reopened = UserCatalogStore(store.path)
    reopened.confirm_import(reopened.prepare_import(target.id, records({"external_id": "new"})))
    for stale in (no_change, add):
        with pytest.raises(StaleCatalogRevision, match="expected revision 1, found 2"):
            store.confirm_import(stale)
    assert add.added[0].offer_id not in store.list_offers(target.id)


def test_concurrent_confirms_allow_only_one_plan_for_the_same_revision(catalog):
    store, target = catalog
    plans = [store.prepare_import(target.id, records({"external_id": key})) for key in ("1", "2")]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(store.confirm_import, plan) for plan in plans]
    assert sum(future.exception() is None for future in futures) == 1
    assert sum(isinstance(future.exception(), StaleCatalogRevision) for future in futures) == 1
    assert store.get_stats(target.id) == CatalogStats(1, 0, 1, 1, 1)


def test_capacity_counts_net_additions_and_rechecks_global_limit_on_confirm(catalog, monkeypatch):
    store, target = catalog
    monkeypatch.setattr(storage, "MAX_CATALOGS", 2)
    monkeypatch.setattr(storage, "MAX_CATALOG_OFFERS", 2)
    monkeypatch.setattr(storage, "MAX_TOTAL_OFFERS", 3)
    other = store.create_catalog("Other")
    with pytest.raises(CatalogLimitError, match="user catalogs"):
        store.create_catalog("Third")
    first = {"external_id": "same", "source": "Shop"}
    store.confirm_import(store.prepare_import(target.id, records(first)))
    store.confirm_import(store.prepare_import(other.id, records(first)))

    pending = store.prepare_import(target.id, records({"external_id": "second"}))
    store.confirm_import(store.prepare_import(other.id, records({"external_id": "different"})))
    with pytest.raises(CatalogLimitError, match="across user catalogs"):
        store.confirm_import(pending)
    assert store.get_stats(target.id).revision == 1
    assert store.get_stats(target.id).offers == 1

    changed = {**first, "title": "Updated"}
    replace = store.prepare_import(target.id, records(changed, changed), replace_existing=True)
    assert (replace.duplicates, len(replace.updated), len(replace.added)) == (1, 1, 0)
    assert store.confirm_import(replace).offers == 1
    with pytest.raises(CatalogLimitError, match="per catalog"):
        store.prepare_import(other.id, records({"external_id": "third"}))
    with pytest.raises(CatalogLimitError, match="across user catalogs"):
        store.prepare_import(target.id, records({"external_id": "second"}))


def test_transaction_rolls_back_inserts_and_updates_if_revision_write_fails(catalog):
    store, target = catalog
    base = {"external_id": "existing", "source": "Shop", "title": "Original"}
    first = store.prepare_import(target.id, records(base))
    store.confirm_import(first)
    plan = store.prepare_import(target.id, records(
        {"external_id": "new"}, {**base, "title": "Updated"},
    ), replace_existing=True)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("""CREATE TRIGGER reject_revision BEFORE UPDATE ON catalogs
                      BEGIN SELECT RAISE(ABORT, 'injected write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        store.confirm_import(plan)
    assert store.get_catalog(target.id).revision == 1
    assert store.list_offers(target.id) == first.offers


def test_delete_cascades_and_cannot_target_demo_catalogs(catalog):
    store, target = catalog
    store.confirm_import(store.prepare_import(target.id, records({"external_id": "1"})))
    for demo in ("fpv", "wdc"):
        with pytest.raises(CatalogNotFound):
            store.delete_catalog(demo)
    with pytest.raises(StaleCatalogRevision):
        store.delete_catalog(target.id, expected_revision=0)
    store.delete_catalog(target.id, expected_revision=1)
    with pytest.raises(CatalogNotFound):
        store.get_catalog(target.id)
    assert store.list_catalogs() == ()
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT count(*) FROM offers").fetchone() == (0,)


@pytest.mark.parametrize("name", ["", "   ", "a" * 129, "x\0y"])
def test_catalog_name_limits(catalog, name):
    store, _ = catalog
    with pytest.raises(CatalogImportError, match="name"):
        store.create_catalog(name)


@pytest.mark.parametrize(("statement", "error"), [
    ("PRAGMA user_version = 8", CatalogSchemaError),
    ("CREATE TABLE unrelated (id TEXT)", CatalogSchemaError),
    ("PRAGMA user_version = 1", sqlite3.OperationalError),
])
def test_incompatible_schema_is_never_overwritten(tmp_path, statement, error):
    path = tmp_path / "existing.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(statement)
    before = path.read_bytes()
    with pytest.raises(error):
        UserCatalogStore(path)
    assert path.read_bytes() == before


def test_corrupt_db_is_never_overwritten(tmp_path):
    path = tmp_path / "corrupt.sqlite3"
    path.write_bytes(b"not a database")
    with pytest.raises(sqlite3.DatabaseError):
        UserCatalogStore(path)
    assert path.read_bytes() == b"not a database"
