"""Transactional storage for local user catalogs, independent of search and HTTP."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from catalog_import import (
    FIELD_LENGTHS, MAX_CATALOG_OFFERS, MAX_CATALOGS, MAX_IMPORT_RECORDS, MAX_TOTAL_OFFERS,
    CatalogImportError, ImportRecord, validate_catalog_name,
)
from product_catalog import ProductOffer


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "user_catalogs" / "catalogs.sqlite3"
SCHEMA_VERSION = 1


class CatalogNotFound(LookupError):
    pass


class CatalogImportConflict(CatalogImportError):
    """Canonical rows disagree on the contents of one offer identity."""


class StaleCatalogRevision(ValueError):
    pass


class CatalogLimitError(ValueError):
    pass


class CatalogSchemaError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Catalog:
    id: str
    name: str
    revision: int


@dataclass(frozen=True, slots=True)
class CatalogStats:
    offers: int
    known_sources: int
    missing_source: int
    missing_title: int
    revision: int


@dataclass(frozen=True, slots=True)
class StoredOffer:
    offer_id: str
    record: ImportRecord


def _project(rows: Sequence[StoredOffer]) -> dict[str, ProductOffer]:
    return {row.offer_id: row.record.to_offer(row.offer_id) for row in rows}


@dataclass(frozen=True, slots=True)
class ImportPlan:
    catalog: Catalog
    proposed: tuple[StoredOffer, ...]
    added: tuple[StoredOffer, ...]
    updated: tuple[StoredOffer, ...]
    duplicates: int
    stats: CatalogStats

    @property
    def expected_revision(self) -> int:
        return self.catalog.revision

    @property
    def offers(self) -> dict[str, ProductOffer]:
        """Project the complete proposed catalog with its final offer IDs."""
        return _project(self.proposed)


def _stats(rows: Sequence[StoredOffer], revision: int) -> CatalogStats:
    source_keys = [row.record.key[0] for row in rows]
    return CatalogStats(
        offers=len(rows), known_sources=len(set(source_keys) - {""}),
        missing_source=source_keys.count(""),
        missing_title=sum(not row.record.title for row in rows), revision=revision,
    )


def _values(offer: StoredOffer) -> tuple[str, ...]:
    record = offer.record
    return (
        *record.key, record.title, record.description, record.brand, record.source,
        record.url, record.price, record.currency,
        json.dumps(dict(record.technical_attributes), ensure_ascii=False),
    )


class UserCatalogStore:
    def __init__(self, path: str | Path = DEFAULT_DB_PATH):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction(write=True) as db:
            self._initialize(db)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, isolation_level=None)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            db.row_factory = sqlite3.Row
            yield db

    @staticmethod
    def _initialize(db: sqlite3.Connection) -> None:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            # Fail immediately for an incomplete v1 schema without attempting repair.
            db.execute("SELECT id, name, revision FROM catalogs LIMIT 0")
            db.execute("""SELECT offer_id, catalog_id, source_key, external_id, title,
                                  description, brand, source, url, price, currency,
                                  technical_attributes_json FROM offers LIMIT 0""")
            return
        if version or db.execute("SELECT 1 FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*' LIMIT 1").fetchone():
            raise CatalogSchemaError(f"unsupported user catalog database schema version {version}")
        db.execute("""CREATE TABLE catalogs (
            id TEXT PRIMARY KEY NOT NULL,
            name TEXT NOT NULL,
            revision INTEGER NOT NULL CHECK (revision >= 0)
        )""")
        db.execute("""CREATE TABLE offers (
            offer_id TEXT PRIMARY KEY NOT NULL,
            catalog_id TEXT NOT NULL REFERENCES catalogs(id) ON DELETE CASCADE,
            source_key TEXT NOT NULL,
            external_id TEXT NOT NULL CHECK (external_id <> ''),
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            brand TEXT NOT NULL,
            source TEXT NOT NULL,
            url TEXT NOT NULL,
            price TEXT NOT NULL,
            currency TEXT NOT NULL,
            technical_attributes_json TEXT NOT NULL,
            UNIQUE (catalog_id, source_key, external_id)
        )""")
        db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @staticmethod
    def _catalog(db: sqlite3.Connection, catalog_id: str) -> Catalog:
        row = db.execute("SELECT id, name, revision FROM catalogs WHERE id = ?", (catalog_id,)).fetchone()
        if row is None:
            raise CatalogNotFound(catalog_id)
        return Catalog(*row)

    @staticmethod
    def _offers(db: sqlite3.Connection, catalog_id: str) -> tuple[StoredOffer, ...]:
        rows = db.execute("""SELECT offer_id, external_id, title, description, brand,
                                    source, url, price, currency, technical_attributes_json
                             FROM offers WHERE catalog_id = ? ORDER BY offer_id""", (catalog_id,))
        return tuple(StoredOffer(row["offer_id"], ImportRecord(
            **{name: row[name] for name in FIELD_LENGTHS},
            technical_attributes=tuple(sorted(json.loads(row["technical_attributes_json"]).items())),
            location="stored record",
        )) for row in rows)

    @staticmethod
    def _check_revision(catalog: Catalog, expected: int) -> None:
        if catalog.revision != expected:
            raise StaleCatalogRevision(f"expected revision {expected}, found {catalog.revision}")

    @staticmethod
    def _check_capacity(db: sqlite3.Connection, catalog_id: str, additions: int) -> None:
        current = db.execute("SELECT COUNT(*) FROM offers WHERE catalog_id = ?", (catalog_id,)).fetchone()[0]
        if current + additions > MAX_CATALOG_OFFERS:
            raise CatalogLimitError(f"maximum is {MAX_CATALOG_OFFERS} offers per catalog")
        total = db.execute("SELECT COUNT(*) FROM offers").fetchone()[0]
        if total + additions > MAX_TOTAL_OFFERS:
            raise CatalogLimitError(f"maximum is {MAX_TOTAL_OFFERS} offers across user catalogs")

    def create_catalog(self, name: str) -> Catalog:
        catalog = Catalog(f"usr-{uuid4().hex}", validate_catalog_name(name), 0)
        with self._transaction(write=True) as db:
            if db.execute("SELECT COUNT(*) FROM catalogs").fetchone()[0] >= MAX_CATALOGS:
                raise CatalogLimitError(f"maximum is {MAX_CATALOGS} user catalogs")
            db.execute("INSERT INTO catalogs (id, name, revision) VALUES (?, ?, ?)", (
                catalog.id, catalog.name, catalog.revision,
            ))
        return catalog

    def get_catalog(self, catalog_id: str) -> Catalog:
        with self._transaction() as db:
            return self._catalog(db, catalog_id)

    def list_catalogs(self) -> tuple[Catalog, ...]:
        with self._transaction() as db:
            return tuple(Catalog(*row) for row in db.execute("SELECT id, name, revision FROM catalogs ORDER BY name, id"))

    def list_offers(self, catalog_id: str) -> dict[str, ProductOffer]:
        with self._transaction() as db:
            self._catalog(db, catalog_id)
            return _project(self._offers(db, catalog_id))

    def get_stats(self, catalog_id: str) -> CatalogStats:
        with self._transaction() as db:
            catalog = self._catalog(db, catalog_id)
            return _stats(self._offers(db, catalog_id), catalog.revision)

    def read_snapshot(self, catalog_id: str) -> tuple[Catalog, tuple[StoredOffer, ...], CatalogStats]:
        """Read metadata, rows and statistics in the same SQLite transaction."""
        with self._transaction() as db:
            catalog = self._catalog(db, catalog_id)
            rows = self._offers(db, catalog_id)
            return catalog, rows, _stats(rows, catalog.revision)

    def delete_catalog(self, catalog_id: str, *, expected_revision: int | None = None) -> None:
        with self._transaction(write=True) as db:
            catalog = self._catalog(db, catalog_id)
            if expected_revision is not None:
                self._check_revision(catalog, expected_revision)
            db.execute("DELETE FROM catalogs WHERE id = ?", (catalog_id,))

    def prepare_import(
        self, catalog_id: str, records: Sequence[ImportRecord], *, replace_existing: bool = False,
    ) -> ImportPlan:
        """Build a complete plan from validated parse_catalog records and a read snapshot."""
        if not 1 <= len(records) <= MAX_IMPORT_RECORDS:
            raise CatalogLimitError(f"expected 1 to {MAX_IMPORT_RECORDS} import records")
        distinct: dict[tuple[str, str], ImportRecord] = {}
        duplicates = 0
        for record in records:
            key = record.key
            if key in distinct:
                if distinct[key] != record:
                    raise CatalogImportConflict(record.location, "external_id", "conflicting records with the same source and external ID in the file")
                duplicates += 1
            else:
                distinct[key] = record

        with self._transaction() as db:
            catalog = self._catalog(db, catalog_id)
            proposed = {row.record.key: row for row in self._offers(db, catalog_id)}
            added = []
            updated = []
            for key, record in distinct.items():
                previous = proposed.get(key)
                if previous is None:
                    row = StoredOffer(str(uuid4()), record)
                    added.append(row)
                elif previous.record == record:
                    duplicates += 1
                    continue
                else:
                    if not key[0]:
                        raise CatalogImportConflict(record.location, "source", "specify a source for conflicting records with an unknown source")
                    if not replace_existing:
                        raise CatalogImportConflict(record.location, "external_id", "existing offer differs; explicit replacement is required")
                    row = StoredOffer(previous.offer_id, record)
                    updated.append(row)
                proposed[key] = row

            self._check_capacity(db, catalog_id, len(added))
            rows = tuple(sorted(proposed.values(), key=lambda row: row.offer_id))
            revision = catalog.revision + bool(added or updated)
            return ImportPlan(catalog, rows, tuple(added), tuple(updated), duplicates, _stats(rows, revision))

    def confirm_import(self, plan: ImportPlan) -> CatalogStats:
        """Commit an unchanged, server-side plan prepared against this database."""
        catalog_id = plan.catalog.id
        with self._transaction(write=True) as db:
            self._check_revision(self._catalog(db, catalog_id), plan.expected_revision)
            self._check_capacity(db, catalog_id, len(plan.added))
            if plan.added:
                db.executemany("""INSERT INTO offers (offer_id, catalog_id, source_key, external_id,
                                      title, description, brand, source, url, price, currency,
                                      technical_attributes_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                               ((row.offer_id, catalog_id, *_values(row)) for row in plan.added))
            if plan.updated:
                db.executemany("""UPDATE offers SET source_key = ?, external_id = ?, title = ?,
                                      description = ?, brand = ?, source = ?, url = ?, price = ?,
                                      currency = ?, technical_attributes_json = ?
                                  WHERE catalog_id = ? AND offer_id = ?""",
                               ((*_values(row), catalog_id, row.offer_id) for row in plan.updated))
            if plan.added or plan.updated:
                db.execute("UPDATE catalogs SET revision = revision + 1 WHERE id = ?", (catalog_id,))
        return plan.stats
