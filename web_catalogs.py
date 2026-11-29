"""Read-only search snapshots and serialized writers for the local web process."""

import logging
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from threading import Lock
from types import MappingProxyType

from sklearn.linear_model import LogisticRegression

from catalog_import import ImportRecord
from matching import norm
from product_catalog import ProductOffer
from search_system import PairScorer, SearchEngine
from user_catalog_store import (
    Catalog, CatalogNotFound, CatalogStats, ImportPlan, StaleCatalogRevision,
    StoredOffer, UserCatalogStore,
)


logger = logging.getLogger(__name__)
EMPTY = "Каталог порожній. Завантажте товарні пропозиції."
NO_TITLES = "Пошук недоступний. У каталозі немає назв, придатних для відбору кандидатів."
RECOVERY = "Зміни збережено. Перезапустіть застосунок, щоб відновити пошуковий знімок."
STORE_UNAVAILABLE = "Сховище користувацьких каталогів недоступне. Перевірте налаштування та перезапустіть застосунок."


class CatalogUnavailable(RuntimeError):
    pass


class SnapshotBuildError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class CatalogSnapshot:
    catalog: Catalog
    offers: Mapping[str, ProductOffer]
    external_ids: Mapping[str, str]
    stats: CatalogStats | None
    engines: Mapping[str, SearchEngine]
    notice: str = ""
    failed: bool = False

    @property
    def user_owned(self) -> bool:
        return self.catalog.id.startswith("usr-")


def demo_stats(offers: Mapping[str, ProductOffer]) -> CatalogStats:
    sources = [norm(offer.source) for offer in offers.values()]
    return CatalogStats(len(offers), len(set(sources) - {""}), sources.count(""),
                        sum(not norm(offer.title) for offer in offers.values()), 0)


def unavailable_snapshot(catalog: Catalog, notice: str, stats: CatalogStats | None = None) -> CatalogSnapshot:
    return CatalogSnapshot(catalog, MappingProxyType({}), MappingProxyType({}), stats,
                           MappingProxyType({}), notice, failed=True)


def build_snapshot(
    catalog: Catalog, offers: dict[str, ProductOffer], stats: CatalogStats,
    scorers: Mapping[str, PairScorer], rows: Sequence[StoredOffer] = (),
    *, ca_b10_model: LogisticRegression | None = None,
) -> CatalogSnapshot:
    engines: dict[str, SearchEngine] = {}
    notice = EMPTY
    if offers:
        renorm = SearchEngine(offers)
        if catalog.id.startswith("usr-") and renorm.retriever.vectorizer is None:
            notice = NO_TITLES
        else:
            notice = ""
            engines = {"renorm": renorm, "fixed": SearchEngine(offers, method="fixed")}
            engines.update({method: SearchEngine(offers, method=method, pair_scorer=scorer)
                            for method, scorer in scorers.items()})
            if ca_b10_model is not None:
                engines["ca-b10"] = SearchEngine(offers, method="ca-b10", ca_b10_model=ca_b10_model)
    return CatalogSnapshot(catalog, MappingProxyType(offers),
                           MappingProxyType({row.offer_id: row.record.external_id for row in rows}),
                           stats, MappingProxyType(engines), notice)


class CatalogRegistry:
    def __init__(
        self, demos: dict[str, CatalogSnapshot], store: UserCatalogStore | None,
        scorers: Mapping[str, PairScorer], *, ca_b10_model: LogisticRegression | None = None,
    ):
        self.demos = MappingProxyType(demos)
        self._store = store
        self._scorers = scorers
        self._ca_b10_model = ca_b10_model
        self._writers = Lock()
        self._publication = Lock()
        self._users: dict[str, CatalogSnapshot] = {}
        if store is not None:
            try:
                catalogs = store.list_catalogs()
            except (sqlite3.Error, OSError):
                logger.exception("Could not list stored catalogs")
                self._store = None
                return
            for catalog in catalogs:
                stats = None
                try:
                    metadata, rows, stats = store.read_snapshot(catalog.id)
                    offers = {row.offer_id: row.record.to_offer(row.offer_id) for row in rows}
                    self._users[catalog.id] = build_snapshot(metadata, offers, stats, scorers, rows,
                                                            ca_b10_model=ca_b10_model)
                except Exception:
                    # Corrupt rows or an unexpected indexing failure are isolated to this catalog.
                    logger.exception("Could not restore catalog %s", catalog.id)
                    self._users[catalog.id] = unavailable_snapshot(
                        catalog, "Не вдалося відновити цей каталог зі сховища.", stats,
                    )

    @property
    def storage_available(self) -> bool:
        return self._store is not None

    def get(self, catalog_id: str) -> CatalogSnapshot | None:
        if catalog_id in self.demos:
            return self.demos[catalog_id]
        with self._publication:
            return self._users.get(catalog_id)

    def snapshots(self) -> dict[str, CatalogSnapshot]:
        with self._publication:
            users = sorted(self._users.values(), key=lambda view: (view.catalog.name.casefold(), view.catalog.id))
            return {**self.demos, **{view.catalog.id: view for view in users}}

    def _require_store(self) -> UserCatalogStore:
        if self._store is None:
            raise CatalogUnavailable(STORE_UNAVAILABLE)
        return self._store

    def _target(self, catalog_id: str, expected: int) -> CatalogSnapshot:
        current = self.get(catalog_id)
        if current is None or not current.user_owned:
            raise CatalogNotFound(catalog_id)
        if expected != current.catalog.revision:
            raise StaleCatalogRevision
        return current

    def _publish(self, snapshot: CatalogSnapshot) -> None:
        self._users[snapshot.catalog.id] = snapshot

    def _publish_after_commit(self, snapshot: CatalogSnapshot, unavailable: CatalogSnapshot) -> None:
        try:
            self._publish(snapshot)
        except Exception as error:
            self._users[snapshot.catalog.id] = unavailable
            logger.exception("Committed catalog %s could not be published", snapshot.catalog.id)
            raise CatalogUnavailable(RECOVERY) from error

    def create(self, name: str) -> CatalogSnapshot:
        store = self._require_store()
        with self._writers, self._publication:
            catalog = store.create_catalog(name)
            stats = CatalogStats(0, 0, 0, 0, catalog.revision)
            snapshot = build_snapshot(catalog, {}, stats, self._scorers)
            self._publish_after_commit(snapshot, unavailable_snapshot(catalog, RECOVERY, stats))
            return snapshot

    def import_records(
        self, catalog_id: str, expected: int, records: Sequence[ImportRecord], *, replace_existing: bool,
    ) -> ImportPlan:
        store = self._require_store()
        with self._writers:
            current = self._target(catalog_id, expected)
            if current.failed:
                raise CatalogUnavailable(current.notice)
            plan = store.prepare_import(catalog_id, records, replace_existing=replace_existing)
            if plan.expected_revision != expected:
                raise StaleCatalogRevision
            if not (plan.added or plan.updated):
                with self._publication:
                    store.confirm_import(plan)
                return plan

            metadata = replace(plan.catalog, revision=plan.stats.revision)
            try:
                snapshot = build_snapshot(metadata, plan.offers, plan.stats, self._scorers, plan.proposed,
                                          ca_b10_model=self._ca_b10_model)
            except Exception as error:
                logger.exception("Could not index import for %s", catalog_id)
                raise SnapshotBuildError("Не вдалося побудувати пошуковий знімок. Імпорт не збережено.") from error
            unavailable = unavailable_snapshot(metadata, RECOVERY, plan.stats)
            with self._publication:
                store.confirm_import(plan)
                self._publish_after_commit(snapshot, unavailable)
            return plan

    def delete(self, catalog_id: str, expected: int) -> None:
        store = self._require_store()
        with self._writers:
            self._target(catalog_id, expected)
            with self._publication:
                store.delete_catalog(catalog_id, expected_revision=expected)
                self._users.pop(catalog_id)
