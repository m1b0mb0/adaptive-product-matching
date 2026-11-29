import json
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from html import unescape
from threading import Event
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import web_app
import web_catalogs
from adaptive_lr_runtime import load_b10_scorer
from ca_b10_runtime import load_ca_b10_model
from final_evaluation import no_fit
from frozen_v1_runtime import load_corrected_scorer
from product_catalog import offer_to_pair
from search_system import SearchEngine
from test_web_app import paths
from user_catalog_store import UserCatalogStore


ORIGIN = "http://127.0.0.1:8000"
CSV = (
    'external_id,title,source,brand,price,currency,attr.Capacity,attr.<script>x</script>\n'
    '0007,"Electric kettle N20 2L",Хвиля,Example,99.99,UAH,2 л,<b>текст</b>\n'
).encode()
SECOND = {"external_id": "0007", "title": "Electric kettle N20 2L", "source": "Маяк",
          "price": "5", "currency": "EUR", "attributes": {"Connector": "EU"},
          "url": "https://example.com/item?ref=1&cat=2"}
REPLACEMENT = dict(SECOND, title="Electric kettle N20 2L silver", attributes={})


def csrf_headers(client):
    page = client.get("/catalogs")
    assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
    return {"Origin": ORIGIN, "X-CSRF-Token": re.search(r'data-csrf="([^"]+)"', page.text)[1]}


def create(client, name="Тестовий каталог"):
    response = client.post("/catalogs", json={"name": name}, headers=csrf_headers(client))
    assert response.status_code == 201, response.text
    assert response.json()["stats"] == {"offers": 0, "known_sources": 0, "missing_source": 0,
                                        "missing_title": 0, "revision": 0}
    return response.json()["catalog"]["id"]


def upload(client, catalog_id, content, revision, *, format="json", headers=None, **options):
    return client.post(
        f"/catalogs/{catalog_id}/import", content=content,
        params={"revision": revision, **options},
        headers={"Content-Type": "text/csv" if format == "csv" else "application/json",
                 **(headers if headers is not None else csrf_headers(client))},
    )


def seeded(client):
    catalog_id = create(client)
    assert upload(client, catalog_id, CSV, 0, format="csv").status_code == 200
    changed = upload(client, catalog_id, json.dumps([SECOND]), 1)
    assert changed.status_code == 200, changed.text
    assert changed.json()["stats"]["known_sources"] == 2
    matches = client.get("/", params={"catalog": catalog_id, "q": "0007"})
    assert matches.status_code == 200
    assert {offer.source for offer in matches.context["offers"]} == {"Хвиля", "Маяк"}
    assert "0007 · Хвиля" in matches.text and "0007 · Маяк" in matches.text
    offers = {offer.source: offer.offer_id for offer in matches.context["offers"]}
    return catalog_id, offers["Хвиля"], offers["Маяк"]


def search_params(catalog_id, query, method="renorm"):
    return {"catalog": catalog_id, "offer_id": query, "run": True, "method": method,
            "candidate_k": 7, "top_k": 3, "other_sources_only": True}


def compare_link(result):
    return unescape(re.search(r'class="compare-action"\s+href="([^"]+)"', result.text)[1])


@pytest.fixture
def client(paths, monkeypatch):
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    with TestClient(web_app.app, base_url=ORIGIN) as http:
        yield http


def test_web_create_templates_and_remove_empty_catalog(client):
    catalog_id = create(client, "<script>catalog</script>")
    page = client.get("/catalogs", params={"catalog": catalog_id, "method": "fixed"})
    assert page.status_code == 200 and "Каталог порожній" in page.text
    assert "&lt;script&gt;catalog&lt;/script&gt;" in page.text and "<script>catalog</script>" not in page.text
    assert 'id="import-catalog"' in page.text and "Ревізія 0" in page.text
    for format in ("csv", "json"):
        response = client.get(f"/catalogs/templates/{format}")
        assert response.status_code == 200
        assert f"catalog.{format}" in response.headers["content-disposition"]
        assert response.content == (web_app.TEMPLATE_FILES / f"catalog.{format}").read_bytes()
    assert client.get("/catalogs/templates/joblib").status_code == 404
    assert client.get(f"/catalogs/{catalog_id}/delete").status_code == 405
    assert client.post(f"/catalogs/{catalog_id}/delete", json={"revision": 0},
                       headers=csrf_headers(client)).status_code == 204
    assert client.get("/catalogs", params={"catalog": catalog_id}).status_code == 404


def test_user_catalog_all_methods_compare_with_original_frozen_scores(paths, monkeypatch):
    loaded = {}

    def checked_loader(method, loader):
        def load():
            assert method not in loaded
            scorer = loader()
            loaded[method] = scorer
            return scorer
        return load

    monkeypatch.setattr(web_app, "load_b10_scorer", checked_loader("b10", load_b10_scorer))
    monkeypatch.setattr(web_app, "load_corrected_scorer", checked_loader("adaptive-corrected", load_corrected_scorer))
    monkeypatch.setattr(web_app, "load_ca_b10_model", load_ca_b10_model)
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    with TestClient(web_app.app, base_url=ORIGIN) as http:
        scorer = loaded["b10"]
        extractor = scorer.extractor
        vocab = {name: (vec, vec.vocabulary_.copy(), vec.idf_.copy())
                 for name, vec in extractor.vectorizers.items() if vec is not None}

        def forbidden_fit(*args, **kwargs):
            pytest.fail("A fitted frozen extractor was refitted")

        for pair_scorer in loaded.values():
            monkeypatch.setattr(pair_scorer.extractor, "fit", forbidden_fit)
        catalog_id, query, other = seeded(http)
        snapshot = web_app.app.state.catalogs.get(catalog_id)
        assert snapshot.offers[query].description == "" and snapshot.offers[other].brand == ""
        assert snapshot.engines["renorm"].extractor.vectorizers["description"] is None
        assert all(snapshot.engines[key].pair_scorer is value for key, value in loaded.items())
        assert web_app.app.state.catalogs.demos["fpv"].engines["b10"].pair_scorer is scorer
        engine = SearchEngine(snapshot.offers, method="b10", pair_scorer=load_b10_scorer())
        params = search_params(catalog_id, query, "b10")
        expected = engine.search(query, candidate_k=7, top_k=3, other_sources_only=True)
        assert [row.offer.offer_id for row in expected] == [other]
        with no_fit():
            for method in web_app.METHODS:
                result = http.get("/search", params=params | {"method": method})
                assert result.status_code == 200 and result.context["results"]
                assert '&lt;b&gt;текст&lt;/b&gt;' in result.text and '<b>текст</b>' not in result.text
                assert "Connector" in result.text
                if method == "b10":
                    assert result.context["results"] == expected
                    assert f"{expected[0].similarity_score:.6f}" in result.text
                    assert scorer.score_pairs([offer_to_pair(snapshot.offers[query], snapshot.offers[other])])[0] == expected[0].similarity_score
                if method == "ca-b10":
                    assert result.context["results"] == snapshot.engines[method].rank_candidates(
                        snapshot.offers[query], snapshot.engines["renorm"].retrieve(query, 7, other_sources_only=True)
                    )
                    assert "Оцінка відповідності" in result.text
                link = compare_link(result)
                assert parse_qs(urlsplit(link).query)["revision"] == ["2"]
                compare = http.get(link)
                assert compare.status_code == 200
                assert {row[0] for row in compare.context["rows"]} >= {"Capacity", "Connector", "Валюта"}
                assert "Не вказано" in compare.text and "&lt;script&gt;x&lt;/script&gt;" in compare.text
                assert "99.99" in compare.text and "EUR" in compare.text
                assert "noopener noreferrer" in compare.text and "ref=1&amp;cat=2" in compare.text
                back = http.get(str(compare.context["results_url"]))
                assert back.context["results"] == result.context["results"]
                picker = http.get("/", params={"catalog": catalog_id, "method": method})
                assert picker.context["method"] == method and f"method={method}" in picker.text
        assert scorer.extractor is extractor
        for name, (vec, vocabulary, idf) in vocab.items():
            assert extractor.vectorizers[name] is vec and vec.vocabulary_ == vocabulary
            assert (vec.idf_ == idf).all()


def test_ca_b10_is_catalog_local_and_rebuilt_only_on_publish_and_restart(paths, monkeypatch):
    loaded = []

    def load():
        model = load_ca_b10_model()
        loaded.append(model)
        return model

    monkeypatch.setattr(web_app, "load_ca_b10_model", load)
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    with TestClient(web_app.app, base_url=ORIGIN) as http:
        registry = web_app.app.state.catalogs
        catalog_id, query, _ = seeded(http)
        previous = registry.get(catalog_id).engines["ca-b10"]
        demo = registry.demos["fpv"].engines["ca-b10"]
        assert previous.pair_scorer.model is demo.pair_scorer.model is loaded[0]
        assert previous.extractor is not demo.extractor
        assert len(loaded) == 1
        assert upload(http, catalog_id, json.dumps([SECOND]), 2, replace_existing=True).status_code == 200
        assert registry.get(catalog_id).engines["ca-b10"] is previous
        assert upload(http, catalog_id, json.dumps([REPLACEMENT]), 2, replace_existing=True).status_code == 200
        published = registry.get(catalog_id).engines["ca-b10"]
        assert published.extractor is not previous.extractor
        assert published.pair_scorer.model is loaded[0]
        assert registry.demos["fpv"].engines["ca-b10"] is demo
        params = search_params(catalog_id, query, "ca-b10")
        with no_fit(), ThreadPoolExecutor(max_workers=3) as workers:
            replies = list(workers.map(lambda _: http.get("/search", params=params), range(3)))
            assert all(r.status_code == 200 and r.context["results"] == replies[0].context["results"] for r in replies)
        expected = replies[0].context["results"]

    with TestClient(web_app.app, base_url=ORIGIN) as http:
        rebuilt = web_app.app.state.catalogs.get(catalog_id).engines["ca-b10"]
        assert rebuilt.pair_scorer.model is loaded[1] and len(loaded) == 2
        with no_fit():
            assert http.get("/search", params=params).context["results"] == expected


def test_noop_keeps_engines_full_update_and_stale_comparison(client, monkeypatch):
    catalog_id, query, other = seeded(client)
    registry = web_app.app.state.catalogs
    before = registry.get(catalog_id)
    demos = registry.demos
    results = client.get("/search", params=search_params(catalog_id, query))
    link = compare_link(results)
    assert client.get(link).status_code == 200
    with monkeypatch.context() as patch:
        def forbidden_build(*args, **kwargs):
            pytest.fail("An unchanged import rebuilt the index")
        patch.setattr(web_catalogs, "build_snapshot", forbidden_build)
        repeated = upload(client, catalog_id, json.dumps([SECOND]), 2)
    assert repeated.status_code == 200 and repeated.json()["duplicates"] == 1
    assert repeated.json()["stats"]["revision"] == 2 and registry.get(catalog_id) is before
    different = json.dumps([REPLACEMENT])
    assert upload(client, catalog_id, different, 2).status_code == 409
    assert upload(client, catalog_id, different, 1, replace_existing=True).status_code == 409
    change = upload(client, catalog_id, different, 2, replace_existing=True)
    assert change.status_code == 200 and change.json()["updated"] == 1
    after = registry.get(catalog_id)
    assert set(before.offers) == set(after.offers) and after.offers[other].technical_attributes == {}
    assert after.offers[other].title == REPLACEMENT["title"] and registry.demos is demos
    stale = client.get(link)
    assert stale.status_code == 409 and "актуальні" in stale.text
    assert client.get(str(stale.context["back_url"])).context["results"][0].offer == after.offers[other]


@pytest.mark.parametrize("title", ["", "а", "   "])
def test_catalog_without_retrievable_titles_remains_browsable(client, title):
    catalog_id = create(client)
    imported = upload(client, catalog_id, json.dumps([
        {"external_id": "a001", "title": title, "description": "Some description"},
        {"external_id": "a002"},
    ]), 0)
    assert imported.status_code == 200
    page = client.get("/catalogs", params={"catalog": catalog_id})
    assert "немає назв, придатних" in page.text and "Переглянути пропозиції" in page.text
    index = client.get("/", params={"catalog": catalog_id, "q": "a001"})
    first, = index.context["offers"]
    params = {"catalog": catalog_id, "offer_id": first.offer_id}
    card = client.get("/search", params=params)
    assert card.status_code == 200 and "Some description" in card.text
    assert 'id="method"' not in card.text
    assert client.get("/search", params=params | {"run": True}).status_code == 409


def test_singleton_and_unavailable_models(client):
    catalog_id = create(client)
    r = upload(client, catalog_id, json.dumps([{"external_id": "1", "title": "Kettle"}]), 0,
               default_source="A")
    assert r.status_code == 200 and r.json()["stats"]["known_sources"] == 1
    offer, = web_app.app.state.catalogs.get(catalog_id).offers.values()
    assert offer.source == "A"
    params = {"catalog": catalog_id, "offer_id": offer.offer_id, "run": True}
    assert client.get("/search", params=params).context["results"] == []
    for method in ("b10", "adaptive-corrected"):
        r = client.get("/search", params=params | {"method": method})
        assert r.status_code == 503 and f'value="{method}"' not in r.text


def test_protected_catalogs_invalid_inputs_and_unknown_ids(client):
    headers = csrf_headers(client)
    for catalog_id in ("wdc", "fpv"):
        assert client.post(f"/catalogs/{catalog_id}/delete", headers=headers).status_code == 403
        assert client.post(f"/catalogs/{catalog_id}/import", headers=headers).status_code == 403
    unknown = "usr-" + "0" * 32
    assert client.get("/search", params={"catalog": unknown, "offer_id": "1"}).status_code == 404
    assert upload(client, unknown, '[{"external_id":"1"}]', 0).status_code == 404
    catalog_id = create(client)
    assert upload(client, catalog_id, "broken", 0).status_code == 422
    assert upload(client, catalog_id, b'{"external_id":"1"}', 0).status_code == 422
    assert upload(client, catalog_id, '[{"external_id":"1"},{"external_id":"1","title":"conflict"}]', 0).status_code == 409
    assert upload(client, catalog_id, "[]", "no").status_code == 422
    assert client.post(f"/catalogs/{catalog_id}/import?revision=0&revision=1", content=b"[]",
                       headers=headers | {"Content-Type": "application/json"}).status_code == 422
    assert client.post(f"/catalogs/{catalog_id}/import?revision=0", content=b"raw",
                       headers=headers | {"Content-Type": "application/octet-stream"}).status_code == 415
    assert client.post("/catalogs", json={"name": 123}, headers=headers).status_code == 422
    assert client.post(f"/catalogs/{catalog_id}/delete", json={"revision": True}, headers=headers).status_code == 422
    assert web_app.app.state.catalogs.get(catalog_id).catalog.revision == 0


@pytest.mark.parametrize("overrides", [
    {"Host": "bad.example:8000"}, {"Host": "localhost:8000"},
    {"Origin": "http://evil.example"}, {"Origin": "http://127.0.0.1:8001"},
    {"Origin": "null"}, {"Origin": None}, {"X-CSRF-Token": "bad"}, {"X-CSRF-Token": None},
])
def test_mutations_require_exact_local_host_origin_and_csrf(client, overrides):
    headers = {key: value for key, value in (csrf_headers(client) | overrides).items() if value is not None}
    # Forbidden request is rejected before accepting its oversized body.
    blocked = client.post("/catalogs", content=b"x", headers=headers | {"Content-Length": "1000000000"})
    assert blocked.status_code == 403
    page = client.get("/catalogs", headers={"Host": "bad.example:8000"})
    assert page.status_code == 403 and "data-csrf" not in page.text


def test_limits_use_actual_body_for_all_mutations(client, monkeypatch):
    catalog_id = create(client)
    headers = csrf_headers(client)
    monkeypatch.setattr(web_app, "MAX_FILE_BYTES", 64)
    assert upload(client, catalog_id, iter([b"x" * 17] * 5), 0, headers=headers).status_code == 413
    assert upload(client, catalog_id, b"x" * 100, 0, headers=headers | {"Content-Length": "11"}).status_code == 413
    for route in ("/catalogs", f"/catalogs/{catalog_id}/delete"):
        r = client.post(route, content=iter([b"x" * 500] * 9),
                        headers=headers | {"Content-Type": "application/json"})
        assert r.status_code == 413
    monkeypatch.setattr(web_app, "MAX_FILE_BYTES", 1024 * 1024)
    assert upload(client, catalog_id, json.dumps([SECOND] * 2001), 0).status_code == 413
    assert upload(client, catalog_id, json.dumps([SECOND]), 0, headers=headers | {"Content-Encoding": "gzip"}).status_code == 415
    assert web_app.app.state.catalogs.get(catalog_id).stats.offers == 0


@pytest.mark.parametrize(("phase", "status"), [("build", 500), ("confirm", 503)])
def test_failed_change_preserves_previous_snapshot_and_db(client, monkeypatch, phase, status):
    catalog_id, query, other = seeded(client)
    registry = web_app.app.state.catalogs
    before = registry.get(catalog_id)
    params = search_params(catalog_id, query)
    expected = client.get("/search", params=params).context["results"]
    if phase == "build":
        def fail_before_commit(*args):
            raise RuntimeError("internal/path")

        def no_confirm(*args):
            pytest.fail("Confirmation followed a failed build")

        monkeypatch.setattr(web_catalogs, "build_snapshot", fail_before_commit)
        monkeypatch.setattr(registry._store, "confirm_import", no_confirm)
    else:
        db_path = registry._store.path
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("""CREATE TRIGGER stop_revision BEFORE UPDATE ON catalogs
                          BEGIN SELECT RAISE(ABORT, 'internal/path'); END""")
    failed = upload(client, catalog_id, json.dumps([REPLACEMENT]), 2, replace_existing=True)
    assert failed.status_code == status and "internal/path" not in failed.text
    assert registry.get(catalog_id) is before
    assert registry._store.get_catalog(catalog_id).revision == 2
    assert registry._store.list_offers(catalog_id)[other].title == SECOND["title"]
    assert client.get("/search", params=params).context["results"] == expected


def test_publication_failure_closes_old_view_and_restart_recovers(paths, monkeypatch):
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    with TestClient(web_app.app, base_url=ORIGIN) as client:
        catalog_id, query, other = seeded(client)
        registry = web_app.app.state.catalogs
        previous = registry.get(catalog_id)
        def fail_publish(snapshot):
            raise RuntimeError("cannot publish")

        monkeypatch.setattr(registry, "_publish", fail_publish)
        response = upload(client, catalog_id, json.dumps([REPLACEMENT]), 2, replace_existing=True)
        assert response.status_code == 503 and "Зміни збережено" in response.json()["detail"]
        assert registry._store.get_catalog(catalog_id).revision == 3
        assert client.get("/search", params=search_params(catalog_id, query)).status_code == 503
        assert registry.get(catalog_id) is not previous
        assert registry.get(catalog_id).stats.revision == 3
        assert previous.offers[other].title == SECOND["title"]
    with TestClient(web_app.app, base_url=ORIGIN) as client:
        assert web_app.app.state.catalogs.get(catalog_id).stats.revision == 3
        result = client.get("/search", params=search_params(catalog_id, query))
        assert result.status_code == 200
        assert result.context["results"][0].offer.offer_id == other
        assert result.context["results"][0].offer.title == REPLACEMENT["title"]


def test_corrupt_storage_keeps_demos_and_never_overwrites_db(paths, tmp_path, monkeypatch):
    db = tmp_path / "unavailable.sqlite3"
    db.write_bytes(b"broken SQLite data")
    monkeypatch.setenv("USER_CATALOG_DB_PATH", str(db))
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    with TestClient(web_app.app, base_url=ORIGIN) as client:
        assert "Сховище користувацьких каталогів недоступне" in client.get("/catalogs").text
        response = client.post("/catalogs", headers=csrf_headers(client), json={"name": "x"})
        assert response.status_code == 503 and str(db) not in response.text
        assert client.get("/search", params=search_params("fpv", "A")).status_code == 200
    assert db.read_bytes() == b"broken SQLite data"


def test_restore_failure_is_isolated_from_other_catalogs(paths, monkeypatch):
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    with TestClient(web_app.app, base_url=ORIGIN) as client:
        damaged, query, _ = seeded(client)
        empty = create(client, "Порожній")
        good = create(client, "Справний")
        assert upload(client, good, json.dumps([SECOND]), 0).status_code == 200
    original = UserCatalogStore.read_snapshot

    def read_snapshot(self, key):
        if key == damaged:
            raise ValueError("one record is unreadable")
        return original(self, key)

    monkeypatch.setattr(UserCatalogStore, "read_snapshot", read_snapshot)
    with TestClient(web_app.app, base_url=ORIGIN) as client:
        views = web_app.app.state.catalogs.snapshots()
        assert views[damaged].failed and views[good].stats.revision == 1
        assert views[good].engines and not views[empty].failed and views[empty].stats.offers == 0
        assert client.get("/search", params=search_params(damaged, query)).status_code == 503
        assert client.get("/search", params=search_params("fpv", "A")).status_code == 200


@pytest.mark.parametrize("competitor", ["import", "delete"])
def test_indexing_keeps_previous_revision_available_and_serializes_writers(client, monkeypatch, competitor):
    catalog_id, query, other = seeded(client)
    registry = web_app.app.state.catalogs
    unaffected = create(client, "Інший каталог")
    assert upload(client, unaffected, json.dumps([SECOND]), 0).status_code == 200
    other_view = registry.get(unaffected)
    params = search_params(catalog_id, query)
    headers = csrf_headers(client)
    before = registry.get(catalog_id)
    link = compare_link(client.get("/search", params=params))
    reached_build, reached_competitor, finish = Event(), Event(), Event()
    original_build = web_catalogs.build_snapshot

    def wait_build(catalog, *args, **kwargs):
        if catalog.id == catalog_id and catalog.revision == 3:
            reached_build.set()
            assert finish.wait(10)
        return original_build(catalog, *args, **kwargs)

    monkeypatch.setattr(web_catalogs, "build_snapshot", wait_build)
    method_name = "import_records" if competitor == "import" else "delete"
    original_mutation = getattr(registry, method_name)

    def watch(*args, **kwargs):
        if competitor == "delete" or not kwargs["replace_existing"]:
            reached_competitor.set()
        return original_mutation(*args, **kwargs)

    monkeypatch.setattr(registry, method_name, watch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(upload, client, catalog_id, json.dumps([REPLACEMENT]), 2,
                            headers=headers, replace_existing=True)
        try:
            assert reached_build.wait(10)
            if competitor == "import":
                second = pool.submit(upload, client, catalog_id, '[{"external_id":"extra"}]', 2, headers=headers)
            else:
                second = pool.submit(client.post, f"/catalogs/{catalog_id}/delete",
                                     json={"revision": 2}, headers=headers)
            assert reached_competitor.wait(10)
            assert not second.done()
            assert registry._store.get_catalog(catalog_id).revision == 2
            search = client.get("/search", params=params)
            assert search.context["snapshot"] is before and search.context["results"][0].offer is before.offers[other]
            assert client.get(link).status_code == 200
        finally:
            finish.set()
        assert first.result(timeout=10).status_code == 200
        assert second.result(timeout=10).status_code == 409
    assert registry.get(unaffected) is other_view and registry.get(catalog_id).stats.revision == 3
    assert client.get(link).status_code == 409


@pytest.mark.parametrize("mutation", ["update", "delete"])
def test_inflight_search_or_compare_uses_captured_snapshot(client, monkeypatch, mutation):
    catalog_id, query, other = seeded(client)
    registry = web_app.app.state.catalogs
    previous = registry.get(catalog_id)
    params = search_params(catalog_id, query)
    link = compare_link(client.get("/search", params=params))
    reached_query, finish = Event(), Event()
    engine = previous.engines["renorm"]
    original_search = engine.search

    def wait_search(*args, **kwargs):
        reached_query.set()
        assert finish.wait(10)
        return original_search(*args, **kwargs)

    monkeypatch.setattr(engine, "search", wait_search)
    headers = csrf_headers(client)
    with ThreadPoolExecutor(max_workers=1) as pool:
        inflight = pool.submit(client.get, link) if mutation == "delete" else pool.submit(client.get, "/search", params=params)
        try:
            assert reached_query.wait(10)
            if mutation == "delete":
                removed = client.post(f"/catalogs/{catalog_id}/delete", headers=headers, json={"revision": 2})
                assert removed.status_code == 204
                assert client.get(link).status_code == 404
            else:
                updated = upload(client, catalog_id, json.dumps([REPLACEMENT]), 2, headers=headers, replace_existing=True)
                assert updated.status_code == 200
                fresh = client.get("/search", params=params)
                assert fresh.context["results"][0].offer.title == REPLACEMENT["title"]
        finally:
            finish.set()
        old = inflight.result(timeout=10)
    assert old.status_code == 200
    row = old.context["result"] if mutation == "delete" else old.context["results"][0]
    assert row.offer is previous.offers[other]
    if mutation == "update":
        assert old.context["snapshot"] is previous
        assert client.get(compare_link(old)).status_code == 409


def test_full_lifecycle_preserves_results_across_lifespans(paths, monkeypatch):
    monkeypatch.setenv("WEB_LOCAL_PORT", "8000")
    monkeypatch.setattr(web_app, "load_b10_scorer", load_b10_scorer)
    monkeypatch.setattr(web_app, "load_corrected_scorer", load_corrected_scorer)
    monkeypatch.setattr(web_app, "load_ca_b10_model", load_ca_b10_model)

    def all_methods(http, key, query, expected_other):
        results = {}
        for method in web_app.METHODS:
            response = http.get("/search", params=search_params(key, query, method))
            assert response.status_code == 200
            row, = response.context["results"]
            assert row.offer.offer_id == expected_other
            compare = http.get(compare_link(response))
            assert compare.status_code == 200 and compare.context["result"] == row
            results[method] = (row, compare.context["rows"])
        return results

    with TestClient(web_app.app, base_url=ORIGIN) as http:
        key, query, other = seeded(http)
        lookup = http.get("/", params={"catalog": key, "q": "kettle N20"})
        assert {offer.offer_id for offer in lookup.context["offers"]} == {query, other}
        same_source = {"external_id": "0008", "source": "Хвиля", "title": SECOND["title"]}
        added = upload(http, key, json.dumps([same_source]), 2)
        assert added.status_code == 200
        broad = http.get("/search", params=search_params(key, query) | {"other_sources_only": False})
        assert len(broad.context["results"]) == 2
        all_methods(http, key, query, other)
        repeat = upload(http, key, json.dumps([same_source]), 3)
        assert repeat.json()["duplicates"] == 1 and repeat.json()["stats"]["revision"] == 3
        changed = upload(http, key, json.dumps([REPLACEMENT]), 3, replace_existing=True)
        assert changed.json()["updated"] == 1 and changed.json()["stats"]["revision"] == 4
        expected = all_methods(http, key, query, other)
    with TestClient(web_app.app, base_url=ORIGIN) as http:
        assert all_methods(http, key, query, other) == expected
        assert http.post(f"/catalogs/{key}/delete", json={"revision": 4},
                         headers=csrf_headers(http)).status_code == 204
    with TestClient(web_app.app, base_url=ORIGIN) as http:
        assert http.get("/catalogs", params={"catalog": key}).status_code == 404
        assert http.get("/search", params=search_params(key, query)).status_code == 404


CRASH_WORKER = """
import sys
from contextlib import contextmanager
from catalog_import import parse_catalog
from user_catalog_store import UserCatalogStore
from web_catalogs import CatalogRegistry

path, key, phase = sys.argv[1:]
store = UserCatalogStore(path)
registry = CatalogRegistry({}, store, {})

def pause():
    print(f'PAUSED {phase}', flush=True)
    sys.stdin.read()
    raise AssertionError('Parent must terminate the paused process')

if phase == 'before_commit':
    previous_transaction = store._transaction

    @contextmanager
    def stop_before_commit(*, write=False):
        with previous_transaction(write=write) as connection:
            yield connection
            if write:
                assert connection.in_transaction
                assert connection.execute('SELECT revision FROM catalogs WHERE id = ?', (key,)).fetchone()[0] == 2
                pause()

    store._transaction = stop_before_commit
else:
    def stop_before_publish(snapshot):
        assert snapshot.stats.revision == store.get_catalog(key).revision == 2
        assert registry._users[key].stats.revision == 1
        pause()

    registry._publish = stop_before_publish

registry.import_records(key, 1, parse_catalog(
    b'[{"external_id":"one","source":"Shop A","title":"Replacement kettle"}]', 'json',
), replace_existing=True)
"""


@pytest.mark.parametrize(("phase", "revision", "title"), [
    ("before_commit", 1, "Original kettle"),
    ("after_commit", 2, "Replacement kettle"),
])
def test_real_process_termination_recovers_sqlite_snapshot(tmp_path, phase, revision, title):
    from catalog_import import parse_catalog
    from web_catalogs import CatalogRegistry

    path = tmp_path / "crash.sqlite3"
    store = UserCatalogStore(path)
    registry = CatalogRegistry({}, store, {})
    key = registry.create("Crash test").catalog.id
    seeded = registry.import_records(key, 0, parse_catalog(
        b'[{"external_id":"one","source":"Shop A","title":"Original kettle"}]', "json",
    ), replace_existing=False)
    with subprocess.Popen([sys.executable, "-B", "-c", CRASH_WORKER, str(path), key, phase],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True) as child, ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(child.stdout.readline)
        try:
            assert ready.result(timeout=30).strip() == f"PAUSED {phase}"
        finally:
            child.kill()
            child.wait(timeout=15)
        assert child.returncode != 0

    restored = CatalogRegistry({}, UserCatalogStore(path), {}).get(key)
    assert restored.stats.revision == revision
    offer, = restored.offers.values()
    assert offer.title == title and offer.offer_id == seeded.added[0].offer_id
    assert restored.engines["renorm"].catalog[offer.offer_id] == offer
