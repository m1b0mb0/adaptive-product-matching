import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

import web_app
from ca_b10_runtime import CAB10CompatibilityError, load_ca_b10_model
from adaptive_lr_runtime import AdaptiveLRCompatibilityError, load_b10_scorer
from final_evaluation import no_fit
from fpv_dataset import OFFER_COLUMNS
from frozen_v1_runtime import load_corrected_scorer
from matching import FeatureExtractor
from product_catalog import load_fpv_catalog
from search_system import SearchEngine


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.delenv("B10_BUNDLE_PATH", raising=False)
    fpv_path = tmp_path / "offers.csv"
    with fpv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*OFFER_COLUMNS, "label", "qrels"])
        writer.writeheader()
        for offer_id, title, source in [
            ("A", "ROBO <script>motor</script> 0802", "Джерело A"),
            ("B", "ROBO motor 0802", "Джерело B"),
            ("C", "ROBO motor 0802", ""),
            ("D", "", "Джерело A"),
        ]:
            writer.writerow({
                "offer_id": offer_id, "raw_title": title, "store": source,
                "stator_code": "0802" if offer_id in {"A", "B"} else "",
                "kv_rpm_per_volt": {"A": "23000", "B": "19500"}.get(offer_id, ""),
                "voltage_s": "2S" if offer_id == "A" else "",
                "seller_sku": "0001" if offer_id in {"A", "B"} else "",
                "raw_description": "<img src=x onerror=alert(1)>" if offer_id == "B" else "",
                "source_url": "https://example.org/motor" if offer_id == "A" else "javascript:alert(1)",
                "entity_id": "must-not-leak", "label": "must-not-leak", "qrels": "must-not-leak",
            })

    wdc_path = tmp_path / "validation.jsonl"
    wdc_path.write_text(json.dumps({
        "id_left": "W1", "title_left": "Camera body",
        "id_right": "W2", "title_right": "Camera body kit",
        "label": "must-not-leak", "cluster_id_left": "must-not-leak",
    }) + "\n", encoding="utf-8")
    monkeypatch.setenv("FPV_CATALOG_PATH", str(fpv_path))
    monkeypatch.setenv("WDC_CATALOG_PATH", str(wdc_path))
    monkeypatch.setenv("USER_CATALOG_DB_PATH", str(tmp_path / "catalogs.sqlite3"))

    def missing_bundle():
        raise FileNotFoundError("fixture without bundle")

    monkeypatch.setattr(web_app, "load_corrected_scorer", missing_bundle)
    monkeypatch.setattr(web_app, "load_b10_scorer", missing_bundle)
    monkeypatch.setattr(web_app, "load_ca_b10_model", missing_bundle)
    return fpv_path, wdc_path


@pytest.fixture
def client(paths):
    with TestClient(web_app.app) as browser:
        yield browser


def test_ca_b10_can_be_selected_in_demo_and_kept_on_back_navigation(paths, monkeypatch):
    monkeypatch.setattr(web_app, "load_ca_b10_model", load_ca_b10_model)
    with TestClient(web_app.app) as browser:
        view = web_app.app.state.catalogs.demos["fpv"]
        query = next(iter(view.offers))
        page = browser.get("/search", params={"catalog": "fpv", "offer_id": query,
                                               "method": "ca-b10", "run": True})
        assert page.status_code == 200 and 'value="ca-b10" selected' in page.text
        assert page.context["results"] == view.engines["ca-b10"].search(query)
        picker = browser.get("/", params={"catalog": "fpv", "method": "ca-b10"})
        assert picker.context["method"] == "ca-b10" and "method=ca-b10" in picker.text


@pytest.mark.parametrize("error", [FileNotFoundError("private/path"), CAB10CompatibilityError("private/path"),
                                   ValueError("private/path")])
def test_ca_b10_failure_is_isolated_and_reports_no_filesystem_path(paths, monkeypatch, error):
    def fail():
        raise error

    monkeypatch.setattr(web_app, "load_ca_b10_model", fail)
    monkeypatch.setattr(web_app, "load_b10_scorer", load_b10_scorer)
    with TestClient(web_app.app) as browser:
        view = web_app.app.state.catalogs.demos["fpv"]
        query = next(iter(view.offers))
        params = {"catalog": "fpv", "offer_id": query, "run": True}
        requested = browser.get("/search", params=params | {"method": "ca-b10"})
        assert requested.status_code == 400 and requested.context["results"] is None
        assert 'value="ca-b10"' not in requested.text and "private/path" not in requested.text
        assert "CA-B10 недоступна" in requested.text
        assert set(view.engines) == {"renorm", "fixed", "b10"}
        default = browser.get("/search", params=params)
        assert default.status_code == 200 and default.context["method"] == "renorm"


def test_home_catalog_and_title_or_id_lookup(client):
    home = client.get("/")
    assert home.status_code == 200
    assert 'lang="uk"' in home.text
    assert home.context["selected"] == "fpv"
    assert client.get("/static/search.css").status_code == 200
    wdc = client.get("/", params={"catalog": "wdc", "q": "  CAMERA  "})
    assert [offer.offer_id for offer in wdc.context["offers"]] == ["W1", "W2"]
    assert "offer_id=W1" in wdc.text
    assert "must-not-leak" not in wdc.text
    exact_id = client.get("/", params={"q": "d"})
    assert [offer.offer_id for offer in exact_id.context["offers"]] == ["D"]
    assert "Назва відсутня" in exact_id.text
    no_matches = client.get("/", params={"q": "unmatched"})
    assert "За цим запитом пропозицій немає" in no_matches.text


def test_selected_offer_escapes_title_and_uses_only_safe_links(client):
    selected = client.get("/search", params={"catalog": "fpv", "offer_id": "A"})
    assert selected.status_code == 200
    assert selected.context["offer"].offer_id == "A"
    assert selected.context["results"] is None
    assert "&lt;script&gt;motor&lt;/script&gt;" in selected.text
    assert '<script>motor</script>' not in selected.text
    assert "Код статора" in selected.text and "0802" in selected.text
    assert "Немає даних" in selected.text
    assert 'href="https://example.org/motor"' in selected.text
    assert 'rel="noopener noreferrer"' in selected.text
    assert 'name="other_sources_only"' in selected.text
    results = client.get("/search", params={"catalog": "fpv", "offer_id": "A", "run": "true"})
    assert "javascript:" not in results.text


@pytest.mark.parametrize("port", ["bad", "70000"])
def test_url_filter_rejects_malformed_ports(port):
    assert web_app.safe_url(f"https://example.org:{port}/offer") is None
    assert web_app.safe_url("https://example.org:8443/offer") == "https://example.org:8443/offer"


def test_method_availability_explains_missing_bundle_without_details(client):
    response = client.get("/search", params={"catalog": "fpv", "offer_id": "A"})
    assert 'aria-describedby="method-availability"' in response.text
    assert "Перевірений локальний артефакт Adaptive corrected v1 недоступний" in response.text
    assert "fixture without bundle" not in response.text
    assert 'value="adaptive-corrected"' not in response.text


@pytest.mark.parametrize("method", ["renorm", "fixed"])
def test_ranked_cards_match_python_api(client, paths, method):
    params = {"catalog": "fpv", "offer_id": "A", "run": "true", "candidate_k": 3, "top_k": 2}
    if method == "fixed":
        params["method"] = method
    response = client.get("/search", params=params)
    expected = SearchEngine(load_fpv_catalog(paths[0]), method=method).search("A", 3, 2)
    assert response.status_code == 200
    assert response.context["method"] == method
    assert response.context["results"] == expected
    assert expected
    assert response.text.count('class="panel result-card"') == len(expected)
    for result in expected:
        assert f"{result.similarity_score:.6f}" in response.text
    filtered = client.get("/search", params=params | {"other_sources_only": "true"})
    assert [result.offer.offer_id for result in filtered.context["results"]] == ["B"]


def test_wdc_requests_reuse_initialized_engine_without_annotations_or_fit(client, monkeypatch):
    engine = web_app.app.state.catalogs.demos["wdc"].engines["renorm"]
    seen = []
    original_transform = engine.extractor.transform

    def transform(pairs):
        for pair in pairs:
            assert set(pair) == {f"{field}_{side}" for field in ("id", "title", "description", "brand")
                                 for side in ("left", "right")}
        seen.append(len(pairs))
        return original_transform(pairs)

    def forbidden(*args, **kwargs):
        pytest.fail("An HTTP request attempted to fit a feature extractor")

    monkeypatch.setattr(engine.extractor, "transform", transform)
    monkeypatch.setattr(FeatureExtractor, "fit", forbidden)
    params = {"catalog": "wdc", "offer_id": "W1", "run": "true"}
    with ThreadPoolExecutor(max_workers=2) as requests:
        responses = list(requests.map(lambda _: client.get("/search", params=params), range(2)))
    assert seen == [1, 1]
    assert responses[0].context["results"] == responses[1].context["results"]
    for response in responses:
        assert response.status_code == 200
        assert 'name="other_sources_only"' not in response.text
        assert "must-not-leak" not in response.text
        assert "Відкрити пропозицію" not in response.text


def test_unknown_id_empty_results_and_invalid_parameters(client):
    params = {"catalog": "fpv", "offer_id": "D", "run": "true"}
    unknown = client.get("/search", params=params | {"offer_id": "unknown"})
    assert unknown.status_code == 404 and "не знайдено" in unknown.text
    empty = client.get("/search", params=params)
    assert empty.status_code == 200 and empty.context["results"] == []
    assert "Схожих пропозицій за цими параметрами немає" in empty.text
    assert client.get("/search", params=params | {"top_k": 0}).status_code == 422
    assert client.get("/search", params=params | {"candidate_k": 2}).status_code == 400
    assert 'value="adaptive-corrected"' not in empty.text
    unavailable = client.get("/search", params=params | {"method": "adaptive-corrected"})
    assert unavailable.status_code == 400 and "метод зараз недоступний" in unavailable.text
    unknown_source = client.get("/search", params=params | {"offer_id": "C", "other_sources_only": "true"})
    assert unknown_source.status_code == 400


def test_missing_catalog_falls_back_then_reports_no_catalogs(paths):
    fpv_path, wdc_path = paths
    fpv_path.unlink()
    with TestClient(web_app.app) as client:
        home = client.get("/")
        assert home.context["selected"] == "wdc"
        assert "Локальний файл відсутній" in home.text
        assert client.get("/search", params={"catalog": "fpv", "offer_id": "A"}).status_code == 404
    wdc_path.unlink()
    with TestClient(web_app.app) as client:
        home = client.get("/")
        assert home.status_code == 200 and "Каталоги недоступні" in home.text


def test_comparison_displays_only_catalog_values_and_escapes_content(client):
    response = client.get("/search", params={
        "catalog": "fpv", "offer_id": "A", "run": "true", "compare_to": "B",
    })
    assert response.status_code == 200
    assert response.template.name == "compare.html"
    assert response.context["offer"].offer_id == "A"
    assert response.context["result"].offer.offer_id == "B"
    rows = dict((label, (left, right, state)) for label, left, right, state in response.context["rows"])
    assert rows["Код статора"] == ("0802", "0802", "same")
    assert rows["KV (об/хв/В)"] == ("23000", "19500", "different")
    assert rows["Живлення (S)"] == ("2S", "", "missing")
    assert rows["Артикул"] == ("0001", "0001", None)
    assert "Серія / модель" not in rows
    assert "Не вказано" in response.text
    assert "&lt;script&gt;motor&lt;/script&gt;" in response.text
    assert "&lt;img src=x onerror=alert(1)&gt;" in response.text
    assert "<img src=x" not in response.text
    assert "javascript:" not in response.text
    assert 'href="https://example.org/motor"' in response.text
    assert 'rel="noopener noreferrer"' in response.text
    assert "must-not-leak" not in response.text


@pytest.mark.parametrize(("overrides", "status"), [
    ({"compare_to": "unknown"}, 404),
    ({"compare_to": "W1"}, 404),
    ({"compare_to": "C", "other_sources_only": "true"}, 404),
    ({"compare_to": "A"}, 404),
    ({"offer_id": "W1"}, 404),
    ({"catalog": "other"}, 422),
    ({"compare_to": ""}, 422),
    ({"run": "false"}, 400),
])
def test_rejects_comparison_outside_current_results(client, overrides, status):
    params = {"catalog": "fpv", "offer_id": "A", "run": "true", "compare_to": "B"}
    response = client.get("/search", params=params | overrides)
    assert response.status_code == status
    assert "compare-table" not in response.text


@pytest.mark.parametrize("method", ["renorm", "fixed", "adaptive-corrected", "b10"])
def test_comparison_navigation_preserves_search_scores(paths, monkeypatch, method):
    if method == "adaptive-corrected":
        monkeypatch.setattr(web_app, "load_corrected_scorer", load_corrected_scorer)
    if method == "b10":
        monkeypatch.setattr(web_app, "load_b10_scorer", load_b10_scorer)
    params = {
        "catalog": "fpv", "offer_id": "A", "q": "ROBO & 0802", "run": "true",
        "method": method, "candidate_k": "3", "top_k": "2", "other_sources_only": "true",
    }
    with TestClient(web_app.app) as client:
        engine = web_app.app.state.catalogs.demos["fpv"].engines[method]
        expected = engine.search("A", candidate_k=3, top_k=2, other_sources_only=True)
        assert [result.offer.offer_id for result in expected] == ["B"]

        def forbidden_fit(*args, **kwargs):
            pytest.fail("Comparison attempted to fit a feature extractor")

        monkeypatch.setattr(FeatureExtractor, "fit", forbidden_fit)
        results = client.get("/search", params=params)
        compare_href = unescape(re.search(r'class="compare-action"\s+href="([^"]+)"', results.text)[1])
        compare = client.get(compare_href)
        assert compare.status_code == 200
        assert compare.context["result"] == expected[0]
        assert f"{expected[0].similarity_score:.6f}" in compare.text
        back_href = unescape(re.search(r'class="back back-to-results"\s+href="([^"]+)"', compare.text)[1])
        assert parse_qs(urlsplit(back_href).query) == {key: [value] for key, value in params.items()}
        after = client.get(back_href)
        assert after.context["results"] == results.context["results"] == expected
        unfiltered = client.get("/search", params=params | {"other_sources_only": "false"})
        expected_order = engine.search("A", candidate_k=3, top_k=2)
        assert len(expected_order) == 2 and unfiltered.context["results"] == expected_order
        if method == "b10":
            assert "Оцінка відповідності" in results.text and "Оцінка відповідності" in compare.text
            picker = client.get(unescape(re.search(r'class="back" href="([^"]+)"', results.text)[1]))
            assert picker.context["method"] == "b10"
            wdc_href = unescape(re.search(r'class="catalog-option" href="([^"]*catalog=wdc[^"]*)"', picker.text)[1])
            wdc = client.get(wdc_href)
            offer_href = unescape(re.search(r'class="offer-link" href="([^"]+)"', wdc.text)[1])
            selected = client.get(offer_href)
            assert selected.context["method"] == "b10"
            assert 'value="b10" selected' in selected.text


@pytest.mark.parametrize(("error", "hint"), [
    (FileNotFoundError("fixture"), "відсутні"),
    (ValueError("fixture"), "цілісності"),
    (AdaptiveLRCompatibilityError("fixture"), "несумісні"),
])
def test_b10_failure_preserves_other_engines(paths, monkeypatch, error, hint):
    def unavailable():
        raise error

    monkeypatch.setattr(web_app, "load_b10_scorer", unavailable)
    monkeypatch.setattr(web_app, "load_corrected_scorer", load_corrected_scorer)
    params = {"catalog": "wdc", "offer_id": "W1", "run": True}
    with TestClient(web_app.app) as http:
        response = http.get("/search", params=params | {"method": "b10"})
        assert response.status_code == 400
        assert hint in response.context["message"]
        assert response.context["results"] is None and "fixture" not in response.text
        assert 'value="b10"' not in response.text
        for method in ("renorm", "fixed", "adaptive-corrected"):
            working = http.get("/search", params=params | {"method": method})
            assert working.status_code == 200 and working.context["results"]


def test_parallel_b10_and_other_methods_reuse_engines_and_bundle(paths, monkeypatch):
    loaded = []

    def load_once():
        scorer = load_b10_scorer()
        loaded.append(scorer)
        return scorer

    monkeypatch.setattr(web_app, "load_b10_scorer", load_once)
    monkeypatch.setattr(web_app, "load_corrected_scorer", load_corrected_scorer)
    with TestClient(web_app.app) as http, no_fit():
        demos = web_app.app.state.catalogs.demos
        engines = {key: view.engines for key, view in demos.items()}
        assert len(loaded) == 1 and all(m["b10"].pair_scorer is loaded[0] for m in engines.values())
        params = [{"catalog": c, "offer_id": q, "method": m, "run": True}
                  for c, q in (("fpv", "A"), ("wdc", "W1")) for m in engines[c]]
        expected = [http.get("/search", params=p).context["results"] for p in params]
        with ThreadPoolExecutor(max_workers=6) as pool:
            responses = list(pool.map(lambda p: http.get("/search", params=p), params * 3))
        assert all(r.status_code == 200 for r in responses)
        assert [r.context["results"] for r in responses] == expected * 3
        assert len(loaded) == 1 and web_app.app.state.catalogs.demos is demos
