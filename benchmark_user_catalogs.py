"""Reproduce Task 10.3 operational measurements on isolated, synthetic catalogs."""

import argparse
import ctypes as ct
import json
import math
import os
import platform
import random
import re
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from functools import wraps
from hashlib import sha256
from html import unescape
from http.client import HTTPConnection
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from threading import Event, Thread
from time import monotonic, perf_counter_ns
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode, urlsplit


ROOT = Path(__file__).resolve().parent
SEED = 20261128
SIZES = (100, 1000, 2500, 5000)
METHODS = ("fixed", "renorm", "adaptive-corrected", "b10")
QUERIES, REPEATS = 40, 3
CANDIDATE_K, TOP_K = 20, 5
SAMPLE_SECONDS = .01
KINDS = ("kettle", "desk lamp", "vacuum cleaner", "coffee grinder", "air purifier", "toaster",
         "water filter", "desk fan", "rice cooker", "hand mixer", "food scale", "humidifier")
BRANDS = ("Aster", "Beril", "Cedar", "Dorian", "Elara", "Fawn", "Garnet", "Helio", "Iona", "Juniper")
WORDS = tuple(("quiet ceramic compact modular travel kitchen desk office washable automatic manual "
               "filter adjustable digital timer adapter switch chamber matte removable intake indicator "
               "steel housing cable control handle capacity low power reservoir black ivory red silver "
               "stand guard ventilation dual airflow grip container nozzle surface temperature plate "
               "rechargeable outlet insert panel reusable soft insulated warming volume setting").split())
SCORE = re.compile(rb'<div class="score"><small>[^<]*</small><strong>([0-9.]+)</strong>')
COMPARE_LINK = re.compile(rb'class="compare-action"\s+href="([^"]+)"')


class ProcessMemory(ct.Structure):
    _fields_ = [("cb", ct.c_ulong), ("faults", ct.c_ulong)] + [(name, ct.c_size_t) for name in (
        "peak_working_set", "working_set", "peak_paged", "paged", "peak_non_paged", "non_paged",
        "pagefile", "peak_pagefile",
    )]


class PhysicalMemory(ct.Structure):
    _fields_ = [("length", ct.c_ulong), ("load", ct.c_ulong)] + [(name, ct.c_ulonglong) for name in (
        "total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended",
    )]


def memory_reader():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    psapi = ct.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ct.c_void_p
    process = kernel.GetCurrentProcess()
    read = psapi.GetProcessMemoryInfo
    read.argtypes = (ct.c_void_p, ct.POINTER(ProcessMemory), ct.c_ulong)
    read.restype = ct.c_int

    def working_set():
        counts = ProcessMemory()
        counts.cb = ct.sizeof(counts)
        if not read(process, ct.byref(counts), counts.cb):
            raise ct.WinError(ct.get_last_error())
        return counts.working_set

    physical = PhysicalMemory()
    physical.length = ct.sizeof(physical)
    kernel.GlobalMemoryStatusEx.argtypes = (ct.POINTER(PhysicalMemory),)
    if not kernel.GlobalMemoryStatusEx(ct.byref(physical)):
        raise ct.WinError(ct.get_last_error())
    return working_set, physical


def elapsed_ms(start):
    return (perf_counter_ns() - start) / 1_000_000


def distribution(values):
    ordered = sorted(values)
    return {"n": len(ordered), "min": ordered[0], "median": statistics.median(ordered),
            "p95": ordered[math.ceil(.95 * len(ordered)) - 1], "max": ordered[-1]}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def generated_rows(size):
    rng = random.Random(SEED)
    rows = []
    for i in range(size):
        family = i // 4
        brand = BRANDS[family % len(BRANDS)]
        kind = KINDS[(family * 7 + family // len(BRANDS)) % len(KINDS)]
        model = f"{chr(65 + family % 26)}T{40000 + family}"
        # Shared family names plus distinct variant words, order, and listing codes.
        variant = rng.sample(WORDS, rng.randint(1, 5))
        parts = [brand, kind, model, *variant, f"code{i:06}"]
        if i % 2:
            parts[0:2] = parts[1::-1]
        title = " ".join(parts)
        if i == 0 or i % 23 == 0:
            title = ""
        if i == 1:
            title = "⟁⟡⟁⟡"
        if i == 2:
            title = "q"
        description = " ".join(rng.choices(WORDS, k=rng.randint(5, 65)))
        rows.append({"external_id": f"offer-{i:06}", "title": title,
                     "brand": "" if i % 7 == 0 else brand,
                     "description": "" if i % 5 == 0 else description,
                     "source": f"Demo shop {(i % 8) + 1}" if i % 17 else "",
                     "price": f"{30 + rng.randrange(1700)}.50", "currency": "UAH",
                     "attributes": {"finish": rng.choice(WORDS), "specification": f"{i % 12 + 1} units"}})
    return rows


def profile_rows(rows):
    return {"rows": len(rows), "sources": len({row["source"] for row in rows if row["source"]}),
            "missing": {key: sum(not row[key] for row in rows) for key in ("title", "description", "brand", "source")},
            "title_chars": distribution([len(row["title"]) for row in rows]),
            "description_chars": distribution([len(row["description"]) for row in rows]),
            "attributes": distribution([len(row["attributes"]) for row in rows]),
            "attribute_value_chars": distribution([len(value) for row in rows for value in row["attributes"].values()])}


def long_upload(importer):
    rng = random.Random(SEED + 1)
    rows = []
    body_bytes = 2

    def text_at_limit(length):
        return " ".join(rng.choices(WORDS, k=length)).strip()[:length].rstrip()

    for i in range(importer.MAX_IMPORT_RECORDS):
        prefix = f"Aster kettle TK{i:06} "
        row = {"external_id": f"heavy-{i:06}", "source": f"Demo shop {1 + i % 8}", "brand": "Aster",
               "title": prefix + text_at_limit(importer.FIELD_LENGTHS["title"] - len(prefix)),
               "description": text_at_limit(importer.FIELD_LENGTHS["description"]),
               "attributes": {f"attribute-{j:02}": text_at_limit(importer.MAX_ATTRIBUTE_VALUE)
                              for j in range(importer.MAX_ATTRIBUTES)}}
        added_bytes = len(canonical(row)) + bool(rows)
        if body_bytes + added_bytes > importer.MAX_FILE_BYTES:
            break
        rows.append(row)
        body_bytes += added_bytes
    body = canonical(rows)
    assert len(body) == body_bytes
    padding = importer.MAX_FILE_BYTES - len(body)
    return rows, body + b" " * padding, padding


@contextmanager
def server(web, uvicorn, db_path, working_set):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        runtime = {"USER_CATALOG_DB_PATH": str(db_path), "WEB_LOCAL_PORT": str(port)}
        with patch.dict(os.environ, runtime):
            service = uvicorn.Server(uvicorn.Config(web.app, host="127.0.0.1", port=port, workers=1,
                                                    log_level="warning", timeout_keep_alive=60))
            started = perf_counter_ns()
            thread = Thread(target=service.run, kwargs={"sockets": [listener]})
            thread.start()
            try:
                deadline = monotonic() + 180
                while not service.started and thread.is_alive() and monotonic() < deadline:
                    thread.join(.01)
                if not service.started:
                    raise RuntimeError("Local Uvicorn lifespan failed to start")
                startup = {"ms": elapsed_ms(started), "working_set_bytes": working_set()}
                with closing(HTTPConnection("127.0.0.1", port, timeout=180)) as http:
                    headers = {"Origin": origin, "X-CSRF-Token": web.app.state.csrf,
                               "Content-Type": "application/json"}

                    def request(method, path, body=None):
                        start = perf_counter_ns()
                        http.request(method, path, body, headers=headers if method == "POST" else {})
                        response = http.getresponse()
                        payload = response.read()
                        return response.status, payload, elapsed_ms(start)

                    yield request, startup
            finally:
                service.should_exit = True
                thread.join(180)
                if thread.is_alive():
                    raise RuntimeError("Local Uvicorn did not shut down")
                if hasattr(web.app.state, "catalogs"):
                    del web.app.state.catalogs


@contextmanager
def phase_timings(web, views, store_class, working_set):
    phases = {}

    def probe(name, original):
        @wraps(original)
        def wrapped(*args, **kwargs):
            if name != "snapshot":
                start = perf_counter_ns()
                result = original(*args, **kwargs)
                phases[name + "_ms"] = elapsed_ms(start)
                return result

            stop = Event()
            samples = [working_set()]

            def sample():
                while not stop.wait(SAMPLE_SECONDS):
                    samples.append(working_set())

            sampler = Thread(target=sample)
            sampler.start()
            try:
                start = perf_counter_ns()
                result = original(*args, **kwargs)
                phases["snapshot_ms"] = elapsed_ms(start)
                return result
            finally:
                stop.set()
                sampler.join()
                samples.append(working_set())
                phases["snapshot_working_set_bytes"] = {"before": samples[0], "after": samples[-1],
                                                       "sampled_max": max(samples), "samples": len(samples)}
        return wrapped

    with (patch.object(web, "parse_catalog", probe("parse", web.parse_catalog)),
          patch.object(store_class, "prepare_import", probe("prepare", store_class.prepare_import)),
          patch.object(views, "build_snapshot", probe("snapshot", views.build_snapshot)),
          patch.object(store_class, "confirm_import", probe("confirm", store_class.confirm_import))):
        yield phases


def expect(result, code):
    status, body, timing = result
    if status != code:
        raise AssertionError(f"Expected {code}, got {status}: {body[:240]!r}")
    return body, timing


def create(request, name):
    body, _ = expect(request("POST", "/catalogs", canonical({"name": name})), 201)
    return json.loads(body)["catalog"]["id"]


def import_path(key, revision):
    return f"/catalogs/{key}/import?revision={revision}"


def measure_import(runtime, request, key, revision, rows, data, *, duplicates=0):
    web, views, store_class, working_set = runtime
    before = working_set()
    with phase_timings(web, views, store_class, working_set) as phases:
        body, total = expect(request("POST", import_path(key, revision), data), 200)
    response = json.loads(body)
    assert response["added"] == rows - duplicates and response["duplicates"] == duplicates
    assert response["stats"]["revision"] == revision + (rows != duplicates)
    assert ("snapshot_ms" in phases) == (rows != duplicates)
    return {"rows": rows, "payload_bytes": len(data), "payload_sha256": sha256(data).hexdigest(),
            "working_set_before_bytes": before, "working_set_after_bytes": working_set(),
            **phases, "http_total_ms": total, "result": response}


def search_path(key, query, method):
    return "/search?" + urlencode({"catalog": key, "offer_id": query, "method": method, "run": "true",
                                 "candidate_k": CANDIDATE_K, "top_k": TOP_K})


def check_html(body, expected):
    links = (parse_qs(urlsplit(unescape(link.decode())).query)["compare_to"][0]
             for link in COMPARE_LINK.findall(body))
    rows = list(zip(links, (score.decode() for score in SCORE.findall(body)), strict=True))
    assert rows == [(row.offer.offer_id, f"{row.similarity_score:.6f}") for row in expected]


def representation(snapshot, results):
    # Fresh databases generate new UUIDs. Compare external IDs within tied score groups.
    values = [(snapshot.external_ids[row.offer.offer_id], round(row.similarity_score, 12),
               round(row.retrieval_score, 12)) for row in results]
    return sorted(values, key=lambda row: (-row[1], -row[2], row[0]))


def measure_search(request, view):
    assert tuple(sorted(view.engines)) == tuple(sorted(METHODS)), "All requested verified modes are required"
    ids = {external_id: offer_id for offer_id, external_id in view.external_ids.items()}
    ranked = sorted(ids, key=lambda id: sha256(f"{SEED}:query:{id}".encode()).digest())
    retriever = view.engines["renorm"]
    # Exclude zero-pool queries from the main timing distribution.
    queries = list(islice((ids[id] for id in ranked if retriever.retrieve(ids[id], CANDIDATE_K)), QUERIES))
    assert len(queries) == QUERIES
    first_http = {}
    for method, engine in view.engines.items():
        for i, query in enumerate(queries[:3]):
            expected = engine.search(query, CANDIDATE_K, TOP_K)
            body, timing = expect(request("GET", search_path(view.catalog.id, query, method)), 200)
            check_html(body, expected)
            if i == 0:
                first_http[method] = timing

    samples = {method: defaultdict(list) for method in METHODS}
    signatures = {method: {} for method in METHODS}
    for repeat in range(REPEATS):
        for query in queries:
            methods = METHODS[repeat:] + METHODS[:repeat]
            for method in methods:
                engine = view.engines[method]
                timings = samples[method]
                start = perf_counter_ns()
                pool = engine.retrieve(query, CANDIDATE_K)
                timings["retrieval_ms"].append(elapsed_ms(start))
                start = perf_counter_ns()
                split = engine.rank_candidates(view.offers[query], pool, top_k=TOP_K)
                timings["ranking_ms"].append(elapsed_ms(start))
                start = perf_counter_ns()
                combined = engine.search(query, CANDIDATE_K, TOP_K)
                timings["core_ms"].append(elapsed_ms(start))
                body, response_time = expect(request("GET", search_path(view.catalog.id, query, method)), 200)
                timings["http_ms"].append(response_time)
                assert split == combined
                check_html(body, combined)
                external_id = view.external_ids[query]
                signature = representation(view, combined)
                if repeat:
                    assert signatures[method][external_id] == signature
                else:
                    signatures[method][external_id] = signature

    edge_cases = {}
    for name, external_id in (("empty_title", "offer-000000"), ("isolated_title", "offer-000001"),
                              ("one_character_title", "offer-000002")):
        query = ids[external_id]
        assert not retriever.retrieve(query, CANDIDATE_K)
        start = perf_counter_ns()
        result = retriever.search(query, CANDIDATE_K, TOP_K)
        core = elapsed_ms(start)
        body, response = expect(request("GET", search_path(view.catalog.id, query, "renorm")), 200)
        assert not result and not COMPARE_LINK.search(body)
        edge_cases[name] = {"candidate_pool": 0, "http_status": 200, "core_ms": core, "http_ms": response}

    return {"external_query_ids": [view.external_ids[query] for query in queries],
            "first_sample_http_ms": first_http, "edge_cases": edge_cases,
            "methods": {method: {metric: distribution(values) for metric, values in timings.items()}
                        for method, timings in samples.items()},
            "results_sha256": {method: digest(rows) for method, rows in signatures.items()}}


def verify_restart(request, view, query_ids):
    ids = {external_id: offer_id for offer_id, external_id in view.external_ids.items()}
    traces = {}
    for method, engine in view.engines.items():
        for identifier in query_ids[:3]:
            query = ids[identifier]
            expected = engine.search(query, CANDIDATE_K, TOP_K)
            body, _ = expect(request("GET", search_path(view.catalog.id, query, method)), 200)
            check_html(body, expected)
            traces[method, identifier] = (query, [(row.offer.offer_id, row.similarity_score, row.retrieval_score)
                                                   for row in expected])
    assert len(traces) == 3 * len(METHODS)
    return traces


def run_size(runtime, uvicorn, importer, workdir, size):
    web, _, _, working_set = runtime
    db = workdir / f"catalog-{size}.sqlite3"
    rows = generated_rows(size)
    batches = [rows[i:i + importer.MAX_IMPORT_RECORDS] for i in range(0, size, importer.MAX_IMPORT_RECORDS)]
    payloads = [canonical(batch) for batch in batches]
    report = {"data": profile_rows(rows), "data_sha256": digest(rows), "imports": []}
    with server(web, uvicorn, db, working_set) as (request, startup):
        report["startup_empty"] = startup
        key = create(request, f"Synthetic {size}")
        report["working_set_after_empty_creation_bytes"] = working_set()
        for index, (batch, payload) in enumerate(zip(batches, payloads, strict=True)):
            report["imports"].append(measure_import(runtime, request, key, index, len(batch), payload))
        report["sqlite_bytes"] = db.stat().st_size
        report["total_import_ms"] = sum(batch["http_total_ms"] for batch in report["imports"])
        report["repeat_import"] = measure_import(runtime, request, key, len(batches), len(batches[-1]),
                                                payloads[-1], duplicates=len(batches[-1]))
        report["search"] = measure_search(request, web.app.state.catalogs.get(key))
        query_ids = report["search"]["external_query_ids"]
        traces = verify_restart(request, web.app.state.catalogs.get(key), query_ids)
        if size == importer.MAX_CATALOG_OFFERS:
            extra = canonical([{"external_id": "another-offer"}])
            expect(request("POST", import_path(key, len(batches)), extra), 413)
            expect(request("POST", import_path(key, len(batches)), canonical(rows[:2001])), 413)

    with server(web, uvicorn, db, working_set) as (request, restart):
        assert verify_restart(request, web.app.state.catalogs.get(key), query_ids) == traces
        report["restart"] = restart | {"searches_matched": len(traces)}
        if size == importer.MAX_CATALOG_OFFERS:
            second = create(request, "Second full catalog")
            max_imports = [measure_import(runtime, request, second, index, len(batch), payload)
                           for index, (batch, payload) in enumerate(zip(batches, payloads, strict=True))]
            blanks = [create(request, f"Empty {i}") for i in range(importer.MAX_CATALOGS - 2)]
            expect(request("POST", "/catalogs", canonical({"name": "Above limit"})), 413)
            expect(request("POST", import_path(blanks[0], 0), extra), 413)
            registered = [v for v in web.app.state.catalogs.snapshots().values() if v.user_owned]
            assert len(registered) == importer.MAX_CATALOGS
            assert sum(v.stats.offers for v in registered) == importer.MAX_TOTAL_OFFERS
            del registered
            assert verify_restart(request, web.app.state.catalogs.get(key), query_ids) == traces
            verify_restart(request, web.app.state.catalogs.get(second), query_ids)
            report["limits"] = {"offers_per_catalog": size, "offers_total": importer.MAX_TOTAL_OFFERS,
                                "catalogs": importer.MAX_CATALOGS, "extra_record_per_catalog_http": 413,
                                "2001_rows_http": 413, "extra_catalog_http": 413, "extra_record_global_http": 413,
                                "working_set_bytes": working_set(), "sqlite_bytes": db.stat().st_size,
                                "second_catalog_imports": max_imports, "ready_searches": 2 * len(traces)}
        else:
            expect(request("POST", f"/catalogs/{key}/delete", canonical({"revision": len(batches)})), 204)
            report["working_set_after_delete_bytes"] = working_set()
    if size == importer.MAX_CATALOG_OFFERS:
        with server(web, uvicorn, db, working_set) as (request, restart):
            assert verify_restart(request, web.app.state.catalogs.get(key), query_ids) == traces
            assert len(verify_restart(request, web.app.state.catalogs.get(second), query_ids)) == len(traces)
            report["limits"]["restart"] = restart | {"searches_verified": 2 * len(traces)}
            expect(request("POST", f"/catalogs/{key}/delete", canonical({"revision": len(batches)})), 204)
            report["working_set_after_delete_bytes"] = working_set()
    return report


def run_long(runtime, uvicorn, importer, workdir):
    web, _, _, working_set = runtime
    db = workdir / "long.sqlite3"
    rows, body, padding = long_upload(importer)
    with server(web, uvicorn, db, working_set) as (request, _):
        key = create(request, "Long text upload")
        expect(request("POST", import_path(key, 0), body + b" "), 413)
        accepted = measure_import(runtime, request, key, 0, len(rows), body)
        assert accepted["payload_bytes"] == importer.MAX_FILE_BYTES
        view = web.app.state.catalogs.get(key)
        queries = [row["external_id"] for row in rows[:3]]
        assert len(verify_restart(request, view, queries)) == len(queries) * len(METHODS)
        return {"data": profile_rows(rows), "data_sha256": digest(rows), "413_at_bytes": len(body) + 1,
                "padding_bytes": padding, "sqlite_bytes": db.stat().st_size, "accepted_import": accepted}


def functional_signature(report):
    sizes = {}
    for size, row in report["sizes"].items():
        search = row["search"]
        signatures = {"data_sha256": row["data_sha256"], "payload_sha256": [i["payload_sha256"] for i in row["imports"]],
                      "import_results": [i["result"] for i in row["imports"]] + [row["repeat_import"]["result"]],
                      "queries": search["external_query_ids"], "results_sha256": search["results_sha256"],
                      "cases": {key: value["candidate_pool"] for key, value in search["edge_cases"].items()},
                      "checks_after_restart": row["restart"]["searches_matched"]}
        if "limits" in row:
            signatures["limit_statuses"] = {key: value for key, value in row["limits"].items() if key.endswith("_http")}
        sizes[str(size)] = signatures
    return {"config": report["config"], "sizes": sizes, "demo_inputs": report["demo_inputs"],
            "long_upload_sha256": report["long_upload"]["accepted_import"]["payload_sha256"],
            "long_upload_result": report["long_upload"]["accepted_import"]["result"]}


def main():
    global METHODS
    import winreg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON output for this run")
    parser.add_argument("--reference", type=Path, help="Previous run for input and functional parity checks")
    parser.add_argument("--include-ca-b10", action="store_true", help="Measure all five application methods")
    args = parser.parse_args()
    if args.include_ca_b10:
        METHODS = (*METHODS, "ca-b10")
    working_set, physical = memory_reader()
    before_imports = working_set()
    os.chdir(ROOT)
    import uvicorn
    import catalog_import
    import web_app
    import web_catalogs
    from user_catalog_store import UserCatalogStore

    runtime = (web_app, web_catalogs, UserCatalogStore, working_set)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as cpu:
        cpu_name = winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()
    report = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": {"seed": SEED, "sizes": SIZES, "methods": METHODS, "workers": 1,
                   "queries": QUERIES, "repeats": REPEATS, "candidate_k": CANDIDATE_K, "top_k": TOP_K,
                   "working_set_sample_ms": SAMPLE_SECONDS * 1000,
                   "http_transport": "Uvicorn loopback, HTTP/1.1 keep-alive", "http_keep_alive_seconds": 60,
                   "p95": "nearest rank ceil(0.95 * n), one-based"},
        "environment": {"cpu": cpu_name, "logical_processors": os.cpu_count(), "os": platform.platform(),
                        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
                        "physical_total_bytes": physical.total, "physical_available_bytes": physical.available,
                        "dependencies": {name: version(name) for name in (
                            "numpy", "scipy", "pandas", "scikit-learn", "joblib", "fastapi", "starlette", "uvicorn", "Jinja2",
                        )}},
        "working_set_before_application_import_bytes": before_imports,
        "working_set_after_application_import_bytes": working_set(), "sizes": {}, "demo_inputs": {},
    }
    for key, (_, env_name, relative, _) in web_app.CATALOGS.items():
        path = ROOT / relative
        os.environ[env_name] = str(path)
        report["demo_inputs"][key] = {"path": relative, "sha256": sha256(path.read_bytes()).hexdigest()}
    os.environ.pop("B10_BUNDLE_PATH", None)
    with tempfile.TemporaryDirectory(prefix="benchmark-user-catalogs-") as scratch:
        directory = Path(scratch)
        if args.include_ca_b10:
            from ca_b10_runtime import BUNDLE, CA_B10_BUNDLE_ENV

            bundle = Path(os.environ.get(CA_B10_BUNDLE_ENV) or BUNDLE)
            report["ca_b10_bundle_sha256"] = sha256(bundle.read_bytes()).hexdigest()
        else:
            os.environ["CA_B10_BUNDLE_PATH"] = str(directory / "disabled.joblib")
        for size in SIZES:
            report["sizes"][size] = run_size(runtime, uvicorn, catalog_import, directory, size)
            print(f"{size}: import, query benchmarks, restart and resource checks completed", flush=True)
        report["long_upload"] = run_long(runtime, uvicorn, catalog_import, directory)
    signature = functional_signature(report)
    report["functional_sha256"] = digest(signature)
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        report["reference"] = {"functional_sha256": reference["functional_sha256"],
                               "matches": canonical(signature) == canonical(functional_signature(reference))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    if args.reference and not report["reference"]["matches"]:
        raise RuntimeError(f"Functional signature differs from {args.reference}")
    print(f"Long upload completed. Summary: {args.output}", flush=True)


if __name__ == "__main__":
    main()
