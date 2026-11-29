"""Local query-by-example web interface over the shared SearchEngine."""

import logging
import os
import re
import secrets
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from adaptive_lr_runtime import AdaptiveLRCompatibilityError, load_b10_scorer
from ca_b10_runtime import CAB10CompatibilityError, load_ca_b10_model
from catalog_import import FIELD_LENGTHS, MAX_FILE_BYTES, CatalogImportError, CatalogImportLimit, parse_catalog
from frozen_v1_runtime import load_corrected_scorer
from matching import norm
from product_catalog import ProductOffer, load_fpv_catalog, load_wdc_catalog
from search_system import PairScorer
from user_catalog_store import (
    DEFAULT_DB_PATH, Catalog, CatalogImportConflict, CatalogLimitError, CatalogNotFound,
    CatalogSchemaError, StaleCatalogRevision, UserCatalogStore,
)
from web_catalogs import (
    STORE_UNAVAILABLE, CatalogRegistry, CatalogSnapshot, CatalogUnavailable, SnapshotBuildError,
    build_snapshot, demo_stats, unavailable_snapshot,
)


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
CATALOGS = {
    "fpv": ("FPV-двигуни", "FPV_CATALOG_PATH",
            "data/external/fpv_motors/fpv_motors_offers_pilot.csv", load_fpv_catalog),
    "wdc": ("WDC validation small", "WDC_CATALOG_PATH",
            "data/external/wdcproducts80cc20rnd000un_valid_small.json.gz", load_wdc_catalog),
}
METHODS = {
    "renorm": "Renormalization",
    "fixed": "Fixed Weighted",
    "adaptive-corrected": "Adaptive corrected v1",
    "b10": "Історична B10",
    "ca-b10": "CA-B10 · адаптивний пошук",
}
TECHNICAL_LABELS = {
    "family_model": "Серія / модель",
    "stator_code": "Код статора",
    "kv_rpm_per_volt": "KV (об/хв/В)",
    "voltage_s": "Живлення (S)",
    "units_in_listing": "Одиниць у пропозиції",
    "seller_sku": "Артикул",
}
LOOKUP_LIMIT = 12
CONTROL_BODY_LIMIT = 4096
CATALOG_PATTERN = r"^(?:fpv|wdc|usr-[0-9a-f]{32})$"
CATALOG_ID = Annotated[str, Query(pattern=CATALOG_PATTERN)]
METHOD = Literal["renorm", "fixed", "adaptive-corrected", "b10", "ca-b10"]
MAX_REVISION = 2**63 - 1
REVISION = Annotated[int, Field(ge=0, le=MAX_REVISION)]
IMPORT_TYPES = {"text/csv": "csv", "application/json": "json"}
TEMPLATE_FILES = ROOT / "docs" / "search_system" / "templates"
logger = logging.getLogger(__name__)


def load_scorers() -> tuple[dict[str, PairScorer], str]:
    scorers: dict[str, PairScorer] = {}
    b10_error = ""
    try:
        scorers["adaptive-corrected"] = load_corrected_scorer()
    except (ValueError, OSError) as error:
        logger.warning("Adaptive corrected is unavailable: %s", error)
    try:
        scorers["b10"] = load_b10_scorer()
    except FileNotFoundError as error:
        logger.warning("B10 is unavailable: %s", error)
        b10_error = "Файл пакета B10 або його конфігурація відсутні."
    except AdaptiveLRCompatibilityError as error:
        logger.warning("B10 is unavailable: %s", error)
        b10_error = "Поточні версії Python або бібліотек несумісні з пакетом B10."
    except (ValueError, OSError) as error:
        logger.warning("B10 is unavailable: %s", error)
        b10_error = "Пакет B10 не пройшов перевірку цілісності або сумісності."
    return scorers, b10_error


def load_registry() -> tuple[CatalogRegistry, str, str]:
    scorers, b10_error = load_scorers()
    ca_b10_model, ca_b10_error = None, ""
    try:
        ca_b10_model = load_ca_b10_model()
    except FileNotFoundError as error:
        logger.warning("CA-B10 is unavailable: %s", error)
        ca_b10_error = "Файл пакета CA-B10 або його маніфест відсутній."
    except CAB10CompatibilityError as error:
        logger.warning("CA-B10 is unavailable: %s", error)
        ca_b10_error = "Поточне середовище несумісне з пакетом CA-B10."
    except (ValueError, OSError) as error:
        logger.warning("CA-B10 is unavailable: %s", error)
        ca_b10_error = "Пакет CA-B10 не пройшов перевірку цілісності."
    demos: dict[str, CatalogSnapshot] = {}
    for key, (name, env_name, default_path, load_catalog) in CATALOGS.items():
        path = Path(os.environ.get(env_name) or ROOT / default_path)
        meta = Catalog(key, name, 0)
        try:
            offers = load_catalog(path)
            if not offers:
                raise ValueError("Empty demonstration catalog")
            demos[key] = build_snapshot(meta, offers, demo_stats(offers), scorers, ca_b10_model=ca_b10_model)
        except FileNotFoundError:
            demos[key] = unavailable_snapshot(meta, "Локальний файл відсутній.")
        except (ValueError, OSError) as error:
            logger.warning("Could not load catalog %s: %s", key, error)
            demos[key] = unavailable_snapshot(meta, "Не вдалося прочитати каталог. Перевірте файл і його формат.")

    try:
        store = UserCatalogStore(os.environ.get("USER_CATALOG_DB_PATH") or DEFAULT_DB_PATH)
    except (CatalogSchemaError, sqlite3.Error, OSError):
        logger.exception("Could not open user catalog storage")
        store = None
    return CatalogRegistry(demos, store, scorers, ca_b10_model=ca_b10_model), b10_error, ca_b10_error


@asynccontextmanager
async def lifespan(app: FastAPI):
    port = int(os.environ.get("WEB_LOCAL_PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("WEB_LOCAL_PORT must be between 1 and 65535")
    suffix = f":{port}" if port != 80 else ""
    app.state.local_hosts = {f"127.0.0.1{suffix}", f"localhost{suffix}"}
    app.state.csrf = secrets.token_urlsafe(32)
    app.state.catalogs, app.state.b10_error, app.state.ca_b10_error = await run_in_threadpool(load_registry)
    yield


def safe_url(value: str) -> str | None:
    if any(char.isspace() or ord(char) < 32 or char in "\\\x7f" for char in value):
        return None
    try:
        parts = urlsplit(value)
        if parts.scheme in {"http", "https"} and parts.hostname and parts.username is None:
            _ = parts.port  # urlsplit validates an explicit port when it is read.
            return value
    except ValueError:
        pass
    return None


def catalog_price(offer: ProductOffer) -> str:
    price_uah = offer.attributes.get("price_uah", "").strip()
    if price_uah:
        return f"{price_uah} грн"
    price = offer.attributes.get("price", "").strip()
    currency = offer.attributes.get("priceCurrency", "").strip()
    return " ".join(value for value in (price, currency) if value) if price else ""


def technical_labels(keys: Iterable[str]) -> list[tuple[str, str]]:
    return [(key, TECHNICAL_LABELS.get(key, key))
            for key in dict.fromkeys((*TECHNICAL_LABELS, *sorted(keys)))]


def comparison_rows(
    left: ProductOffer, right: ProductOffer, external_ids: Mapping[str, str] | None = None,
) -> list[tuple[str, str, str, str | None]]:
    same_source = bool(norm(left.source)) and norm(left.source) == norm(right.source)
    fields = [
        ("Назва", left.title, right.title, False),
        ("ID пропозиції", left.offer_id, right.offer_id, False),
        ("Бренд", left.brand, right.brand, True),
        ("Джерело", left.source, right.source, True),
    ]
    if external_ids is not None:
        fields.insert(2, ("Зовнішній ID", external_ids[left.offer_id], external_ids[right.offer_id], False))
    for key, label in technical_labels(left.technical_attributes.keys() | right.technical_attributes.keys()):
        left_value = left.technical_attributes.get(key, "")
        right_value = right.technical_attributes.get(key, "")
        if left_value.strip() or right_value.strip():
            fields.append((label, left_value, right_value, key != "seller_sku" or same_source))
    if external_ids is not None:
        for key, label in (("price", "Ціна в каталозі"), ("priceCurrency", "Валюта")):
            left_value, right_value = left.attributes.get(key, ""), right.attributes.get(key, "")
            if left_value or right_value:
                fields.append((label, left_value, right_value, False))
    else:
        left_price, right_price = catalog_price(left), catalog_price(right)
        if left_price or right_price:
            fields.append(("Ціна в каталозі", left_price, right_price, False))
    fields.append(("Опис", left.description, right.description, False))

    rows = []
    for label, left_value, right_value, comparable in fields:
        left_value, right_value = left_value.strip(), right_value.strip()
        state = None
        if not left_value or not right_value:
            state = "missing"
        elif comparable:
            state = "same" if left_value.casefold() == right_value.casefold() else "different"
        rows.append((label, left_value, right_value, state))
    return rows


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
templates = Jinja2Templates(directory=WEB / "templates")
templates.env.filters["safe_url"] = safe_url
templates.env.filters["catalog_price"] = catalog_price
templates.env.globals["technical_labels"] = technical_labels
templates.env.globals["method_names"] = METHODS


def render(request: Request, template: str, status_code: int = 200, **context):
    return templates.TemplateResponse(
        request=request, name=template, context=context, status_code=status_code,
    )


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, error: RequestValidationError):
    if request.method == "POST":
        return JSONResponse({"detail": "Перевірте параметри операції з каталогом."}, status_code=422)
    return render(request, "error.html", 422, message="Перевірте параметри пошуку та спробуйте ще раз.")


def local_host(request: Request) -> str | None:
    hosts = request.headers.getlist("host")
    if len(hosts) == 1 and hosts[0] in request.app.state.local_hosts:
        return hosts[0]
    return None


def mutation_registry(request: Request, catalog_id: str | None = None) -> CatalogRegistry:
    host = local_host(request)
    tokens = request.headers.getlist("x-csrf-token")
    if (
        not host or request.headers.getlist("origin") != [f"http://{host}"]
        or len(tokens) != 1 or not secrets.compare_digest(tokens[0].encode(), request.app.state.csrf.encode())
    ):
        raise HTTPException(403, "Оновіть сторінку каталогів у локальному застосунку й повторіть дію.")
    registry = request.app.state.catalogs
    if catalog_id in CATALOGS:
        raise HTTPException(403, "Демонстраційний каталог захищено від змін.")
    if catalog_id is not None and not re.fullmatch(CATALOG_PATTERN, catalog_id):
        raise HTTPException(404, "Каталог не знайдено.")
    if not registry.storage_available:
        raise HTTPException(503, STORE_UNAVAILABLE)
    return registry


def media_type(request: Request) -> str:
    values = request.headers.getlist("content-type")
    if len(values) != 1 or request.headers.get("content-encoding", "identity").lower() != "identity":
        raise HTTPException(415, "Непідтримуваний формат запиту.")
    return values[0].split(";", 1)[0].strip().lower()


async def bounded_body(request: Request, limit: int) -> bytearray:
    lengths = request.headers.getlist("content-length")
    if lengths:
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
            raise HTTPException(400, "Некоректна довжина тіла запиту.")
        declared = lengths[0].lstrip("0") or "0"
        if (len(declared), declared) > (len(str(limit)), str(limit)):
            raise HTTPException(413, "Перевищено допустимий розмір запиту.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "Перевищено допустимий розмір запиту.")
        body.extend(chunk)
    return body


class CreateCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str


class DeleteCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: REVISION


class ImportCatalogOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: REVISION
    default_source: Annotated[str, Field(max_length=FIELD_LENGTHS["source"])] = ""
    replace_existing: bool = False


async def control_body[Model: BaseModel](request: Request, model: type[Model]) -> Model:
    if media_type(request) != "application/json":
        raise HTTPException(415, "Для цієї дії потрібен JSON.")
    try:
        return model.model_validate_json(await bounded_body(request, CONTROL_BODY_LIMIT))
    except ValidationError as error:
        raise HTTPException(422, "Перевірте поля операції з каталогом.") from error


async def catalog_operation(operation, *args, **kwargs):
    try:
        return await run_in_threadpool(operation, *args, **kwargs)
    except CatalogNotFound as error:
        raise HTTPException(404, "Каталог не знайдено.") from error
    except StaleCatalogRevision as error:
        raise HTTPException(409, "Ревізія каталогу змінилася. Оновіть сторінку й повторіть дію.") from error
    except CatalogImportConflict as error:
        raise HTTPException(409, str(error)) from error
    except (CatalogLimitError, CatalogImportLimit) as error:
        raise HTTPException(413, str(error)) from error
    except CatalogImportError as error:
        raise HTTPException(422, str(error)) from error
    except CatalogUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except SnapshotBuildError as error:
        raise HTTPException(500, str(error)) from error
    except (sqlite3.Error, OSError) as error:
        logger.exception("User catalog storage operation failed")
        raise HTTPException(503, "Операція зі сховищем не вдалася. Оновіть сторінку й повторіть дію.") from error


@app.get("/catalogs", response_class=HTMLResponse)
def manage_catalogs(
    request: Request,
    catalog: Annotated[str | None, Query(pattern=CATALOG_PATTERN)] = None,
    method: METHOD = "renorm",
):
    if not local_host(request):
        return render(request, "error.html", 403, message="Відкрийте сторінку за локальною адресою застосунку.")
    registry = request.app.state.catalogs
    snapshots = registry.snapshots()
    selected = snapshots.get(catalog) if catalog else next((view for view in snapshots.values() if view.user_owned), None)
    if catalog and selected is None:
        return render(request, "error.html", 404, message="Каталог не знайдено.")
    response = render(request, "catalogs.html", snapshots=snapshots.values(), selected=selected,
                      storage_available=registry.storage_available, storage_notice=STORE_UNAVAILABLE,
                      csrf=request.app.state.csrf, method=method, catalog=catalog)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/catalogs/templates/{format}")
def download_catalog_template(format: str):
    if format not in IMPORT_TYPES.values():
        raise HTTPException(404, "Шаблон не знайдено.")
    media = "text/csv" if format == "csv" else "application/json"
    return FileResponse(TEMPLATE_FILES / f"catalog.{format}", media_type=media, filename=f"catalog.{format}")


@app.post("/catalogs", status_code=201)
async def create_catalog(request: Request):
    registry = mutation_registry(request)
    form = await control_body(request, CreateCatalog)
    view = await catalog_operation(registry.create, form.name)
    return {"catalog": view.catalog, "stats": view.stats}


@app.post("/catalogs/{catalog_id}/import")
async def import_catalog(request: Request, catalog_id: str):
    registry = mutation_registry(request, catalog_id)
    format = IMPORT_TYPES.get(media_type(request))
    if not format:
        raise HTTPException(415, "Завантажте CSV або JSON.")
    try:
        if len(request.query_params) != len(request.query_params.multi_items()):
            raise HTTPException(422, "Параметри імпорту не можуть повторюватися.")
        options = ImportCatalogOptions.model_validate(dict(request.query_params))
    except ValidationError as error:
        raise HTTPException(422, "Перевірте параметри імпорту.") from error
    body = await bounded_body(request, MAX_FILE_BYTES)
    records = await catalog_operation(parse_catalog, body, format, default_source=options.default_source)
    plan = await catalog_operation(registry.import_records, catalog_id, options.revision, records,
                                   replace_existing=options.replace_existing)
    return {"stats": plan.stats, "added": len(plan.added), "updated": len(plan.updated), "duplicates": plan.duplicates}


@app.post("/catalogs/{catalog_id}/delete", status_code=204)
async def delete_catalog(request: Request, catalog_id: str):
    registry = mutation_registry(request, catalog_id)
    form = await control_body(request, DeleteCatalog)
    await catalog_operation(registry.delete, catalog_id, form.revision)


@app.get("/", response_class=HTMLResponse)
def index(
    request: Request,
    catalog: Annotated[str | None, Query(pattern=CATALOG_PATTERN)] = None,
    q: Annotated[str, Query(max_length=256)] = "",
    method: str = "",
):
    catalogs = request.app.state.catalogs.snapshots()
    selected = catalog or next((key for key, snapshot in catalogs.items() if not snapshot.failed), None)
    snapshot = catalogs.get(selected)
    if catalog and snapshot is None:
        return render(request, "error.html", 404, message="Цей каталог недоступний.")
    offers = snapshot.offers if snapshot else {}
    external_ids = snapshot.external_ids if snapshot else {}
    q = q.strip()
    needle = q.casefold()

    def exact_id(offer: ProductOffer) -> bool:
        return needle == offer.offer_id.casefold() or bool(q and q == external_ids.get(offer.offer_id))

    matches = [
        offer for offer in offers.values()
        if needle in offer.title.casefold() or exact_id(offer)
    ]
    matches.sort(key=lambda offer: (not exact_id(offer),
                                    offer.title.casefold(), offer.offer_id))
    keep_method = snapshot and (snapshot.user_owned or method in {"b10", "ca-b10"})
    return render(
        request, "index.html", selected=selected, q=q, catalog=selected,
        method=method if keep_method and method in METHODS else "", snapshots=catalogs,
        snapshot=snapshot, external_ids=external_ids, offers=matches[:LOOKUP_LIMIT],
        count=len(offers), match_count=len(matches),
    )


@app.get("/search", response_class=HTMLResponse)
def search(
    request: Request,
    catalog: CATALOG_ID,
    offer_id: Annotated[str, Query(min_length=1, max_length=256)],
    q: Annotated[str, Query(max_length=256)] = "",
    run: bool = False,
    method: METHOD = "renorm",
    candidate_k: Annotated[int, Query(ge=1, le=100)] = 20,
    top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    other_sources_only: bool = False,
    compare_to: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    revision: Annotated[int | None, Query(ge=0, le=MAX_REVISION)] = None,
):
    snapshot = request.app.state.catalogs.get(catalog)
    if snapshot is None or snapshot.failed and not snapshot.user_owned:
        return render(request, "error.html", 404, message="Цей каталог недоступний.")
    if snapshot.failed:
        return render(request, "error.html", 503, message=snapshot.notice)
    methods, offers = snapshot.engines, snapshot.offers
    results_url = request.url.remove_query_params(["compare_to", "revision"])
    if compare_to is not None and snapshot.user_owned and revision != snapshot.catalog.revision:
        return render(request, "error.html", 409, message="Каталог змінився. Відкрийте актуальні результати пошуку.",
                      back_url=results_url, back_label="До актуальних результатів")
    offer = offers.get(offer_id)
    if offer is None:
        return render(request, "error.html", 404, message="Пропозицію з таким ID не знайдено.")

    if compare_to is not None:
        if not run:
            return render(request, "error.html", 400, message="Спочатку виконайте пошук відповідностей.",
                          back_url=results_url, back_label="До початкової пропозиції")
        if compare_to == offer_id or compare_to not in offers:
            return render(request, "error.html", 404, message="Цю пропозицію неможливо порівняти в обраному каталозі.",
                          back_url=results_url, back_label="До результатів")

    source = norm(offer.source)
    source_filter = bool(source) and any(norm(other.source) not in {"", source}
                                         for other in offers.values())
    message, status, results = "", 200, None
    b10_error = request.app.state.b10_error
    ca_b10_error = request.app.state.ca_b10_error
    if not methods:
        message, status = snapshot.notice, 409 if run else 200
    elif method not in methods:
        message = {
            "b10": f"Навчений адаптивний пошук недоступний. {b10_error}",
            "ca-b10": f"CA-B10 недоступна. {ca_b10_error}",
        }.get(method, "Обраний метод зараз недоступний.")
        status = 503 if snapshot.user_owned else 400
        method = "renorm"
    elif top_k > candidate_k:
        message, status = "Кількість результатів має бути не більшою за кількість кандидатів.", 400
    elif other_sources_only and not source_filter:
        message, status = "Для цієї пропозиції фільтр за іншими джерелами недоступний.", 400
    elif run:
        results = methods[method].search(
            offer_id, candidate_k=candidate_k, top_k=top_k, other_sources_only=other_sources_only,
        )
        if compare_to is not None:
            result = next((row for row in results if row.offer.offer_id == compare_to), None)
            if result is None:
                return render(request, "error.html", 404, message="Пропозиції немає в поточній видачі.",
                              back_url=results_url, back_label="До результатів")
            return render(
                request, "compare.html", offer=offer, result=result,
                rows=comparison_rows(offer, result.offer, snapshot.external_ids if snapshot.user_owned else None),
                results_url=results_url, method=method, catalog=catalog,
            )
    return render(
        request, "search.html", status, catalog=catalog, catalog_name=snapshot.catalog.name,
        offer=offer, q=q, methods=methods, method=method, results=results, message=message,
        b10_error=b10_error, ca_b10_error=ca_b10_error, snapshot=snapshot, external_ids=snapshot.external_ids,
        candidate_k=candidate_k, top_k=top_k, source_filter=source_filter,
        other_sources_only=other_sources_only, results_url=results_url,
    )
