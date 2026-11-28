"""Validate canonical user catalog uploads before any database operation."""

from __future__ import annotations

import csv
import io
import ipaddress
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from matching import norm
from product_catalog import ProductOffer, _annotation_field


MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_IMPORT_RECORDS = 2000
MAX_CATALOG_OFFERS = 5000
MAX_CATALOGS = 10
MAX_TOTAL_OFFERS = 10000
MAX_CATALOG_NAME = 128
MAX_ATTRIBUTES = 20
MAX_ATTRIBUTE_KEY = 64
MAX_ATTRIBUTE_VALUE = 512

FIELD_LENGTHS = {
    "external_id": 128, "title": 512, "description": 4096, "brand": 128,
    "source": 128, "url": 2048, "price": 32, "currency": 3,
}
_DECIMAL = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_CURRENCY = re.compile(r"[A-Za-z]{3}")
_HOST_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_BAD_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_URL_FORBIDDEN = re.compile(r'[\s\\"<>^`{|}]')
_CSV_CELL = r'(?:"(?:[^"]|"")*+"|[^",\r\n]*+)'
_CSV_ROW = re.compile(rf'{_CSV_CELL}(?:,{_CSV_CELL})*+')


class CatalogImportError(ValueError):
    def __init__(self, location: str, field_name: str, reason: str):
        self.location = location
        self.field_name = field_name
        super().__init__(f"{location}, {field_name}: {reason}")


class CatalogImportLimit(CatalogImportError):
    """The upload exceeds a file or record count limit."""


@dataclass(frozen=True, slots=True)
class ImportRecord:
    external_id: str
    title: str
    description: str
    brand: str
    source: str
    url: str
    price: str
    currency: str
    technical_attributes: tuple[tuple[str, str], ...]
    location: str = field(compare=False)

    @property
    def key(self) -> tuple[str, str]:
        return norm(self.source), self.external_id

    def to_offer(self, offer_id: str) -> ProductOffer:
        return ProductOffer(
            offer_id=offer_id, title=self.title, description=self.description,
            brand=self.brand, source=self.source, url=self.url,
            attributes={key: value for key, value in (
                ("price", self.price), ("priceCurrency", self.currency)
            ) if value},
            technical_attributes=dict(self.technical_attributes),
        )


def _text(value: object, location: str, name: str, limit: int) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        raise CatalogImportError(location, name, "nonfinite numbers are invalid")
    if not isinstance(value, str):
        raise CatalogImportError(location, name, "expected a string or null")
    allowed = "\r\n\t" if name == "description" else ""
    if any(unicodedata.category(char) in {"Cc", "Cs"} and char not in allowed for char in value):
        raise CatalogImportError(location, name, "invalid control character or Unicode surrogate")
    normalized = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(normalized) > limit:
        raise CatalogImportError(location, name, f"maximum length is {limit} characters")
    return normalized


def validate_catalog_name(value: str) -> str:
    name = _text(value, "catalog", "name", MAX_CATALOG_NAME)
    if not name:
        raise CatalogImportError("catalog", "name", "required nonempty string")
    return name


def _reserved(name: str) -> bool:
    key = norm(name).replace("-", "_").replace(" ", "_")
    return _annotation_field(key) or key == "review_notes" or key.startswith("qrel")


def _check_field(name: str, location: str) -> None:
    if _reserved(name):
        raise CatalogImportError(location, name, "reserved search annotation")
    if name not in FIELD_LENGTHS:
        raise CatalogImportError(location, name, "unknown canonical field")


def _attribute_key(name: str, location: str) -> str:
    key = _text(name, location, f"attributes.{name}", MAX_ATTRIBUTE_KEY)
    if not key or _reserved(key):
        raise CatalogImportError(location, f"attributes.{name}", "empty key or reserved search annotation")
    return key


def _validate_url(value: str, location: str) -> None:
    try:
        parts = urlsplit(value)
        host = parts.hostname
        if (
            parts.scheme not in {"http", "https"} or not host or "@" in parts.netloc
            or parts.netloc.endswith(":") or parts.port == 0
            or _URL_FORBIDDEN.search(value) or _BAD_ESCAPE.search(value)
        ):
            raise ValueError
        if parts.netloc.startswith("["):
            after_bracket = parts.netloc.partition("]")[2]
            if "%" in host or (after_bracket and not after_bracket.startswith(":")):
                raise ValueError
            ipaddress.IPv6Address(host)
        else:
            host = host.encode("idna").decode("ascii").removesuffix(".")
            labels = host.split(".")
            if len(host) > 253 or any(not _HOST_LABEL.fullmatch(label) for label in labels):
                raise ValueError
            if len(labels) > 1 and labels[-1].isdigit():
                ipaddress.IPv4Address(host)
    except (ValueError, UnicodeError):
        raise CatalogImportError(
            location, "url", "expected absolute HTTP(S) URL with a valid host and port and without credentials",
        ) from None


def _record(row: dict, attributes: dict, location: str, default_source: str) -> ImportRecord:
    values = {key: _text(row.get(key), location, key, limit) for key, limit in FIELD_LENGTHS.items()}
    if not values["external_id"]:
        raise CatalogImportError(location, "external_id", "required nonempty string")
    values["source"] = values["source"] or default_source
    if values["url"]:
        _validate_url(values["url"], location)
    if values["price"] and not _DECIMAL.fullmatch(values["price"]):
        raise CatalogImportError(location, "price", "expected a nonnegative decimal string")
    if values["currency"] and not _CURRENCY.fullmatch(values["currency"]):
        raise CatalogImportError(location, "currency", "expected a three-letter currency code")
    values["currency"] = values["currency"].upper()
    if len(attributes) > MAX_ATTRIBUTES:
        raise CatalogImportError(location, "attributes", f"maximum is {MAX_ATTRIBUTES} attributes")
    cleaned = {}
    for name, value in attributes.items():
        key = _attribute_key(name, location)
        if key in cleaned:
            raise CatalogImportError(location, f"attributes.{name}", "duplicate attribute key")
        cleaned[key] = _text(value, location, f"attributes.{name}", MAX_ATTRIBUTE_VALUE)
    return ImportRecord(**values, technical_attributes=tuple(
        (key, value) for key, value in sorted(cleaned.items()) if value
    ), location=location)


def _csv_records(text: str, default_source: str) -> tuple[ImportRecord, ...]:
    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream, strict=True)
    location = "CSV line 1"

    def read_row() -> list[str] | None:
        start = stream.tell()
        row = next(reader, None)
        # csv.reader(strict=True) permits literal quotes in unquoted fields.
        raw = text[start:stream.tell()].rstrip("\r\n")
        if '"' in raw and not _CSV_ROW.fullmatch(raw):
            raise CatalogImportError(location, "CSV", "unexpected quote in an unquoted field")
        return row

    try:
        header = read_row() or []
        if "external_id" not in header:
            raise CatalogImportError(location, "external_id", "required CSV column")
        fields = set()
        attribute_columns = {}
        for index, name in enumerate(header):
            if name.startswith("attr."):
                key = _attribute_key(name[5:], location)
                canonical = f"attr.{key}"
                attribute_columns[index] = key
            else:
                _check_field(name, location)
                canonical = name
            if canonical in fields:
                raise CatalogImportError(location, name, "duplicate CSV header")
            fields.add(canonical)
        if len(attribute_columns) > MAX_ATTRIBUTES:
            raise CatalogImportError(location, "attributes", f"maximum is {MAX_ATTRIBUTES} attributes")
        records = []
        while True:
            location = f"CSV line {reader.line_num + 1}"
            row = read_row()
            if row is None:
                return tuple(records)
            if not row:
                continue
            if len(records) == MAX_IMPORT_RECORDS:
                raise CatalogImportLimit(location, "record", f"maximum is {MAX_IMPORT_RECORDS} records")
            if len(row) != len(header):
                name = header[len(row)] if len(row) < len(header) else f"column {len(header) + 1}"
                raise CatalogImportError(location, name, "CSV row width differs from the header")
            attributes = {key: row[index] for index, key in attribute_columns.items()}
            records.append(_record(dict(zip(header, row, strict=True)), attributes, location, default_source))
    except csv.Error as exc:
        raise CatalogImportError(location, "CSV", str(exc)) from None


class _JSONObject(list):
    """Keep original key pairs until the record location is available."""


def _object(value: object, location: str, name: str) -> dict:
    if not isinstance(value, _JSONObject):
        raise CatalogImportError(location, name, "expected a JSON object")
    result = {}
    for key, item in value:
        if key in result:
            field_name = f"attributes.{key}" if name == "attributes" else key
            raise CatalogImportError(location, field_name, "duplicate JSON key")
        result[key] = item
    return result


def _json_records(text: str, default_source: str) -> tuple[ImportRecord, ...]:
    try:
        # All canonical scalar values are strings. Preserve only the type of numbers.
        data = json.loads(text, object_pairs_hook=_JSONObject, parse_int=lambda _: 0)
    except json.JSONDecodeError as exc:
        raise CatalogImportError(f"JSON line {exc.lineno}", "JSON", exc.msg) from None
    except RecursionError:
        raise CatalogImportError("file", "JSON", "excessive nesting") from None
    if type(data) is not list:
        raise CatalogImportError("file", "JSON", "expected an array of offers")
    if len(data) > MAX_IMPORT_RECORDS:
        raise CatalogImportLimit(f"JSON record {MAX_IMPORT_RECORDS + 1}", "record", f"maximum is {MAX_IMPORT_RECORDS} records")
    records = []
    for index, value in enumerate(data, 1):
        location = f"JSON record {index}"
        row = _object(value, location, "record")
        attributes = row.pop("attributes", None)
        for name in row:
            _check_field(name, location)
        attrs = {} if attributes is None else _object(attributes, location, "attributes")
        records.append(_record(row, attrs, location, default_source))
    return tuple(records)


def parse_catalog(data: bytes | bytearray, format: str, *, default_source: str = "") -> tuple[ImportRecord, ...]:
    """Parse a complete CSV or JSON upload into immutable canonical records."""
    if format not in {"csv", "json"}:
        raise CatalogImportError("file", "format", "expected csv or json")
    if len(data) > MAX_FILE_BYTES:
        raise CatalogImportLimit("file", "size", f"maximum is {MAX_FILE_BYTES} bytes")
    source = _text(default_source, "import options", "source", FIELD_LENGTHS["source"])
    try:
        decoded = data.decode("utf-8-sig" if format == "csv" else "utf-8")
    except UnicodeDecodeError as exc:
        line = len(re.findall(rb"\r\n|\r|\n", exc.object[:exc.start])) + 1
        raise CatalogImportError(f"line {line}", "encoding", "invalid UTF-8") from None
    records = _csv_records(decoded, source) if format == "csv" else _json_records(decoded, source)
    if not records:
        raise CatalogImportError("file", "record", "expected at least one offer")
    return records
