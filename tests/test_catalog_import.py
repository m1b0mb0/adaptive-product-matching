import json
from pathlib import Path

import pytest

import catalog_import as importer
from catalog_import import CatalogImportError, parse_catalog


TEMPLATES = Path(__file__).resolve().parents[1] / "docs" / "search_system" / "templates"


def json_records(*records):
    return json.dumps(records, ensure_ascii=False).encode()


def test_templates_are_equivalent():
    from_csv = parse_catalog((TEMPLATES / "catalog.csv").read_bytes(), "csv")
    from_json = parse_catalog((TEMPLATES / "catalog.json").read_bytes(), "json")
    assert from_csv == from_json
    assert len(from_csv) == 2
    assert {record.external_id for record in from_csv} == {"0007"}
    assert len({record.key for record in from_csv}) == 2


def test_canonical_strings_bom_unicode_quoting_and_defaults():
    csv = (
        '\ufeffexternal_id,title,description,brand,source,url,price,currency,attr.Розмір,attr.code,attr.blank\r\n'
        ' 00A ,"Модуль, \"\"Січ\"\"","Перший\r\nДругий",,Ｓhop  One,,01.20,uah, 12 см ,001,\r\n'
        '00a,,,,,,,,,,\r\n'
    ).encode()
    equivalent = json_records(
        {"external_id": "00A", "title": 'Модуль, "Січ"', "description": "Перший\nДругий", "brand": None,
         "source": "Ｓhop  One", "price": "01.20", "currency": "UAH",
         "attributes": {"code": "001", "blank": None, "Розмір": "12 см"}},
        {"external_id": "00a"},
    )
    records = parse_catalog(csv, "csv", default_source="Fallback")
    assert records == parse_catalog(equivalent, "json", default_source="Fallback")
    assert records[0].key == ("shop one", "00A")
    assert records[1].key == ("fallback", "00a")
    offer = records[0].to_offer("uuid")
    assert offer.attributes == {"price": "01.20", "priceCurrency": "UAH"}
    assert offer.technical_attributes == {"code": "001", "Розмір": "12 см"}
    assert not records[1].title and not records[1].description and not records[1].brand


@pytest.mark.parametrize(("raw", "fmt", "location", "field"), [
    (b'external_id\n\xff', "csv", "line 2", "encoding"),
    (b'[\xff]', "json", "line 1", "encoding"),
    (b'external_id,title\n1,"unfinished', "csv", "CSV line 2", "CSV"),
    (b'external_id,title\n1,"end"junk', "csv", "CSV line 2", "CSV"),
    (b'external_id,title\n1,bad"quote', "csv", "CSV line 2", "CSV"),
    (b'{', "json", "JSON line 1", "JSON"),
    (b'{}', "json", "file", "JSON"),
    (b'[[]]', "json", "JSON record 1", "record"),
    (b'[]', "json", "file", "record"),
    (b'external_id\n', "csv", "file", "record"),
    (b'title\nA', "csv", "CSV line 1", "external_id"),
    (b'external_id,title,title\n1,a,b', "csv", "CSV line 1", "title"),
    (b'external_id,attr.x,attr. x\n1,a,b', "csv", "CSV line 1", "attr. x"),
    (b'external_id,title\n1', "csv", "CSV line 2", "title"),
    (b'external_id,title\n1,2,3', "csv", "CSV line 2", "column 3"),
    (b'external_id,description\n1,"a\nb"\n2', "csv", "CSV line 4", "description"),
    (b'external_id,label\nA,1', "csv", "CSV line 1", "label"),
    (b'external_id,attr.cluster_id\nA,B', "csv", "CSV line 1", "attributes.cluster_id"),
    (b'[{"external_id":"1"},{"external_id":"2","external_id":"3"}]', "json", "JSON record 2", "external_id"),
    (b'[{"external_id":"1","attributes":{"x":"A","x":"B"}}]', "json", "JSON record 1", "attributes.x"),
    (b'[{"external_id":"1","attributes":{"x":"A"," x":"B"}}]', "json", "JSON record 1", "attributes. x"),
    (b'[{"title":"t"}]', "json", "JSON record 1", "external_id"),
    (b'[{"external_id":5}]', "json", "JSON record 1", "external_id"),
    (b'[{"external_id":" "}]', "json", "JSON record 1", "external_id"),
    (rb'[{"external_id":"1","title":"\u0000"}]', "json", "JSON record 1", "title"),
    (rb'[{"external_id":"1","title":"\ud800"}]', "json", "JSON record 1", "title"),
    (b'[{"external_id":"1","attributes":[]}]', "json", "JSON record 1", "attributes"),
    (b'[{"external_id":"1","attributes":{"x":{"y":"z"}}}]', "json", "JSON record 1", "attributes.x"),
    (b'[{"external_id":"1","price":NaN}]', "json", "JSON record 1", "price"),
    (b'[{"external_id":"1","price":Infinity}]', "json", "JSON record 1", "price"),
    (b'[{"external_id":"1","price":-Infinity}]', "json", "JSON record 1", "price"),
    (b'[{"external_id":"1","price":1e400}]', "json", "JSON record 1", "price"),
    (b'[{"external_id":"1","brand":true}]', "json", "JSON record 1", "brand"),
    (b'[{"external_id":"1","attributes":{"qrels":"x"}}]', "json", "JSON record 1", "attributes.qrels"),
    (b'[{"external_id":"1","attributes":{"review_notes":"x"}}]', "json", "JSON record 1", "attributes.review_notes"),
    (b'[{"external_id":"1","manufacturer":"x"}]', "json", "JSON record 1", "manufacturer"),
])
def test_invalid_uploads_report_location_and_field(raw, fmt, location, field):
    with pytest.raises(CatalogImportError) as error:
        parse_catalog(raw, fmt)
    assert (error.value.location, error.value.field_name) == (location, field)


@pytest.mark.parametrize("url", [
    "//example.com/a", "javascript:alert(1)", "https:///path", "https://u:p@example.com/a",
    "https://@example.com/a", "https://example.com:", "https://example.com:65536",
    "http://example.com:0", "https://example.com:x", "https://-a.example/a", "http://256.1.1.1",
    "https://[::1]example.com", "https://[fe80::1%25eth0]", "https://a.example/a b",
    "https://example.com\\evil", "https://a.example/%zz", "https://example.com\t.evil", 'https://example.com/"',
])
def test_rejects_invalid_urls(url):
    with pytest.raises(CatalogImportError, match="url"):
        parse_catalog(json_records({"external_id": "1", "url": url}), "json")


@pytest.mark.parametrize("url", [
    "https://example.com:65535/a%20b?q=1#result", "http://127.0.0.1:80",
    "http://[::1]:8080/a", "https://приклад.укр/дані", "http://localhost",
])
def test_accepts_valid_urls(url):
    assert parse_catalog(json_records({"external_id": "1", "url": url}), "json")[0].url == url


@pytest.mark.parametrize(("field", "value"), [
    ("price", "-1"), ("price", "1e2"), ("price", "1,2"), ("price", "NaN"),
    ("price", "Inf"), ("price", 1.25), ("currency", "EU1"), ("currency", "ЄВР"),
    ("currency", "UAHH"),
])
def test_rejects_invalid_money(field, value):
    with pytest.raises(CatalogImportError, match=field):
        parse_catalog(json_records({"external_id": "1", field: value}), "json")


def test_money_fields_are_independent():
    priced, with_currency = parse_catalog(json_records(
        {"external_id": "1", "price": "0"}, {"external_id": "2", "currency": "eur"},
    ), "json")
    assert priced.to_offer("a").attributes == {"price": "0"}
    assert with_currency.to_offer("b").attributes == {"priceCurrency": "EUR"}


@pytest.mark.parametrize(("record", "field"), [
    ({"external_id": "x" * 129}, "external_id"), ({"title": "t" * 513}, "title"),
    ({"description": "d" * 4097}, "description"), ({"brand": "b" * 129}, "brand"),
    ({"source": "s" * 129}, "source"), ({"url": "u" * 2049}, "url"),
    ({"price": "1" * 33}, "price"), ({"attributes": {"a" * 65: "1"}}, "attributes"),
    ({"attributes": {"a": "v" * 513}}, "attributes.a"),
    ({"attributes": {f"a{i}": "v" for i in range(21)}}, "attributes"),
])
def test_field_limits(record, field):
    with pytest.raises(CatalogImportError, match=field):
        parse_catalog(json_records({"external_id": "1", **record}), "json")


def test_size_and_record_limits_for_both_formats(monkeypatch):
    with pytest.raises(CatalogImportError, match="size"):
        parse_catalog(b" " * (importer.MAX_FILE_BYTES + 1), "csv")
    monkeypatch.setattr(importer, "MAX_IMPORT_RECORDS", 2)
    assert len(parse_catalog(b"external_id\n1\n2\n", "csv")) == 2
    assert len(parse_catalog(json_records({"external_id": "1"}, {"external_id": "2"}), "json")) == 2
    with pytest.raises(CatalogImportError, match="CSV line 4, record"):
        parse_catalog(b"external_id\n1\n2\n3\n", "csv")
    with pytest.raises(CatalogImportError, match="JSON record 3, record"):
        parse_catalog(json_records(*([{"external_id": "1"}] * 3)), "json")
