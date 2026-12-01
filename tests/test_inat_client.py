import asyncio
import json
from typing import cast

import aiohttp
import duckdb
import pytest
from inat_dataset_tools.inat_client import (
    BatchEndpointClient,
    BinaryFetcher,
    DuckDbWriter,
    EndpointConfig,
    LocalBinaryWriter,
    ParametrizedEndpointClient,
    PhotoClient,
    PhotoConfig,
    RateLimiterFetcher,
    make_client,
)


class RecordingWriter:
    def __init__(self):
        self.batches = []

    async def write(self, results):
        self.batches.append(results)

    @property
    def rows(self):
        return [row for batch in self.batches for row in batch]


class ResponseFetcher:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    async def fetch(
        self, session: aiohttp.ClientSession, url: str, params: dict
    ) -> dict:
        _ = session
        self.calls.append((url, params.copy()))
        key = (params.get("id"), params.get("taxon_id"), params["page"])
        return self.responses[key]


class PhotoFetcher:
    def __init__(self):
        self.urls = []

    async def fetch(self, session: aiohttp.ClientSession, url: str) -> bytes:
        _ = session
        self.urls.append(url)
        return url.encode()


class PhotoWriter:
    def __init__(self):
        self.files = []
        self.closed = False

    async def write(self, data, filename):
        self.files.append((filename, data))

    def close(self):
        self.closed = True


class FakeResponse:
    def __init__(self, status=200, payload=None, data=b"photo"):
        self.status = status
        self.payload = payload
        self.data = data
        self.headers = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    def raise_for_status(self):
        if self.status >= 400:
            raise aiohttp.ClientError(f"HTTP {self.status}")

    async def json(self):
        return self.payload

    async def read(self):
        return self.data


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def test_endpoint_config_formats_url_fields_and_serializes():
    config = EndpointConfig(
        "observations",
        fields={"id": True, "taxon": {"ancestor_ids": True}},
        api_version=1,
    )

    assert config.url == "https://api.inaturalist.org/v1/observations/"
    assert config.fields == "(id:!t,taxon:(ancestor_ids:!t))"
    assert config.to_dict()["endpoint"] == "observations"

    parametrized = EndpointConfig("observations", id_param="taxon_id")
    assert parametrized.url == "https://api.inaturalist.org/v2/observations"


def test_photo_config_uses_params_and_factory_selects_photo_client():
    class Params:
        size = "small"
        extensions = [".png"]
        item_id = "id"

    config = PhotoConfig.from_params(Params(), base_url="https://example.test/photos")

    assert config.to_dict() == {
        "size": "small",
        "extensions": [".png"],
        "base_url": "https://example.test/photos",
        "item_id_key": "id",
    }
    assert isinstance(make_client(config), PhotoClient)


def test_batch_client_sends_chunks_paginates_and_tags_source_ids():
    fetcher = ResponseFetcher(
        {
            ("10,11", None, 1): {
                "results": [{"uuid": "uuid-10", "id": 10}, {"id": 11}],
                "total_results": 3,
            },
            ("10,11", None, 2): {
                "results": [{"taxon_id": 7}],
                "total_results": 3,
            },
        }
    )
    writer = RecordingWriter()
    config = EndpointConfig(
        "observations",
        fields={"id": True},
        params={"quality_grade": "research"},
        chunk_size=2,
        per_page=2,
    )
    client = make_client(config, fetcher, writer)

    assert isinstance(client, BatchEndpointClient)
    asyncio.run(client.execute(["10", "11"]))

    assert [(params["id"], params["page"]) for _, params in fetcher.calls] == [
        ("10,11", 1),
        ("10,11", 2),
    ]
    assert all(params["per_page"] == 2 for _, params in fetcher.calls)
    assert all(params["fields"] == "(id:!t)" for _, params in fetcher.calls)
    assert all(params["quality_grade"] == "research" for _, params in fetcher.calls)
    assert {row["_source_id"] for row in writer.rows} == {"10", 11, "uuid-10"}
    assert any(row.get("id") == 10 for row in writer.rows)
    assert any(row.get("id") == 11 for row in writer.rows)
    assert any(row == {"_source_id": "10", "taxon_id": 7} for row in writer.rows)


def test_parametrized_client_sends_one_request_per_id():
    fetcher = ResponseFetcher(
        {
            (None, "31", 1): {
                "results": [{"id": 31}],
                "total_results": 1,
            },
            (None, "47", 1): {
                "results": [{"id": 47}],
                "total_results": 1,
            },
        }
    )
    writer = RecordingWriter()
    config = EndpointConfig(
        "observations",
        id_param="taxon_id",
        params={"quality_grade": "research"},
    )
    client = make_client(config, fetcher, writer)

    assert isinstance(client, ParametrizedEndpointClient)
    asyncio.run(client.execute(["31", "47"]))

    requests = {
        (params["taxon_id"], params["quality_grade"]) for _, params in fetcher.calls
    }
    assert requests == {
        ("31", "research"),
        ("47", "research"),
    }
    assert sorted(row["_source_id"] for row in writer.rows) == [31, 47]


@pytest.mark.parametrize(
    ("write_empty_rows", "expected_rows"),
    [
        (True, [{"_source_id": 52, "_empty": True}]),
        (False, []),
    ],
)
def test_batch_client_handles_empty_response(write_empty_rows, expected_rows):
    fetcher = ResponseFetcher(
        {
            ("52", None, 1): {
                "results": [],
                "total_results": 0,
            }
        }
    )
    writer = RecordingWriter()
    config = EndpointConfig("observations", write_empty_rows=write_empty_rows)
    client = make_client(config, fetcher, writer)

    asyncio.run(client.execute(["52"]))

    expected_rows = [{**row, "_source_id": "52"} for row in expected_rows]
    assert writer.rows == expected_rows


def test_photo_client_downloads_ids_and_records_using_configured_key():
    fetcher = PhotoFetcher()
    writer = PhotoWriter()
    config = PhotoConfig(
        size="small",
        extensions=[".png"],
        base_url="https://example.test/photos",
        item_id_key="id",
    )

    with PhotoClient(config, fetcher, writer) as client:
        asyncio.run(client.execute([{"id": 5}, 9]))

    assert sorted(fetcher.urls) == [
        "https://example.test/photos/5/small.png",
        "https://example.test/photos/9/small.png",
    ]
    assert sorted(writer.files) == [
        ("5.png", b"https://example.test/photos/5/small.png"),
        ("9.png", b"https://example.test/photos/9/small.png"),
    ]
    assert writer.closed


@pytest.mark.parametrize("status", [404, 500])
def test_rate_limiter_fetcher_maps_ignored_errors_to_empty_result(status):
    fetcher = RateLimiterFetcher(rate=60, ignore_not_found=True, max_retries=0)
    session = FakeSession([FakeResponse(status=status)])

    result = asyncio.run(
        fetcher.fetch(
            cast(aiohttp.ClientSession, session),
            "https://example.test/observations",
            {"per_page": 25},
        )
    )

    assert result == {
        "total_results": 0,
        "page": 1,
        "per_page": 25,
        "results": [],
    }


def test_binary_fetcher_tries_fallback_extension():
    fetcher = BinaryFetcher(
        fallback_extensions=[".png"],
        rate=60,
        max_retries=0,
    )
    session = FakeSession(
        [
            FakeResponse(status=404),
            FakeResponse(status=200, data=b"png-data"),
        ]
    )

    result = asyncio.run(
        fetcher.fetch(
            cast(aiohttp.ClientSession, session),
            "https://example.test/photos/12/medium.jpg",
        )
    )

    assert result == b"png-data"
    assert [url for url, _ in session.calls] == [
        "https://example.test/photos/12/medium.jpg",
        "https://example.test/photos/12/medium.png",
    ]


def test_duckdb_writer_persists_payload_and_empty_rows():
    connection = duckdb.connect(":memory:")
    connection.execute(
        """
        CREATE TABLE raw_obs_requests (
            raw_id VARCHAR PRIMARY KEY,
            raw_json VARCHAR,
            scraped_at VARCHAR,
            scrapper_version VARCHAR
        )
        """
    )

    with DuckDbWriter(connection, "raw_obs_requests", version="test") as writer:
        asyncio.run(
            writer.write(
                [
                    {"_source_id": 1, "id": 1, "uuid": "one"},
                    {"_source_id": 2, "_empty": True},
                    {"_source_id": 1, "id": 1, "uuid": "duplicate"},
                ]
            )
        )

    rows = connection.execute(
        "SELECT raw_id, raw_json, scraped_at, scrapper_version "
        "FROM raw_obs_requests ORDER BY raw_id"
    ).fetchall()
    connection.close()

    assert len(rows) == 2
    assert rows[0][0] == "1"
    assert json.loads(rows[0][1]) == {"id": 1, "uuid": "one"}
    assert rows[0][2]
    assert rows[0][3] == "test"
    assert rows[1][0] == "2"
    assert rows[1][1] is None


def test_local_binary_writer_creates_parent_directories_and_writes_bytes(tmp_path):
    with LocalBinaryWriter(tmp_path) as writer:
        asyncio.run(writer.write(b"image-bytes", "photos/12.jpg"))

    assert (tmp_path / "photos" / "12.jpg").read_bytes() == b"image-bytes"
