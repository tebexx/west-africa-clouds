import io
from contextlib import contextmanager
from datetime import datetime

import pytest

from bora.ingest.download import download_product, keep_by_sampling, retry, select_entry

NAT = "MSG3-SEVI-MSG15-0100-NA-20230719120010.000000000Z-NA.nat"


class FakeProduct:
    def __init__(self, payload: bytes = b"x" * 10, fail_times: int = 0):
        self.sensing_start = datetime(2023, 7, 19, 12, 0, 10)
        self.entries = [NAT, "EOPMetadata.xml", "manifest.xml"]
        self.payload = payload
        self.fail_times = fail_times
        self.calls = 0

    def __str__(self) -> str:
        return "FAKE-PRODUCT"

    @contextmanager
    def open(self, entry=None):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("transient")
        yield io.BytesIO(self.payload)


def test_select_entry():
    assert select_entry([NAT, "manifest.xml"], "*.nat") == NAT
    assert select_entry([NAT], None) is None
    with pytest.raises(ValueError):
        select_entry(["a.xml"], "*.nat")


@pytest.mark.parametrize(
    ("t", "sample", "expected"),
    [
        (datetime(2023, 7, 19, 12, 0, 9), 60, True),
        (datetime(2023, 7, 19, 12, 15, 9), 60, False),
        (datetime(2023, 7, 19, 11, 57, 40), 60, True),  # jitter rounds to 12:00
        (datetime(2023, 7, 19, 12, 15, 9), 15, True),
        (datetime(2023, 7, 19, 12, 30, 0), 30, True),
    ],
)
def test_keep_by_sampling(t, sample, expected):
    assert keep_by_sampling(t, sample) is expected


def test_download_writes_entry_and_skips_existing(tmp_path):
    product = FakeProduct()
    path = download_product(product, tmp_path, "*.nat")
    assert path.name == NAT
    assert path.read_bytes() == product.payload
    assert not list(tmp_path.glob("*.part"))

    download_product(product, tmp_path, "*.nat")
    assert product.calls == 1  # second call skipped


def test_download_retries_transient_errors(tmp_path):
    product = FakeProduct(fail_times=2)
    download_product(product, tmp_path, "*.nat", max_retries=3, backoff_seconds=0)
    assert product.calls == 3


class FakeHTTPError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.extra_info = {"status": status}


@pytest.mark.parametrize(("status", "expected_calls"), [(403, 1), (404, 1), (429, 3), (503, 3)])
def test_retry_skips_permanent_errors(status, expected_calls):
    calls = []

    def fail():
        calls.append(1)
        raise FakeHTTPError(status)

    with pytest.raises(FakeHTTPError):
        retry(fail, max_retries=3, backoff_seconds=0)
    assert len(calls) == expected_calls


def test_retry_gives_up():
    def boom():
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        retry(boom, max_retries=2, backoff_seconds=0)
