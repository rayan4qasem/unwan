"""Read Overture Maps GeoParquet for a bounding box using plain HTTPS range requests.

Overture publishes its releases as public GeoParquet files on S3. Each file is spatially
sorted and every row carries a ``bbox`` struct, so the Parquet row-group statistics let us
skip almost all of a file and download only the row groups that overlap our area.

We read over HTTPS (``httpx``) instead of an S3 client so the same code works behind
corporate proxies that only allow HTTPS.
"""

from __future__ import annotations

import io
import logging
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

BUCKET_URL = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com"


@dataclass(frozen=True)
class BBox:
    """Longitude/latitude bounding box (WGS84)."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def intersects(self, xmin: float, ymin: float, xmax: float, ymax: float) -> bool:
        return not (xmax < self.xmin or xmin > self.xmax or ymax < self.ymin or ymin > self.ymax)


class HttpRangeFile(io.RawIOBase):
    """A seekable, read-only file object backed by HTTP range requests."""

    def __init__(self, client: httpx.Client, url: str, size: int) -> None:
        self._client = client
        self._url = url
        self._size = size
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self._size - self._pos
        if size == 0 or self._pos >= self._size:
            return b""
        end = min(self._pos + size, self._size) - 1
        data = _get_with_retry(self._client, self._url, {"Range": f"bytes={self._pos}-{end}"})
        self._pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _get_with_retry(client: httpx.Client, url: str, headers: dict[str, str]) -> bytes:
    for attempt in range(5):
        try:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.content
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if attempt == 4:
                raise
            wait = 2**attempt
            log.warning("GET %s failed (%s); retrying in %ss", url, exc, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def list_files(client: httpx.Client, prefix: str) -> list[tuple[str, int]]:
    """List ``(key, size)`` for every object under ``prefix`` in the Overture bucket."""
    out: list[tuple[str, int]] = []
    token: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        resp = client.get(BUCKET_URL + "/", params=params)
        resp.raise_for_status()
        text = resp.text
        for m in re.finditer(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", text, re.S):
            if m.group(1).endswith(".parquet"):
                out.append((m.group(1), int(m.group(2))))
        nxt = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not nxt:
            return out
        token = nxt.group(1)


def latest_release(client: httpx.Client) -> str:
    resp = client.get(
        BUCKET_URL + "/", params={"list-type": "2", "prefix": "release/", "delimiter": "/"}
    )
    resp.raise_for_status()
    releases = re.findall(r"<Prefix>release/([^<]+)/</Prefix>", resp.text)
    if not releases:
        raise RuntimeError("no Overture releases found")
    return sorted(releases)[-1]


def _row_group_bbox(md: pq.FileMetaData, rg: int, cols: dict[str, int]) -> tuple[float, ...] | None:
    stats = {}
    for name, idx in cols.items():
        s = md.row_group(rg).column(idx).statistics
        if s is None or not s.has_min_max:
            return None
        stats[name] = (s.min, s.max)
    # A row group overlaps the box if min(xmin) <= box.xmax, max(xmax) >= box.xmin, etc.
    return (stats["xmin"][0], stats["ymin"][0], stats["xmax"][1], stats["ymax"][1])


def _bbox_columns(schema: pq.ParquetSchema) -> dict[str, int]:
    cols: dict[str, int] = {}
    for i in range(len(schema)):
        path = schema.column(i).path
        for key in ("xmin", "ymin", "xmax", "ymax"):
            if path == f"bbox.{key}":
                cols[key] = i
    return cols


def read_bbox(
    theme: str,
    type_: str,
    bbox: BBox,
    columns: Sequence[str] | None = None,
    release: str | None = None,
    client: httpx.Client | None = None,
) -> pa.Table:
    """Download every row of ``theme/type`` whose bbox overlaps ``bbox``."""
    own = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        release = release or latest_release(client)
        prefix = f"release/{release}/theme={theme}/type={type_}/"
        files = list_files(client, prefix)
        log.info("%s/%s: %d files in release %s", theme, type_, len(files), release)
        tables = list(_iter_tables(client, files, bbox, columns))
    finally:
        if own:
            client.close()
    if not tables:
        return pa.table({})
    return pa.concat_tables(tables, promote_options="permissive")


def _iter_tables(
    client: httpx.Client,
    files: list[tuple[str, int]],
    bbox: BBox,
    columns: Sequence[str] | None,
) -> Iterator[pa.Table]:
    for n, (key, size) in enumerate(files):
        f = HttpRangeFile(client, f"{BUCKET_URL}/{key}", size)
        pf = pq.ParquetFile(io.BufferedReader(f, buffer_size=1 << 20))
        md = pf.metadata
        cols = _bbox_columns(pf.schema)
        groups = []
        for rg in range(md.num_row_groups):
            b = _row_group_bbox(md, rg, cols) if len(cols) == 4 else None
            if b is None or bbox.intersects(*b):
                groups.append(rg)
        if not groups:
            continue
        log.info(
            "file %d/%d: reading %d/%d row groups",
            n + 1,
            len(files),
            len(groups),
            md.num_row_groups,
        )
        table = pf.read_row_groups(groups, columns=list(columns) if columns else None)
        b = table.column("bbox").combine_chunks()
        xmin = b.field("xmin").to_numpy(zero_copy_only=False)
        ymin = b.field("ymin").to_numpy(zero_copy_only=False)
        xmax = b.field("xmax").to_numpy(zero_copy_only=False)
        ymax = b.field("ymax").to_numpy(zero_copy_only=False)
        mask = ~((xmax < bbox.xmin) | (xmin > bbox.xmax) | (ymax < bbox.ymin) | (ymin > bbox.ymax))
        table = table.filter(pa.array(mask))
        if table.num_rows:
            yield table
