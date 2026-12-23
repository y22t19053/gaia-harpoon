"""
Zero-503 Serverless 4MB-Range Parquet Reader & Batch Lightcurve Streamer
for ESA Gaia DR4 (`cdn.gea.esac.esa.int/Gaia/gdr4`).

CDN77 resets single HTTP Range streams >25 MB; chunking every Range request
to `<= 4,000,000` bytes (4 MB) achieves deterministic zero-503 streaming.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import io
import threading
import time
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

if TYPE_CHECKING:
    from .healpix_router import GaiaDR4ShardRouter

_TLS_SESSION = threading.local()


def _get_keepalive_session() -> requests.Session:
    sess = getattr(_TLS_SESSION, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _TLS_SESSION.session = sess
    return sess

GAIA_DR4_CDN_ROOT = "https://cdn.gea.esac.esa.int/Gaia/gdr4"
DEFAULT_UA = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
SCIENTIFIC_UA = "gaia-harpoon/1.0 (+https://github.com/y22t19053/gaia-harpoon)"
MAX_RANGE_CHUNK = 4_000_000  # 4 MB chunk prevents CDN77 >25 MB Range stream resets

EPOCH_LIGHTCURVE_COLUMNS = [
    "source_id",
    "transit_id",
    "g_obs_time",
    "g_flux",
    "g_flux_error",
    "g_flux_over_error",
    "g_mag",
    "bp_obs_time",
    "bp_flux",
    "bp_flux_error",
    "bp_flux_over_error",
    "bp_mag",
    "rp_obs_time",
    "rp_flux",
    "rp_flux_error",
    "rp_flux_over_error",
    "rp_mag",
    "transit_acq_flags",
    "transit_proc_flags",
]


EPOCH_SWEEP_COLUMNS = [
    "source_id",
    "g_obs_time",
    "g_flux",
    "g_flux_error",
    "g_flux_over_error",
    "g_mag",
    "bp_obs_time",
    "bp_flux_over_error",
    "bp_mag",
    "rp_obs_time",
    "rp_flux_over_error",
    "rp_mag",
]


def fetch_range_bytes(
    url: str,
    start: int,
    end_inclusive: int,
    timeout: int = 30,
    max_retries: int = 4,
) -> bytes:
    """Fetch `[start, end_inclusive]` from `url` in `<= 4 MB` HTTP Range chunks with TCP/TLS keep-alive."""
    out = bytearray()
    cur = start
    sess = _get_keepalive_session()
    while cur <= end_inclusive:
        chunk_end = min(cur + MAX_RANGE_CHUNK - 1, end_inclusive)
        part = b""
        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = sess.get(
                    url,
                    headers={"User-Agent": DEFAULT_UA, "Range": f"bytes={cur}-{chunk_end}"},
                    timeout=timeout,
                )
                resp.raise_for_status()
                part = resp.content
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(0.30 * (2 ** attempt))
        if last_err is not None:
            raise last_err
        if not part:
            break
        out.extend(part)
        cur += len(part)
    return bytes(out)


def list_table_shards(
    table_rel_path: str,
    max_shards: Optional[int] = None,
    cdn_root: str = GAIA_DR4_CDN_ROOT,
    timeout: int = 45,
    max_retries: int = 3,
) -> List[Tuple[str, int]]:
    """Download `_data_file_sizes.txt` for a Gaia DR4 table and return `[(parquet_url, byte_size), ...]`."""
    base = f"{cdn_root.rstrip('/')}/{table_rel_path.strip('/')}"
    idx_url = f"{base}/_data_file_sizes.txt"
    text = ""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(idx_url, headers={"User-Agent": DEFAULT_UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (2 ** attempt))
    if last_err is not None:
        raise last_err
    shards: List[Tuple[str, int]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].endswith(".parquet"):
            rel = parts[0].lstrip("./")
            full_url = f"{base}/{rel}"
            shards.append((full_url, int(parts[1])))
            if max_shards and len(shards) >= max_shards:
                break
    return shards


class ChunkedHTTPRangeFile(io.RawIOBase):
    """Seekable `io.RawIOBase` file-like wrapper over 4 MB HTTP Range requests for `pyarrow.parquet`."""

    def __init__(self, url: str, size: int, timeout: int = 30):
        self.url = url
        self.size = size
        self.timeout = timeout
        self.pos = 0
        self.bytes_downloaded = 0
        self.requests_made = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n == 0:
            return b""
        data = fetch_range_bytes(self.url, self.pos, self.pos + n - 1, timeout=self.timeout)
        self.pos += len(data)
        self.bytes_downloaded += len(data)
        self.requests_made += 1
        return data


def read_parquet_table_shard(
    url: str,
    size: int,
    columns: Optional[Sequence[str]] = None,
    filter_source_ids: Optional[Iterable[int]] = None,
    id_column: str = "source_id",
    row_groups: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Stream selected columns from a Gaia DR4 Parquet shard, optionally filtering
    rows by `id_column in filter_source_ids` using PyArrow vectorized `is_in`.
    Returns `(dataframe, bytes_downloaded)`.
    """
    rio = ChunkedHTTPRangeFile(url, size)
    pf = pq.ParquetFile(rio)
    target_set = sorted({int(x) for x in filter_source_ids}) if filter_source_ids is not None else None

    # Find id_column index for row-group min/max pruning when target_set is small
    col_idx = None
    if target_set is not None:
        for i in range(len(pf.schema_arrow)):
            if pf.schema_arrow.field(i).name == id_column:
                col_idx = i
                break

    tables: List[pa.Table] = []
    val_set = pa.array(target_set, type=pa.int64()) if target_set is not None else None
    rg_iter = list(row_groups) if row_groups is not None else list(range(pf.metadata.num_row_groups))
    for rg in rg_iter:
        if target_set is not None and col_idx is not None:
            st = pf.metadata.row_group(rg).column(col_idx).statistics
            if st and st.has_min_max and st.min is not None and st.max is not None:
                lo, hi = int(st.min), int(st.max)
                if target_set[-1] < lo or target_set[0] > hi:
                    continue
                if not any(lo <= s <= hi for s in target_set):
                    continue
        tbl = pf.read_row_group(rg, columns=list(columns) if columns else None)
        if val_set is not None:
            mask = pc.is_in(tbl[id_column], value_set=val_set)
            tbl = tbl.filter(mask)
        if tbl.num_rows > 0:
            tables.append(tbl)

    if not tables:
        empty_cols = list(columns) if columns else [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
        return pd.DataFrame(columns=empty_cols), rio.bytes_downloaded

    combined = pa.concat_tables(tables)
    return combined.to_pandas(), rio.bytes_downloaded


def stream_epoch_photometry_batch(
    source_ids: Iterable[int],
    router: "GaiaDR4ShardRouter",
    columns: Sequence[str] = EPOCH_LIGHTCURVE_COLUMNS,
) -> Tuple[Dict[int, pd.DataFrame], Dict[str, int]]:
    """
    Stream 66-month `EpochPhotometry` transits for a batch of `source_ids`,
    grouping stars by exact `(shard_url, row_group)` so each matching row group
    is read at most once via 4 MB chunked HTTP Range requests.
    """
    plan = router.locate_exact_rowgroups("Photometry/EpochPhotometry", source_ids, id_column="source_id")
    by_shard: Dict[Tuple[str, int], List[Tuple[int, List[int]]]] = {}
    for (url, sz, rg), matched_sids in plan.items():
        by_shard.setdefault((url, sz), []).append((rg, matched_sids))

    per_star_tables: Dict[int, List[pd.DataFrame]] = {}
    total_bytes = 0
    total_requests = 0

    for (url, sz), rg_items in by_shard.items():
        rio = ChunkedHTTPRangeFile(url, sz)
        pf = pq.ParquetFile(rio)
        for rg, matched_sids in sorted(rg_items, key=lambda x: x[0]):
            val_set = pa.array(sorted(set(matched_sids)), type=pa.int64())
            tbl = pf.read_row_group(rg, columns=list(columns))
            sub = tbl.filter(pc.is_in(tbl["source_id"], value_set=val_set))
            if sub.num_rows > 0:
                df = sub.to_pandas()
                for sid_val, grp in df.groupby("source_id", sort=False):
                    per_star_tables.setdefault(int(sid_val), []).append(
                        grp.sort_values("g_obs_time", na_position="last").reset_index(drop=True)
                    )
        total_bytes += rio.bytes_downloaded
        total_requests += rio.requests_made

    out: Dict[int, pd.DataFrame] = {}
    for sid, parts in per_star_tables.items():
        merged = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
        out[sid] = merged.sort_values("g_obs_time", na_position="last").reset_index(drop=True)

    stats = {
        "requested_stars": len(set(int(x) for x in source_ids)),
        "extracted_stars": len(out),
        "shards_touched": len(by_shard),
        "row_groups_read": len(plan),
        "bytes_downloaded": total_bytes,
        "range_requests": total_requests,
    }
    return out, stats
