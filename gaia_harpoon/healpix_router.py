"""
Pure-NumPy/Python HEALPix NESTED Router & O(1) Hive Region Index for ESA Gaia DR4.

Maps any Gaia `source_id` (`source_id >> 35` = HEALPix level-12 NESTED pixel) or
ICRS `(ra_deg, dec_deg)` coordinate directly to ESA Gaia DR4's adaptive quadtree
Hive partition (`region=000` .. `region=B333`) and binary-searches 64 KB Parquet
footers within multi-file sectors.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq

from .cdn_parquet import ChunkedHTTPRangeFile, GAIA_DR4_CDN_ROOT, list_table_shards

BASE12_CHARS = "0123456789AB"
BASE12_TO_INT = {ch: idx for idx, ch in enumerate(BASE12_CHARS)}
REGION_RE = re.compile(r"region=([0-9AB][0-3]*)/")


def _spread_bits_16(x: int) -> int:
    """Interleave lower 16 bits of x into even bit positions (0, 2, 4, ..., 30)."""
    x &= 0xFFFF
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    x = (x | (x << 1)) & 0x55555555
    return x


def _compact_bits_16(x: int) -> int:
    """Extract even bit positions (0, 2, 4, ..., 30) into lower 16 bits."""
    x &= 0x55555555
    x = (x | (x >> 1)) & 0x33333333
    x = (x | (x >> 2)) & 0x0F0F0F0F
    x = (x | (x >> 4)) & 0x00FF00FF
    x = (x | (x >> 8)) & 0x0000FFFF
    return x


def ang2pix_nest(ra_deg: float, dec_deg: float, order: int = 12) -> int:
    """
    Convert ICRS (ra_deg, dec_deg) in degrees to HEALPix NESTED pixel index
    at `order` (default order=12 -> Nside=4096, matching `gaia_source.source_id >> 35`).
    Exact closed-form implementation following Gorski et al. (2005, ApJ, 622, 759).
    """
    if not (0 <= order <= 14):
        raise ValueError(f"Unsupported HEALPix order: {order}")
    nside = 1 << order
    ra_rad = math.radians(ra_deg % 360.0)
    dec_rad = math.radians(max(-90.0, min(90.0, dec_deg)))
    z = math.sin(dec_rad)
    za = abs(z)
    tt = (2.0 / math.pi) * ra_rad
    if tt >= 4.0:
        tt -= 4.0

    if za <= (2.0 / 3.0):
        temp1 = nside * (0.5 + tt)
        temp2 = nside * (z * 0.75)
        jp = int(math.floor(temp1 - temp2))
        jm = int(math.floor(temp1 + temp2))
        ifp = jp // nside
        ifm = jm // nside
        if ifp == ifm:
            face_num = ifp | 4
        elif ifp < ifm:
            face_num = ifp
        else:
            face_num = ifm + 8
        fx = jm & (nside - 1)
        fy = nside - (jp & (nside - 1)) - 1
    else:
        ntt = min(3, int(math.floor(tt)))
        tp = tt - ntt
        # Numerically stable polar factor sqrt(3 * (1 - |z|)) = sqrt(3) * cos(dec) / sqrt(1 + |z|)
        tmp = nside * math.cos(dec_rad) * math.sqrt(3.0 / (1.0 + za))
        jp = min(nside - 1, int(math.floor(tp * tmp)))
        jm = min(nside - 1, int(math.floor((1.0 - tp) * tmp)))
        if z >= 0.0:
            face_num = ntt
            fx = nside - jm - 1
            fy = nside - jp - 1
        else:
            face_num = ntt + 8
            fx = jp
            fy = jm

    in_face = _spread_bits_16(fx) | (_spread_bits_16(fy) << 1)
    return (face_num << (2 * order)) | in_face


def pix2ang_nest(ipix: int, order: int = 12) -> Tuple[float, float]:
    """Convert HEALPix NESTED pixel index at `order` back to pixel-center (ra_deg, dec_deg)."""
    nside = 1 << order
    npface = nside * nside
    face_num = ipix >> (2 * order)
    ipf = ipix & (npface - 1)
    ix = _compact_bits_16(ipf)
    iy = _compact_bits_16(ipf >> 1)

    jrll = (2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4)
    jpll = (1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7)
    jr = jrll[face_num] * nside - ix - iy - 1

    if jr < nside:
        nr = jr
        z = 1.0 - (nr * nr) / (3.0 * npface)
        kshift = 0
    elif jr > 3 * nside:
        nr = 4 * nside - jr
        z = (nr * nr) / (3.0 * npface) - 1.0
        kshift = 0
    else:
        nr = nside
        z = ((2 * nside - jr) * 2.0) / (3.0 * nside)
        kshift = (jr - nside) & 1

    jp = (jpll[face_num] * nr + ix - iy + 1 + kshift) // 2
    if jp > 4 * nr:
        jp -= 4 * nr
    if jp < 1:
        jp += 4 * nr

    phi = (jp - 0.5 * (kshift + 1)) * (0.5 * math.pi / max(1, nr))
    ra_deg = math.degrees(phi) % 360.0
    dec_deg = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    return ra_deg, dec_deg


def source_id_to_healpix12(source_id: int) -> int:
    """Extract Gaia HEALPix level-12 NESTED pixel (`source_id // 2^35`)."""
    return int(source_id) >> 35


def healpix12_to_prefix(h12: int, level: int = 12) -> str:
    """
    Encode a HEALPix level-12 NESTED index into ESA Gaia DR4's quadtree region string:
    char 0 in '0..9AB' (level 0 base pixel 0..11), chars 1..level in '0..3'.
    """
    if not (0 <= level <= 12):
        raise ValueError(f"level must be in [0, 12], got {level}")
    base = (h12 >> 24) & 0xF
    if base >= 12:
        raise ValueError(f"Invalid HEALPix level-12 index: {h12}")
    chars = [BASE12_CHARS[base]]
    for lv in range(1, level + 1):
        digit = (h12 >> (2 * (12 - lv))) & 3
        chars.append("0123"[digit])
    return "".join(chars)


def source_id_to_prefix(source_id: int, level: int = 12) -> str:
    """Convert a Gaia `source_id` directly to its 13-char HEALPix quadtree string."""
    return healpix12_to_prefix(source_id_to_healpix12(source_id), level=level)


def prefix_to_source_id_bounds(region_prefix: str) -> Tuple[int, int]:
    """Return inclusive `(min_source_id, max_source_id)` covered by `region=<prefix>`."""
    base = BASE12_TO_INT[region_prefix[0]]
    val = base
    for ch in region_prefix[1:]:
        val = (val << 2) | int(ch)
    level = len(region_prefix) - 1
    shift_h12 = 2 * (12 - level)
    h12_min = val << shift_h12
    h12_max = ((val + 1) << shift_h12) - 1
    sid_min = h12_min << 35
    sid_max = ((h12_max + 1) << 35) - 1
    return sid_min, sid_max


def cone_healpix_prefixes(ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0, level: int = 12) -> List[str]:
    """
    Sample a small sky cone around `(ra_deg, dec_deg)` and return all distinct
    HEALPix quadtree prefixes of length `level + 1` touched by the cone.
    """
    r_deg = radius_arcsec / 3600.0
    cos_dec = max(1e-6, math.cos(math.radians(dec_deg)))
    seen = {healpix12_to_prefix(ang2pix_nest(ra_deg, dec_deg, 12), level=level)}
    for frac in (0.5, 1.0):
        rr = r_deg * frac
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            d_dec = rr * math.sin(ang)
            d_ra = (rr * math.cos(ang)) / cos_dec
            h12 = ang2pix_nest((ra_deg + d_ra) % 360.0, max(-90.0, min(90.0, dec_deg + d_dec)), 12)
            seen.add(healpix12_to_prefix(h12, level=level))
    return sorted(seen)


class GaiaDR4ShardRouter:
    """
    O(1) Adaptive Prefix-Trie Router & Lazy 64 KB Footer Binary-Search Index
    for all Hive-partitioned Parquet tables on `cdn.gea.esac.esa.int/Gaia/gdr4`.
    """

    def __init__(self, cache_dir: Optional[Path] = None, cdn_root: str = GAIA_DR4_CDN_ROOT):
        self.cdn_root = cdn_root.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._region_maps: Dict[str, Dict[str, List[Tuple[str, int]]]] = {}
        self._prefix_lengths: Dict[str, List[int]] = {}
        self._footer_bounds_cache: Dict[str, List[Tuple[int, int, int]]] = {}

    def _cache_file(self, table_rel_path: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        safe = table_rel_path.strip("/").replace("/", "__")
        return self.cache_dir / f"index_{safe}.json"

    def ensure_table_indexed(self, table_rel_path: str) -> Dict[str, List[Tuple[str, int]]]:
        key = table_rel_path.strip("/")
        if key in self._region_maps:
            return self._region_maps[key]

        cfile = self._cache_file(key)
        shards: List[Tuple[str, int]]
        if cfile and cfile.exists():
            raw = json.loads(cfile.read_text(encoding="utf-8"))
            shards = [(item[0], int(item[1])) for item in raw]
        else:
            shards = list_table_shards(key, cdn_root=self.cdn_root)
            if cfile:
                cfile.write_text(json.dumps(shards), encoding="utf-8")

        rmap: Dict[str, List[Tuple[str, int]]] = {}
        lengths = set()
        for url, sz in shards:
            m = REGION_RE.search(url)
            if not m:
                continue
            reg = m.group(1)
            rmap.setdefault(reg, []).append((url, sz))
            lengths.add(len(reg))
        for reg in rmap:
            rmap[reg].sort(key=lambda pair: pair[0])
        self._region_maps[key] = rmap
        self._prefix_lengths[key] = sorted(lengths, reverse=True)
        return rmap

    def list_regions(self, table_rel_path: str) -> List[str]:
        rmap = self.ensure_table_indexed(table_rel_path)
        return sorted(rmap.keys())

    def resolve_region_shards(self, table_rel_path: str, source_id: int) -> Tuple[Optional[str], List[Tuple[str, int]]]:
        """Resolve a `source_id` in O(1) to its exact Hive `region=` bucket and shard list."""
        key = table_rel_path.strip("/")
        rmap = self.ensure_table_indexed(key)
        full_prefix = source_id_to_prefix(source_id, level=12)
        for plen in self._prefix_lengths[key]:
            cand = full_prefix[:plen]
            if cand in rmap:
                return cand, rmap[cand]
        return None, []

    def resolve_shards_for_cone(
        self, table_rel_path: str, ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0
    ) -> List[Tuple[str, int]]:
        """Resolve all Parquet shards overlapping `(ra_deg, dec_deg, radius_arcsec)`."""
        key = table_rel_path.strip("/")
        rmap = self.ensure_table_indexed(key)
        out: Dict[str, int] = {}
        for p13 in cone_healpix_prefixes(ra_deg, dec_deg, radius_arcsec=radius_arcsec, level=12):
            for plen in self._prefix_lengths[key]:
                cand = p13[:plen]
                if cand in rmap:
                    for url, sz in rmap[cand]:
                        out[url] = sz
                    break
        return sorted(out.items(), key=lambda x: x[0])

    def get_shard_rowgroup_bounds(self, url: str, size: int, id_column: str = "source_id") -> List[Tuple[int, int, int]]:
        """
        Read only the 64 KB Parquet footer of `(url, size)` and return
        `[(row_group_idx, min_id, max_id), ...]` for `id_column`.
        """
        cache_key = f"{url}::{id_column}"
        if cache_key in self._footer_bounds_cache:
            return self._footer_bounds_cache[cache_key]
        rio = ChunkedHTTPRangeFile(url, size)
        pf = pq.ParquetFile(rio)
        md = pf.metadata
        col_idx = None
        for i in range(len(pf.schema_arrow)):
            if pf.schema_arrow.field(i).name == id_column:
                col_idx = i
                break
        if col_idx is None:
            raise KeyError(f"Column '{id_column}' not found in {url}")
        bounds: List[Tuple[int, int, int]] = []
        for rg in range(md.num_row_groups):
            st = md.row_group(rg).column(col_idx).statistics
            if st and st.has_min_max and st.min is not None and st.max is not None:
                bounds.append((rg, int(st.min), int(st.max)))
            else:
                bounds.append((rg, 0, (1 << 63) - 1))
        self._footer_bounds_cache[cache_key] = bounds
        return bounds

    def locate_exact_rowgroups(
        self,
        table_rel_path: str,
        source_ids: Iterable[int],
        id_column: str = "source_id",
    ) -> Dict[Tuple[str, int, int], List[int]]:
        """
        Group an arbitrary collection of `source_ids` into exact `(url, size, row_group)`
        buckets using O(1) prefix-trie routing + binary search over sorted sector shards.
        """
        by_region: Dict[str, List[int]] = {}
        region_shards: Dict[str, List[Tuple[str, int]]] = {}
        for sid in sorted({int(x) for x in source_ids}):
            reg, shards = self.resolve_region_shards(table_rel_path, sid)
            if reg and shards:
                by_region.setdefault(reg, []).append(sid)
                region_shards[reg] = shards

        def _resolve_one_region(reg_item: Tuple[str, List[int]]) -> Dict[Tuple[str, int, int], List[int]]:
            reg, sids = reg_item
            local_plan: Dict[Tuple[str, int, int], List[int]] = {}
            shards = region_shards[reg]
            if len(shards) == 1:
                url, sz = shards[0]
                for rg, lo, hi in self.get_shard_rowgroup_bounds(url, sz, id_column=id_column):
                    matched = [s for s in sids if lo <= s <= hi]
                    if matched:
                        local_plan[(url, sz, rg)] = matched
                return local_plan

            remaining = list(sids)
            while remaining:
                target = remaining[0]
                lo_i, hi_i = 0, len(shards) - 1
                chosen_idx = None
                while lo_i <= hi_i:
                    mid = (lo_i + hi_i) // 2
                    m_url, m_sz = shards[mid]
                    rgs = self.get_shard_rowgroup_bounds(m_url, m_sz, id_column=id_column)
                    shard_min = rgs[0][1]
                    shard_max = rgs[-1][2]
                    if target < shard_min:
                        hi_i = mid - 1
                    elif target > shard_max:
                        lo_i = mid + 1
                    else:
                        chosen_idx = mid
                        break
                if chosen_idx is None:
                    remaining.pop(0)
                    continue
                c_url, c_sz = shards[chosen_idx]
                rgs = self.get_shard_rowgroup_bounds(c_url, c_sz, id_column=id_column)
                shard_max = rgs[-1][2]
                in_shard = [s for s in remaining if rgs[0][1] <= s <= shard_max]
                for rg, r_lo, r_hi in rgs:
                    matched = [s for s in in_shard if r_lo <= s <= r_hi]
                    if matched:
                        local_plan.setdefault((c_url, c_sz, rg), []).extend(matched)
                in_set = set(in_shard) | {target}
                remaining = [s for s in remaining if s not in in_set]
            return local_plan

        plan: Dict[Tuple[str, int, int], List[int]] = {}
        items = list(by_region.items())
        if len(items) <= 2:
            for it in items:
                plan.update(_resolve_one_region(it))
        else:
            with ThreadPoolExecutor(max_workers=min(12, len(items))) as pool:
                for sub_plan in pool.map(_resolve_one_region, items):
                    for k, v in sub_plan.items():
                        plan.setdefault(k, []).extend(v)
        return plan
