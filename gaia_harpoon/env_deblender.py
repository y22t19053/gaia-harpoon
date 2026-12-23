"""
Sub-Arcsecond & Wide-PSF Neighbor De-Blending Falsifier for Gaia DR4.

Eliminates blended-binary false positives in crowded stellar fields by combining:
  1. `GaiaSourceEnvironment` sub-arcsecond image-reconstruction companions
     (`parent_source_id == target_id`, `matched_to_parent == 0`; NOTE: ESA DR4
     stores `distance_to_parent_source` in milliarcseconds `mas`!).
  2. `GaiaSource` wide cone search out to `5.0 arcsec` around `(ra, dec)`, plus
     astrometric/IPD multi-peak flags (`blended`, `ipd_frac_multi_peak`, `ruwe`).
  3. Exact flux-conservation falsification: computes the maximum eclipse depth
     (in magnitudes) physically producible even if EVERY resolved neighbor within
     `5.0 arcsec` underwent a 100% total eclipse simultaneously.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cdn_parquet import read_parquet_table_shard
from .healpix_router import (
    GaiaDR4ShardRouter,
    cone_healpix_prefixes,
    prefix_to_source_id_bounds,
)

ENV_COLUMNS = [
    "source_id",
    "parent_source_id",
    "ra",
    "dec",
    "phot_g_mean_mag",
    "distance_to_parent_source",
    "parent_env_flag",
    "matched_to_parent",
]

GAIA_SOURCE_DEBLEND_COLUMNS = [
    "source_id",
    "designation",
    "ra",
    "dec",
    "parallax",
    "parallax_over_error",
    "pmra",
    "pmdec",
    "ruwe",
    "blended",
    "ipd_frac_multi_peak",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
    "teff",
    "distance_gspphot",
    "l",
    "b",
]


@dataclass
class NeighborDeBlendReport:
    source_id: int
    ra_deg: float
    dec_deg: float
    target_g_mag: float
    ruwe: float
    blended_flag: int
    ipd_frac_multi_peak: int
    n_subarcsec_env_companions: int
    n_wide_5arcsec_neighbors: int
    nearest_neighbor_arcsec: float
    brightest_neighbor_g_mag: float
    max_possible_blend_depth_mag: float
    observed_signal_depth_mag: float
    verdict: str
    passed_deblend_gate: bool
    neighbors: List[Dict[str, float]]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def angular_sep_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Exact great-circle Haversine angular separation in arcseconds."""
    r1, d1 = math.radians(ra1_deg), math.radians(dec1_deg)
    r2, d2 = math.radians(ra2_deg), math.radians(dec2_deg)
    sd = math.sin(0.5 * (d2 - d1))
    sr = math.sin(0.5 * (r2 - r1))
    a = sd * sd + math.cos(d1) * math.cos(d2) * sr * sr
    rad = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return math.degrees(rad) * 3600.0


def compute_max_blend_eclipse_depth_mag(
    target_g_mag: float,
    neighbors: Iterable[Tuple[float, float]],
    max_radius_arcsec: float = 5.0,
) -> float:
    """
    Compute worst-case apparent eclipse depth (in magnitudes) on `target_g_mag`
    if all neighbors `(sep_arcsec, neighbor_g_mag)` inside `max_radius_arcsec`
    coupled into Gaia's photometric window and vanished by 100%.

    Uses a conservative flat-top window coupling `w = 1.0` inside `2.1 arcsec`
    (Gaia AF across-scan/along-scan window diagonal) and Gaussian wing envelope
    `exp(-0.5 * ((sep - 2.1) / 1.1)^2)` out to `5.0 arcsec`.
    """
    if not math.isfinite(target_g_mag):
        return 0.0
    flux_ratio_sum = 0.0
    for sep_arcsec, nb_mag in neighbors:
        if not math.isfinite(nb_mag) or sep_arcsec > max_radius_arcsec:
            continue
        if sep_arcsec <= 2.1:
            weight = 1.0
        else:
            weight = math.exp(-0.5 * ((sep_arcsec - 2.1) / 1.1) ** 2)
        flux_ratio = 10.0 ** (-0.4 * (nb_mag - target_g_mag))
        flux_ratio_sum += weight * flux_ratio
    if flux_ratio_sum <= 0.0:
        return 0.0
    return 2.5 * math.log10(1.0 + flux_ratio_sum)


def evaluate_batch_deblending(
    target_ids: Iterable[int],
    observed_depths_mag: Dict[int, float],
    router: GaiaDR4ShardRouter,
    search_radius_arcsec: float = 5.0,
) -> Dict[int, NeighborDeBlendReport]:
    """
    Fetch `GaiaSource` metadata, `GaiaSourceEnvironment` sub-arcsecond rows,
    and `<= 5.0 arcsec` `GaiaSource` neighbors for `target_ids`, returning a
    flux-conservation de-blending audit report per star.
    """
    sids = sorted({int(x) for x in target_ids})
    if not sids:
        return {}

    # 1. Fetch primary GaiaSource rows for target_ids
    gs_plan = router.locate_exact_rowgroups("GaiaSource", sids, id_column="source_id")
    gs_parts: List[pd.DataFrame] = []
    shard_groups: Dict[Tuple[str, int], List[int]] = {}
    for (url, sz, _), matched in gs_plan.items():
        shard_groups.setdefault((url, sz), []).extend(matched)
    for (url, sz), matched in shard_groups.items():
        df_part, _ = read_parquet_table_shard(
            url, sz, columns=GAIA_SOURCE_DEBLEND_COLUMNS, filter_source_ids=matched
        )
        if not df_part.empty:
            gs_parts.append(df_part)
    if not gs_parts:
        return {}
    df_targets = pd.concat(gs_parts, ignore_index=True).drop_duplicates(subset=["source_id"])

    # 2. Fetch GaiaSourceEnvironment sub-arcsecond rows (`parent_source_id` in sids)
    # Note: parent_source_id shares the exact same HEALPix region as source_id!
    env_by_region: Dict[Tuple[str, int], List[int]] = {}
    for sid in sids:
        _, env_shards = router.resolve_region_shards("Source_environment/GaiaSourceEnvironment", sid)
        for url, sz in env_shards:
            env_by_region.setdefault((url, sz), []).append(sid)
    env_parts: List[pd.DataFrame] = []
    for (url, sz), reg_sids in env_by_region.items():
        df_e, _ = read_parquet_table_shard(
            url, sz, columns=ENV_COLUMNS, filter_source_ids=reg_sids, id_column="parent_source_id"
        )
        if not df_e.empty:
            env_parts.append(df_e)
    df_env = pd.concat(env_parts, ignore_index=True) if env_parts else pd.DataFrame(columns=ENV_COLUMNS)

    # 3. Wide 5-arcsec neighbor check in GaiaSource using HEALPix level-12 bounding box
    # HEALPix level-12 pixel scale is ~51.5 arcsec; all 5" neighbors live in the cone shards!
    cone_shards: Dict[str, int] = {}
    for _, row in df_targets.iterrows():
        for url, sz in router.resolve_shards_for_cone(
            "GaiaSource", float(row["ra"]), float(row["dec"]), radius_arcsec=search_radius_arcsec
        ):
            cone_shards[url] = sz

    # Build narrow HEALPix12 ID ranges around each target to scan only tiny neighbor slices
    # Wait: reading full 250MB GaiaSource shards just for 5" cones is unnecessary if we pull
    # only the matching row groups and filter on `ra, dec`! Even faster: group targets by shard.
    wide_neighbors_map: Dict[int, List[Dict[str, float]]] = {sid: [] for sid in sids}
    targets_by_cone_shard: Dict[Tuple[str, int], List[Tuple[int, float, float]]] = {}
    for _, row in df_targets.iterrows():
        sid = int(row["source_id"])
        ra0, dec0 = float(row["ra"]), float(row["dec"])
        for url, sz in router.resolve_shards_for_cone("GaiaSource", ra0, dec0, radius_arcsec=search_radius_arcsec):
            targets_by_cone_shard.setdefault((url, sz), []).append((sid, ra0, dec0))

    def _scan_one_cone_shard(item: Tuple[Tuple[str, int], List[Tuple[int, float, float]]]) -> List[Tuple[int, Dict[str, float]]]:
        (url, sz), tlist = item
        cone_h12_ranges: List[Tuple[int, int]] = []
        for _, ra0, dec0 in tlist:
            for p13 in cone_healpix_prefixes(ra0, dec0, radius_arcsec=search_radius_arcsec, level=12):
                cone_h12_ranges.append(prefix_to_source_id_bounds(p13))
        rgs = router.get_shard_rowgroup_bounds(url, sz, id_column="source_id")
        needed_rgs = [
            rg for rg, lo, hi in rgs
            if any(not (c_hi < lo or c_lo > hi) for c_lo, c_hi in cone_h12_ranges)
        ]
        if not needed_rgs:
            return []
        df_nb, _ = read_parquet_table_shard(
            url, sz, columns=["source_id", "ra", "dec", "phot_g_mean_mag"], row_groups=needed_rgs
        )
        if df_nb.empty:
            return []
        ra_arr = df_nb["ra"].to_numpy(dtype=np.float64)
        dec_arr = df_nb["dec"].to_numpy(dtype=np.float64)
        sid_arr = df_nb["source_id"].to_numpy(dtype=np.int64)
        g_arr = df_nb["phot_g_mean_mag"].to_numpy(dtype=np.float64)
        r_deg = search_radius_arcsec / 3600.0
        found: List[Tuple[int, Dict[str, float]]] = []
        for t_sid, ra0, dec0 in tlist:
            cos_d = max(1e-5, math.cos(math.radians(dec0)))
            box = (np.abs(dec_arr - dec0) <= r_deg * 1.1) & (
                np.minimum(np.abs(ra_arr - ra0), 360.0 - np.abs(ra_arr - ra0)) * cos_d <= r_deg * 1.1
            )
            for idx in np.nonzero(box)[0]:
                nb_sid = int(sid_arr[idx])
                if nb_sid == t_sid:
                    continue
                sep = angular_sep_arcsec(ra0, dec0, float(ra_arr[idx]), float(dec_arr[idx]))
                if sep <= search_radius_arcsec:
                    found.append((t_sid, {
                        "neighbor_id": float(nb_sid),
                        "source": "GaiaSource",
                        "sep_arcsec": round(sep, 4),
                        "g_mag": round(float(g_arr[idx]), 4) if math.isfinite(g_arr[idx]) else 99.0,
                        "ra_deg": round(float(ra_arr[idx]), 7),
                        "dec_deg": round(float(dec_arr[idx]), 7),
                    }))
        return found

    cone_items = list(targets_by_cone_shard.items())
    if cone_items:
        with ThreadPoolExecutor(max_workers=min(8, len(cone_items))) as pool:
            for found_list in pool.map(_scan_one_cone_shard, cone_items):
                for t_sid, nb_dict in found_list:
                    wide_neighbors_map[t_sid].append(nb_dict)

    # 4. Assemble per-star NeighborDeBlendReport
    reports: Dict[int, NeighborDeBlendReport] = {}
    for _, row in df_targets.iterrows():
        sid = int(row["source_id"])
        ra0, dec0 = float(row["ra"]), float(row["dec"])
        g_mag = float(row["phot_g_mean_mag"]) if pd.notna(row["phot_g_mean_mag"]) else 99.0
        ruwe = float(row["ruwe"]) if pd.notna(row["ruwe"]) else 1.0
        blended = int(row["blended"]) if pd.notna(row["blended"]) else 0
        ipd_mp = int(row["ipd_frac_multi_peak"]) if pd.notna(row["ipd_frac_multi_peak"]) else 0

        merged_nbs: List[Dict[str, float]] = list(wide_neighbors_map.get(sid, []))
        n_sub = 0
        if not df_env.empty:
            sub_e = df_env[(df_env["parent_source_id"] == sid) & (df_env["matched_to_parent"] == 0)]
            for _, erow in sub_e.iterrows():
                # ESA Gaia DR4 distance_to_parent_source is in milliarcseconds (mas)
                sep_arcsec = float(erow["distance_to_parent_source"]) / 1000.0
                eg = float(erow["phot_g_mean_mag"]) if pd.notna(erow["phot_g_mean_mag"]) else 99.0
                if sep_arcsec <= search_radius_arcsec:
                    n_sub += 1
                    # Avoid double-counting if already in wide GaiaSource within 0.15"
                    if not any(abs(nb["sep_arcsec"] - sep_arcsec) < 0.15 and abs(nb["g_mag"] - eg) < 0.4 for nb in merged_nbs):
                        merged_nbs.append({
                            "neighbor_id": float(erow["source_id"]),
                            "source": "GaiaSourceEnvironment",
                            "sep_arcsec": round(sep_arcsec, 4),
                            "g_mag": round(eg, 4),
                            "ra_deg": round(float(erow["ra"]), 7),
                            "dec_deg": round(float(erow["dec"]), 7),
                        })

        merged_nbs.sort(key=lambda d: d["sep_arcsec"])
        pairs = [(d["sep_arcsec"], d["g_mag"]) for d in merged_nbs]
        max_blend_dep = compute_max_blend_eclipse_depth_mag(g_mag, pairs, max_radius_arcsec=search_radius_arcsec)
        obs_dep = float(observed_depths_mag.get(sid, 0.05))
        nearest = merged_nbs[0]["sep_arcsec"] if merged_nbs else 99.9
        brightest = min((d["g_mag"] for d in merged_nbs), default=99.0)

        if len(merged_nbs) == 0 and blended == 0 and ipd_mp <= 10:
            verdict = "CLEAN_ISOLATED"
            passed = True
        elif max_blend_dep < 0.45 * obs_dep and ipd_mp <= 15:
            verdict = "DEBLENDED_SAFE_BY_FLUX_BUDGET"
            passed = True
        else:
            verdict = "CONTAMINATED_NEIGHBOR_RISK"
            passed = False

        reports[sid] = NeighborDeBlendReport(
            source_id=sid,
            ra_deg=round(ra0, 7),
            dec_deg=round(dec0, 7),
            target_g_mag=round(g_mag, 4),
            ruwe=round(ruwe, 3),
            blended_flag=blended,
            ipd_frac_multi_peak=ipd_mp,
            n_subarcsec_env_companions=n_sub,
            n_wide_5arcsec_neighbors=len(wide_neighbors_map.get(sid, [])),
            nearest_neighbor_arcsec=round(nearest, 4),
            brightest_neighbor_g_mag=round(brightest, 4),
            max_possible_blend_depth_mag=round(max_blend_dep, 5),
            observed_signal_depth_mag=round(obs_dep, 5),
            verdict=verdict,
            passed_deblend_gate=passed,
            neighbors=merged_nbs,
        )
    return reports
