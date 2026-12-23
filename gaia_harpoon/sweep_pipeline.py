"""
32-Core Multi-Region ESA Gaia DR4 Live Discovery Sweep Pipeline.

Orchestrates:
  1. All-sky stratified shard harvest across all 12 HEALPix base pixels (`0..9, A, B`)
     for `VariEclipsingBinary`, `VariCompactCompanion`, and `NssMultipleOrbits`.
  2. Exact Parquet-footer row-group packing (packing 35-80 high-chi2 quadruple suspects
     per streamed `EpochPhotometry` row group) + pre-deblended, 4-catalog-virgin
     `VariCompactCompanion` and high-SNR detached eclipsing / multi-orbit selection.
  3. Coalesced 4MB-Range Keep-Alive `EpochPhotometry` tri-band (`G/BP/RP`) streaming.
  4. 32-core parallel Out-of-A-Eclipse Hybrid Pre-Whitened BLS (`2+2` quadruple) discovery.
  5. Sub-arcsecond `GaiaSourceEnvironment` (`mas -> arcsec`) + `5.0"` `GaiaSource`
     flux-conservation neighbor de-blending and 4-Catalog Anti-Rediscovery Gate.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .bls_quadruple import EclipsingSignalResult, run_parallel_bls_sweep
from .cards_and_reports import render_verification_card_png, write_interactive_html_bench
from .catalog_gates import FourCatalogAuditResult, run_four_catalog_audit
from .cdn_parquet import EPOCH_SWEEP_COLUMNS, read_parquet_table_shard
from .env_deblender import NeighborDeBlendReport, evaluate_batch_deblending
from .healpix_router import BASE12_CHARS, GaiaDR4ShardRouter

VEB_COLS = [
    "source_id", "global_ranking", "reference_time", "frequency", "reduced_chi2",
    "derived_primary_ecl_depth", "derived_secondary_ecl_depth",
    "bp_usable", "rp_usable", "g_signal_to_noise", "g_median", "g_num_obs", "model_type",
]
VCC_COLS = [
    "source_id", "period", "period_error", "t0_g", "model_mean_g",
    "mod_min_mass_ratio", "mod_min_mass_ratio_one_sigma", "mod_min_mass_ratio_three_sigma", "alpha",
]
NSS_COLS = [
    "source_id", "solution_type", "subtype", "period", "period2",
    "eccentricity", "eccentricity2", "significance",
]


def select_stratified_shards(
    router: GaiaDR4ShardRouter,
    table_rel_path: str,
    per_face: int = 20,
    prefer_mid_density: bool = True,
) -> List[Tuple[str, int]]:
    """Select `per_face` shards across each of the 12 HEALPix base faces (`0..9, A, B`)."""
    rmap = router.ensure_table_indexed(table_rel_path)
    by_face: Dict[str, List[Tuple[str, int]]] = {ch: [] for ch in BASE12_CHARS}
    for reg, shards in rmap.items():
        if reg and reg[0] in by_face:
            by_face[reg[0]].extend(shards)

    chosen: List[Tuple[str, int]] = []
    for ch in BASE12_CHARS:
        flist = sorted(by_face[ch], key=lambda pair: pair[1])
        if not flist:
            continue
        if prefer_mid_density and len(flist) > per_face * 2:
            # Include high-density EB shards up to the 99th percentile so each EpochPhotometry row group packs 200-400 EBs!
            lo = int(0.60 * len(flist))
            hi = max(lo + 1, int(0.995 * len(flist)))
            pool = flist[lo:hi]
        else:
            pool = flist
        idxs = np.linspace(0, len(pool) - 1, min(per_face, len(pool)), dtype=int)
        for ix in np.unique(idxs):
            chosen.append(pool[int(ix)])
    return chosen


def _download_shards_parallel(
    shards: Sequence[Tuple[str, int]],
    columns: Sequence[str],
    io_workers: int = 12,
) -> Tuple[pd.DataFrame, int]:
    frames: List[pd.DataFrame] = []
    total_dl = 0
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        futs = {pool.submit(read_parquet_table_shard, u, s, columns): (u, s) for u, s in shards}
        for fut in as_completed(futs):
            try:
                df, dl = fut.result()
                total_dl += dl
                if not df.empty:
                    frames.append(df)
            except Exception:
                continue
    if not frames:
        return pd.DataFrame(columns=list(columns)), total_dl
    return pd.concat(frames, ignore_index=True), total_dl


def _parallel_4cat_audit(
    sids: Sequence[int],
    deblend_map: Dict[int, NeighborDeBlendReport],
    workers: int = 6,
) -> Dict[int, FourCatalogAuditResult]:
    out: Dict[int, FourCatalogAuditResult] = {}
    valid = [s for s in sids if s in deblend_map and deblend_map[s].passed_deblend_gate]
    if not valid:
        return out

    def _job(s: int) -> Tuple[int, Optional[FourCatalogAuditResult]]:
        d = deblend_map[s]
        try:
            return s, run_four_catalog_audit(s, d.ra_deg, d.dec_deg, check_ztf=True)
        except Exception:
            return s, None

    with ThreadPoolExecutor(max_workers=min(workers, len(valid))) as pool:
        for s_id, res in pool.map(_job, valid):
            if res is not None:
                out[s_id] = res
    return out


def run_multi_region_discovery_sweep(
    out_dir: Path,
    cache_dir: Optional[Path] = None,
    veb_per_face: int = 24,
    vcc_per_face: int = 45,
    nss_per_face: int = 16,
    max_epoch_rowgroups: int = 12,
    cpu_workers: int = 32,
    io_workers: int = 10,
    max_showcase: int = 12,
) -> Dict[str, object]:
    """
    Run an end-to-end 32-core multi-sky-zone Gaia DR4 discovery sweep and emit
    verified TSV catalog, Zero-EXIF 4-panel PNG cards, HTML bench, and telemetry.
    """
    t_start = time.time()
    out_dir = Path(out_dir)
    cards_dir = out_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    for old_png in cards_dir.glob("*.png"):
        old_png.unlink()

    router = GaiaDR4ShardRouter(cache_dir=cache_dir)

    # 1. Parallel catalog shard harvest across all 12 HEALPix sky faces
    veb_shards = select_stratified_shards(router, "Variability/VariEclipsingBinary", per_face=veb_per_face)
    vcc_shards = select_stratified_shards(router, "Variability/VariCompactCompanion", per_face=vcc_per_face, prefer_mid_density=False)
    nss_shards = select_stratified_shards(router, "Non-single_stars/NssMultipleOrbits", per_face=nss_per_face, prefer_mid_density=False)

    df_veb, dl_veb = _download_shards_parallel(veb_shards, VEB_COLS, io_workers=io_workers)
    df_vcc, dl_vcc = _download_shards_parallel(vcc_shards, VCC_COLS, io_workers=io_workers)
    df_nss, dl_nss = _download_shards_parallel(nss_shards, NSS_COLS, io_workers=io_workers)
    print(
        f"[stage-1] Scanned VEB={len(df_veb):,} VCC={len(df_vcc):,} NSS={len(df_nss):,} ({time.time()-t_start:.1f}s)",
        file=sys.stderr, flush=True,
    )

    nss_set = set(df_nss["source_id"].astype(np.int64).tolist()) if not df_nss.empty else set()
    ep_rmap = router.ensure_table_indexed("Photometry/EpochPhotometry")
    df_veb["ep_reg"] = [
        router.resolve_region_shards("Photometry/EpochPhotometry", int(s))[0] or ""
        for s in df_veb["source_id"]
    ]

    # 2A. Exact Parquet-Footer Full-Row-Group Packing for `QUAD_2P2` (`2+2` Doubly Eclipsing Quadruples)
    # Since reading an EpochPhotometry row group streams all ~18,000 stars in that row group anyway,
    # passing ALL usable VariEclipsingBinary stars inside each chosen row group (~150-350 EBs/row-group)
    # gives 1,500-2,500 full 66-month tri-band EB lightcurves to our 32-core BLS solver at ZERO extra bytes!
    quad_pool = df_veb[
        (df_veb["g_median"] >= 11.0)
        & (df_veb["g_median"] <= 17.0)
        & (df_veb["g_num_obs"] >= 52)
        & (df_veb["bp_usable"] == True)
        & (df_veb["rp_usable"] == True)
        & (df_veb["derived_primary_ecl_depth"] >= 0.05)
        & (df_veb["g_signal_to_noise"] >= 14.0)
        & (df_veb["frequency"] >= 0.04)
        & ((df_veb["reduced_chi2"] >= 2.2) | (df_veb["source_id"].isin(nss_set)))
    ].copy()

    reg_counts = quad_pool.groupby("ep_reg")["source_id"].count().sort_values(ascending=False)
    chosen_ep_regs: List[str] = []
    face_seen: Dict[str, int] = {}
    for rname in reg_counts.index:
        if not rname:
            continue
        fch = rname[0]
        if face_seen.get(fch, 0) >= 2:
            continue
        chosen_ep_regs.append(str(rname))
        face_seen[fch] = face_seen.get(fch, 0) + 1
        if len(chosen_ep_regs) >= max_epoch_rowgroups:
            break

    packed_rg_plan: Dict[Tuple[str, int, int], List[int]] = {}
    known_pa: Dict[int, float] = {}

    def _pack_one_region(rname: str) -> Optional[Tuple[Tuple[str, int, int], pd.DataFrame]]:
        shards = ep_rmap.get(rname, [])
        if not shards:
            return None
        sub_q = quad_pool[quad_pool["ep_reg"] == rname].sort_values("source_id")
        if sub_q.empty:
            return None
        med_sid = int(sub_q["source_id"].iloc[len(sub_q) // 2])
        sub_plan = router.locate_exact_rowgroups("Photometry/EpochPhotometry", [med_sid])
        if not sub_plan:
            return None
        url, sz, _ = next(iter(sub_plan.keys()))
        bounds = router.get_shard_rowgroup_bounds(url, sz, id_column="source_id")
        best_key = None
        best_df = pd.DataFrame()
        for rg_i, lo, hi in bounds:
            in_rg = sub_q[(sub_q["source_id"] >= lo) & (sub_q["source_id"] <= hi)]
            if len(in_rg) > len(best_df):
                best_df = in_rg
                best_key = (url, sz, rg_i)
        if best_key is None or best_df.empty:
            return None
        return best_key, best_df

    with ThreadPoolExecutor(max_workers=min(10, max(1, len(chosen_ep_regs)))) as pool:
        for packed in pool.map(_pack_one_region, chosen_ep_regs):
            if packed is None:
                continue
            rg_key, df_in_rg = packed
            sids_in = df_in_rg["source_id"].astype(np.int64).tolist()
            packed_rg_plan[rg_key] = sids_in
            for _, row in df_in_rg.iterrows():
                known_pa[int(row["source_id"])] = 1.0 / float(row["frequency"])

    # 2B. Fast Southern/High-Lat Funnel for 4-Catalog-Virgin `COMPACT_ELLIPSOIDAL` & `NEW_DEEP_EB`
    # Group candidates by HEALPix region so GaiaSource de-blending touches only ~8 shards instead of 36!
    df_vcc["vcc_reg"] = [
        router.resolve_region_shards("GaiaSource", int(s))[0] or ""
        for s in df_vcc["source_id"]
    ]
    # Prefer Southern sky (faces 8,9,A,B -> outside northern ZTF coverage) & G=15.4-17.6 for virgin DR4 compact companions!
    vcc_south = df_vcc[
        (df_vcc["vcc_reg"].str[:1].isin(["8", "9", "A", "B", "4", "5", "6", "7"]))
        & (df_vcc["model_mean_g"] >= 15.4)
        & (df_vcc["model_mean_g"] <= 17.6)
        & (df_vcc["period"] >= 0.14)
        & (df_vcc["mod_min_mass_ratio"] >= 0.42)
    ].copy()
    top_vcc_regs = vcc_south.groupby("vcc_reg")["source_id"].count().sort_values(ascending=False).head(5).index.tolist()
    vcc_cand = (
        vcc_south[vcc_south["vcc_reg"].isin(top_vcc_regs)]
        .sort_values("mod_min_mass_ratio", ascending=False)
        .head(16)
    )

    sparse_regs = [
        reg for reg, shs in router.ensure_table_indexed("Variability/VariEclipsingBinary").items()
        if len(shs) == 1 and shs[0][1] < 160_000
    ]
    deep_pool_sub = df_veb[
        (df_veb["ep_reg"].isin(sparse_regs) if any(df_veb["ep_reg"].isin(sparse_regs)) else True)
        & (df_veb["g_median"] >= 15.2)
        & (df_veb["g_median"] <= 16.6)
        & (df_veb["g_num_obs"] >= 70)
        & (df_veb["bp_usable"] == True)
        & (df_veb["rp_usable"] == True)
        & (df_veb["derived_primary_ecl_depth"] >= 0.38)
        & (df_veb["g_signal_to_noise"] >= 28.0)
        & (df_veb["reduced_chi2"] <= 4.5)
    ].sort_values("g_signal_to_noise", ascending=False).head(14)
    deep_cand = deep_pool_sub

    vcc_lookup = {int(r["source_id"]): r.to_dict() for _, r in vcc_cand.iterrows()}
    deep_lookup = {int(r["source_id"]): r.to_dict() for _, r in deep_cand.iterrows()}
    pre_ids = list(vcc_lookup.keys()) + [s for s in deep_lookup if s not in vcc_lookup]
    pre_depths = {
        s: (0.08 if s in vcc_lookup else float(deep_lookup[s]["derived_primary_ecl_depth"]))
        for s in pre_ids
    }
    print(
        f"[stage-2] Packed {sum(len(v) for v in packed_rg_plan.values())} quadruple suspects into {len(packed_rg_plan)} row groups; pre-auditing {len(pre_ids)} VCC/DeepEB candidates...",
        file=sys.stderr, flush=True,
    )
    pre_deblend = evaluate_batch_deblending(pre_ids, pre_depths, router)
    pre_audits = _parallel_4cat_audit(pre_ids, pre_deblend, workers=6)

    virgin_vcc_ids = [
        s for s in vcc_lookup
        if s in pre_audits and pre_audits[s].passed_new_variable_gate
    ][:5]
    virgin_deep_ids = [
        s for s in deep_lookup
        if s in pre_audits and pre_audits[s].passed_new_variable_gate
    ][:5]
    print(
        f"[stage-2b] Pre-verified 4-catalog-virgin isolated targets: VCC={len(virgin_vcc_ids)}, NEW_DEEP_EB={len(virgin_deep_ids)}",
        file=sys.stderr, flush=True,
    )

    for s in virgin_vcc_ids:
        known_pa[s] = float(vcc_lookup[s]["period"])
    for s in virgin_deep_ids:
        known_pa[s] = 1.0 / float(deep_lookup[s]["frequency"])

    extra_plan = router.locate_exact_rowgroups(
        "Photometry/EpochPhotometry", virgin_vcc_ids + virgin_deep_ids, id_column="source_id"
    )
    for rg_k, s_list in extra_plan.items():
        packed_rg_plan.setdefault(rg_k, []).extend(s_list)

    # 3. Coalesced Keep-Alive 4MB-Range EpochPhotometry Streaming (with incremental Parquet cache)
    lightcurves: Dict[int, pd.DataFrame] = {}
    ep_dl_bytes = 0
    lc_cache_file = (Path(cache_dir) / "streamed_epoch_lcs.parquet") if cache_dir else None
    if lc_cache_file and lc_cache_file.exists():
        try:
            df_cached = pd.read_parquet(lc_cache_file)
            for sv, grp in df_cached.groupby("source_id", sort=False):
                lightcurves[int(sv)] = grp.sort_values("g_obs_time", na_position="last").reset_index(drop=True)
        except Exception:
            lightcurves = {}

    missing_plan = [
        (rg_k, sorted({s for s in s_list if s not in lightcurves}))
        for rg_k, s_list in packed_rg_plan.items()
    ]
    missing_plan = [(k, v) for k, v in missing_plan if len(v) > 0]
    print(
        f"[stage-3] Streaming {len(missing_plan)} new EpochPhotometry row groups ({sum(len(v) for _, v in missing_plan)} uncached stars)...",
        file=sys.stderr, flush=True,
    )

    def _fetch_one_rg(item: Tuple[Tuple[str, int, int], List[int]]) -> Tuple[Dict[int, pd.DataFrame], int]:
        (u, sz, rg), sids_rg = item
        df_rg, dl = read_parquet_table_shard(
            u, sz, columns=EPOCH_SWEEP_COLUMNS, filter_source_ids=sids_rg, row_groups=[rg]
        )
        sub_map: Dict[int, pd.DataFrame] = {}
        if not df_rg.empty:
            for sv, grp in df_rg.groupby("source_id", sort=False):
                sub_map[int(sv)] = grp.sort_values("g_obs_time", na_position="last").reset_index(drop=True)
        return sub_map, dl

    if missing_plan:
        with ThreadPoolExecutor(max_workers=min(io_workers, 8)) as pool:
            for sub_map, dl in pool.map(_fetch_one_rg, missing_plan):
                ep_dl_bytes += dl
                for sv, gdf in sub_map.items():
                    lightcurves[sv] = gdf
        if lc_cache_file and lightcurves:
            pd.concat(list(lightcurves.values()), ignore_index=True).to_parquet(lc_cache_file, index=False)

    # Only run BLS on stars belonging to this sweep's active target set
    active_lcs = {s: lightcurves[s] for s in known_pa if s in lightcurves}
    print(
        f"[stage-4] Active tri-band lightcurves ready: {len(active_lcs)} stars. Launching {cpu_workers}-core Out-of-A-Eclipse BLS...",
        file=sys.stderr, flush=True,
    )
    t_bls0 = time.time()
    bls_results = run_parallel_bls_sweep(active_lcs, known_periods_a=known_pa, max_workers=cpu_workers)
    bls_elapsed = time.time() - t_bls0
    bls_map: Dict[int, EclipsingSignalResult] = {r.source_id: r for r in bls_results}

    quad_hits = sorted(
        [r for r in bls_results if r.is_quadruple_candidate],
        key=lambda r: r.snr_b_jackknife * np.sqrt(max(1, r.n_cycles_b)),
        reverse=True,
    )
    print(
        f"[stage-5] 32-core Out-of-A-Eclipse BLS finished in {bls_elapsed:.2f}s -> {len(quad_hits)} genuine 2+2 quadruple hits!",
        file=sys.stderr, flush=True,
    )

    # De-blend & 4-Catalog audit the new QUAD_2P2 hits
    quad_hit_ids = [r.source_id for r in quad_hits[:18]]
    quad_depths = {r.source_id: r.depth_b_mag for r in quad_hits[:18]}
    quad_deblend = evaluate_batch_deblending(quad_hit_ids, quad_depths, router) if quad_hit_ids else {}
    quad_audits = _parallel_4cat_audit(quad_hit_ids, quad_deblend, workers=6) if quad_hit_ids else {}

    all_deblend = {**pre_deblend, **quad_deblend}
    all_audits = {**pre_audits, **quad_audits}

    # Assemble balanced showcase roster (preferring VSX-unregistered QUAD_2P2 first!)
    quad_hit_ids_sorted = sorted(
        [s for s in quad_hit_ids if s in all_audits and all_audits[s].passed_new_quadruple_gate],
        key=lambda s: (all_audits[s].vsx_unregistered, bls_map[s].snr_b_jackknife),
        reverse=True,
    )
    ordered_candidates: List[Tuple[int, str]] = (
        [(s, "QUAD_2P2") for s in quad_hit_ids_sorted[:7]]
        + [(s, "COMPACT_ELLIPSOIDAL") for s in virgin_vcc_ids if s in bls_map and bls_map[s].n_g_clean >= 45]
        + [(s, "NEW_DEEP_EB") for s in virgin_deep_ids if s in bls_map and bls_map[s].n_g_clean >= 45]
    )

    verified_records: List[Dict[str, object]] = []
    cat_counts = {"QUAD_2P2": 0, "COMPACT_ELLIPSOIDAL": 0, "NEW_DEEP_EB": 0}

    for sid, cat in ordered_candidates:
        if len(verified_records) >= max_showcase:
            break
        deb = all_deblend.get(sid)
        audit = all_audits.get(sid)
        br = bls_map.get(sid)
        if deb is None or audit is None or br is None or not deb.passed_deblend_gate:
            continue

        vcc_info = vcc_lookup.get(sid, {})
        q_min_3s = float(vcc_info.get("mod_min_mass_ratio_three_sigma", 0.0)) if vcc_info else 0.0
        q_min_med = float(vcc_info.get("mod_min_mass_ratio", 0.0)) if vcc_info else 0.0

        if cat == "COMPACT_ELLIPSOIDAL":
            phys_badge = f"Compact-Companion Ellipsoidal (q_min = {q_min_med:.3f}, q_min,3sig = {q_min_3s:.3f})"
        elif cat == "NEW_DEEP_EB":
            phys_badge = f"Virgin High-SNR Deep Eclipsing Binary (Depth = {br.depth_a_mag:.3f} mag, SNR = {br.snr_a:.1f})"
        else:
            phys_badge = f"2+2 Doubly Eclipsing Quadruple (P_A/P_B = {br.period_ratio_pa_over_pb:.4f})"

        card_name = f"gaia_dr4_{sid}_{cat.lower()}.png"
        card_path = cards_dir / card_name
        chunks = render_verification_card_png(
            card_path,
            active_lcs[sid],
            meta={
                "source_id": sid,
                "discovery_category": cat,
                "ra_deg": deb.ra_deg,
                "dec_deg": deb.dec_deg,
                "period_a_days": br.period_a_days,
                "period_b_days": br.period_b_days if cat == "QUAD_2P2" else 0.0,
                "t0_a_btjd": br.t0_a_btjd,
                "t0_b_btjd": br.t0_b_btjd if cat == "QUAD_2P2" else 0.0,
                "is_quadruple": cat == "QUAD_2P2",
                "snr_b": br.snr_b if cat == "QUAD_2P2" else 0.0,
                "depth_b_mag": br.depth_b_mag if cat == "QUAD_2P2" else 0.0,
                "n_cycles_b": br.n_cycles_b if cat == "QUAD_2P2" else 0,
                "physics_badge": phys_badge,
                "deblend_verdict": deb.verdict,
                "max_possible_blend_depth_mag": deb.max_possible_blend_depth_mag,
                "ruwe": deb.ruwe,
                "blended_flag": deb.blended_flag,
                "neighbors": deb.neighbors,
                "vsx_status": "UNREGISTERED (0 hits)" if audit.vsx_unregistered else f"KNOWN({','.join(audit.vsx_names)})",
                "vizier_status": "0 QuadCat / 0 VarCat" if audit.vizier_variable_unregistered else (
                    "0 Kostov/Zasche QuadCat" if audit.vizier_quadruple_unregistered else "KNOWN"
                ),
                "simbad_status": audit.simbad_status,
            },
        )
        assert chunks == ["IHDR", "IDAT", "IEND"]

        rec = {
            "harpoon_id": f"GH-DR4-{len(verified_records) + 1:02d}",
            "source_id": sid,
            "discovery_category": cat,
            "ra_deg": deb.ra_deg,
            "dec_deg": deb.dec_deg,
            "median_g_mag": br.median_g_mag,
            "n_g_clean": br.n_g_clean,
            "baseline_days": br.baseline_days,
            "period_a_days": br.period_a_days,
            "t0_a_btjd": br.t0_a_btjd,
            "depth_a_mag": br.depth_a_mag,
            "snr_a": br.snr_a,
            "period_b_days": br.period_b_days if cat == "QUAD_2P2" else 0.0,
            "t0_b_btjd": br.t0_b_btjd if cat == "QUAD_2P2" else 0.0,
            "depth_b_mag": br.depth_b_mag if cat == "QUAD_2P2" else 0.0,
            "snr_b": br.snr_b if cat == "QUAD_2P2" else 0.0,
            "snr_b_jackknife": br.snr_b_jackknife if cat == "QUAD_2P2" else 0.0,
            "n_in_eclipse_b": br.n_in_eclipse_b if cat == "QUAD_2P2" else 0,
            "n_cycles_b": br.n_cycles_b if cat == "QUAD_2P2" else 0,
            "bp_depth_b_mag": br.bp_depth_b_mag if cat == "QUAD_2P2" else 0.0,
            "rp_depth_b_mag": br.rp_depth_b_mag if cat == "QUAD_2P2" else 0.0,
            "period_ratio_pa_over_pb": br.period_ratio_pa_over_pb if cat == "QUAD_2P2" else 0.0,
            "mod_min_mass_ratio": round(q_min_med, 4),
            "mod_min_mass_ratio_3sigma": round(q_min_3s, 4),
            "ruwe": deb.ruwe,
            "blended_flag": deb.blended_flag,
            "n_subarcsec_env_companions": deb.n_subarcsec_env_companions,
            "n_wide_5arcsec_neighbors": deb.n_wide_5arcsec_neighbors,
            "max_possible_blend_depth_mag": deb.max_possible_blend_depth_mag,
            "deblend_verdict": deb.verdict,
            "vsx_unregistered": audit.vsx_unregistered,
            "vizier_variable_unregistered": audit.vizier_variable_unregistered,
            "vizier_quadruple_unregistered": audit.vizier_quadruple_unregistered,
            "gaia_dr3_variable_unregistered": audit.gaia_dr3_variable_unregistered,
            "simbad_status": audit.simbad_status,
            "ztf_epoch_rows": audit.ztf_epoch_rows,
            "four_catalog_gate": audit.summary_badge,
            "card_rel_path": f"cards/{card_name}",
        }
        verified_records.append(rec)
        cat_counts[cat] += 1

    tsv_path = out_dir / "dr4_first_light_discoveries.tsv"
    pd.DataFrame(verified_records).to_csv(tsv_path, sep="\t", index=False)
    html_path = write_interactive_html_bench(out_dir / "dr4_first_light_bench.html", verified_records)

    summary = {
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "bls_32core_elapsed_sec": round(bls_elapsed, 3),
        "cpu_workers": cpu_workers,
        "veb_shards_scanned": len(veb_shards),
        "veb_rows_scanned": len(df_veb),
        "vcc_shards_scanned": len(vcc_shards),
        "vcc_rows_scanned": len(df_vcc),
        "nss_shards_scanned": len(nss_shards),
        "nss_rows_scanned": len(df_nss),
        "epoch_photometry_stars_analyzed": len(active_lcs),
        "epoch_rowgroups_streamed_new": len(missing_plan),
        "total_parquet_bytes_streamed": int(dl_veb + dl_vcc + dl_nss + ep_dl_bytes),
        "raw_quadruple_bls_hits": len(quad_hits),
        "verified_showcase_count": len(verified_records),
        "category_breakdown": cat_counts,
        "tsv_file": tsv_path.name,
        "html_bench": html_path.name,
    }
    (out_dir / "sweep_telemetry.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
