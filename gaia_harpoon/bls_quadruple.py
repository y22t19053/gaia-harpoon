"""
32-Core Vectorized Box-Least-Squares (BLS) & Hybrid Eclipse Pre-Whitening Engine
for `2+2` Doubly Eclipsing Quadruples (`P_A`, `P_B`) and High-SNR Uncatalogued Variables.

Implements:
  1. Hybrid Fourier + Localized Dual-Gaussian primary eclipse pre-whitening (`P_A`).
  2. Strict non-harmonic rational ratio veto (`|P_B/P_A - p/q| / (p/q) < 0.025`, `1 <= p,q <= 8`)
     and Gaia 6-hour spin (`4.0 d^-1`) / beat-alias rejection.
  3. Fast NumPy phase-binned Box-Least-Squares (Kovacs, Zucker & Mazeh 2002) with
     10x local frequency zoom refinement.
  4. Leave-one-out (jackknife) multi-cycle transit gate (`>= 4` in-eclipse transits across
     `>= 3` distinct orbital cycles) and simultaneous `G + BP + RP` tri-band dimming check.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class EclipsingSignalResult:
    source_id: int
    n_g_clean: int
    baseline_days: float
    median_g_mag: float
    period_a_days: float
    t0_a_btjd: float
    depth_a_mag: float
    snr_a: float
    rms_raw_mag: float
    rms_after_a_mag: float
    period_b_days: float
    t0_b_btjd: float
    duration_b_phase: float
    depth_b_mag: float
    snr_b: float
    snr_b_jackknife: float
    sde_b: float
    n_in_eclipse_b: int
    n_cycles_b: int
    bp_depth_b_mag: float
    rp_depth_b_mag: float
    n_bp_in_eclipse_b: int
    n_rp_in_eclipse_b: int
    period_ratio_pa_over_pb: float
    nearest_harmonic_label: str
    nearest_harmonic_rel_dist: float
    is_quadruple_candidate: bool
    reject_reason: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def check_non_harmonic_ratio(p_a: float, p_b: float, max_int: int = 12, tol_rel: float = 0.025) -> Tuple[bool, str, float]:
    """
    Verify that `p_b` is NOT a rational harmonic `p/q` of `p_a` (`1 <= p, q <= max_int`,
    plus integer multiples/sub-multiples `N:1` and `1:N` up to `N = 25`)
    nor a Gaia 6-hour spin-rate (`f_spin = 4.0 d^-1`) beat alias.
    Returns `(is_independent, nearest_label, min_rel_distance)`.
    """
    if p_a <= 0 or p_b <= 0:
        return False, "invalid", 0.0
    ratio = p_b / p_a
    best_rel = 999.0
    best_lbl = "none"
    for p in range(1, max_int + 1):
        for q in range(1, max_int + 1):
            target = p / q
            rel = abs(ratio - target) / target
            if rel < best_rel:
                best_rel = rel
                best_lbl = f"{p}:{q}"
    for n_big in range(max_int + 1, 26):
        for target, lbl in ((float(n_big), f"{n_big}:1"), (1.0 / n_big, f"1:{n_big}")):
            rel = abs(ratio - target) / target
            if rel < best_rel:
                best_rel = rel
                best_lbl = lbl
    if best_rel < tol_rel:
        return False, best_lbl, best_rel

    # Check Gaia 6h spin frequency (4.0 d^-1) and 1d alias beats
    fa = 1.0 / p_a
    fb = 1.0 / p_b
    for f_alias, tag in ((4.0, "spin6h"), (8.0, "spin3h"), (1.0, "1d")):
        if abs(fb - f_alias) / f_alias < 0.015:
            return False, f"alias_{tag}", abs(fb - f_alias) / f_alias
        for k in (1, 2):
            for sign in (-1.0, 1.0):
                f_beat = abs(k * fa + sign * f_alias)
                if f_beat > 0 and abs(fb - f_beat) / f_beat < 0.012:
                    return False, f"beat_{k}fA_{tag}", abs(fb - f_beat) / f_beat

    return True, best_lbl, best_rel


def _circular_delta(phi: np.ndarray, center: float) -> np.ndarray:
    return ((phi - center + 0.5) % 1.0) - 0.5


def fit_and_prewhiten_period(
    t: np.ndarray,
    mag: np.ndarray,
    mag_err: np.ndarray,
    period: float,
    n_harmonics: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Fit a weighted Hybrid Fourier + Dual-Gaussian eclipse model at `period`
    to magnitudes `mag` (where larger mag = dimmer = eclipse dip).
    Returns `(model_mag, residual_mag, t0_primary, depth_primary_mag, snr_primary)`.
    """
    n = len(t)
    t_ref = float(np.median(t))
    phi = ((t - t_ref) / period) % 1.0
    w = 1.0 / np.clip(mag_err, 0.002, 0.5) ** 2

    # Locate candidate primary & secondary eclipse phase centers via 32-bin weighted mean
    nbins = 32
    b_idx = np.minimum(nbins - 1, (phi * nbins).astype(np.int32))
    med = float(np.median(mag))
    dm = mag - med
    w_sum = np.bincount(b_idx, weights=w, minlength=nbins)
    wy_sum = np.bincount(b_idx, weights=w * dm, minlength=nbins)
    bin_mean = np.where(w_sum > 0, wy_sum / np.maximum(w_sum, 1e-12), 0.0)

    b1 = int(np.argmax(bin_mean))
    phi1 = (b1 + 0.5) / nbins
    # Refine phi1 to weighted centroid of points within +-0.05 phase
    d1_init = _circular_delta(phi, phi1)
    m1 = (np.abs(d1_init) < 0.05) & (dm > 0)
    if np.count_nonzero(m1) >= 2:
        phi1 = (phi1 + float(np.average(d1_init[m1], weights=w[m1] * dm[m1]))) % 1.0

    # Secondary eclipse search at separation >= 0.20 in phase from phi1
    masked_bins = bin_mean.copy()
    for k in range(nbins):
        bc = (k + 0.5) / nbins
        if abs(_circular_delta(np.array([bc]), phi1)[0]) < 0.20:
            masked_bins[k] = -1e9
    b2 = int(np.argmax(masked_bins))
    phi2 = (b2 + 0.5) / nbins

    # Build regularized linear design matrix: [1, cos/sin harmonics, narrow+broad Gaussians at phi1 & phi2]
    max_harm = min(n_harmonics, max(1, (n - 10) // 4))
    cols = [np.ones(n, dtype=np.float64)]
    for k in range(1, max_harm + 1):
        ang = 2.0 * np.pi * k * phi
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))

    d1 = _circular_delta(phi, phi1)
    d2 = _circular_delta(phi, phi2)
    for sig in (0.008, 0.020, 0.045):
        cols.append(np.exp(-0.5 * (d1 / sig) ** 2))
        cols.append(np.exp(-0.5 * (d2 / sig) ** 2))

    X = np.column_stack(cols)
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = mag * sw
    # Ridge regularization prevents ringing in sparse phase gaps
    ata = Xw.T @ Xw
    reg = np.eye(ata.shape[0]) * (2e-4 * float(np.mean(w)))
    reg[0, 0] = 0.0
    beta = np.linalg.solve(ata + reg, Xw.T @ yw)
    model = X @ beta
    resid = mag - model

    # Evaluate model on fine phase grid for primary depth & T0
    grid_phi = np.linspace(0.0, 1.0, 500, endpoint=False)
    g_cols = [np.ones_like(grid_phi)]
    for k in range(1, max_harm + 1):
        ang = 2.0 * np.pi * k * grid_phi
        g_cols.append(np.cos(ang))
        g_cols.append(np.sin(ang))
    gd1 = _circular_delta(grid_phi, phi1)
    gd2 = _circular_delta(grid_phi, phi2)
    for sig in (0.008, 0.020, 0.045):
        g_cols.append(np.exp(-0.5 * (gd1 / sig) ** 2))
        g_cols.append(np.exp(-0.5 * (gd2 / sig) ** 2))
    g_curve = np.column_stack(g_cols) @ beta
    idx_max = int(np.argmax(g_curve))
    phi_ecl = float(grid_phi[idx_max])
    base_mag = float(np.percentile(g_curve, 20))
    depth_a = float(max(0.0, g_curve[idx_max] - base_mag))
    t0_a = t_ref + phi_ecl * period
    rms_res = float(np.maximum(1e-4, np.median(np.abs(resid - np.median(resid))) * 1.4826))
    in_a = np.abs(_circular_delta(phi, phi_ecl)) < 0.045
    n_in_a = max(1, int(np.count_nonzero(in_a)))
    snr_a = float(depth_a * np.sqrt(n_in_a) / rms_res)
    return model, resid, t0_a, depth_a, snr_a


def fast_bls_search(
    t: np.ndarray,
    dmag: np.ndarray,
    w: np.ndarray,
    freqs: np.ndarray,
    nbins: int = 40,
    q_widths_bins: Sequence[int] = (1, 2, 3, 4),
    veto_period_a: Optional[float] = None,
) -> Tuple[float, float, float, float, np.ndarray]:
    """
    Vectorized phase-binned Box-Least-Squares (Kovacs, Zucker & Mazeh 2002)
    searching for positive magnitude dips (`dmag > 0`).
    Returns `(best_period, best_phi0, best_q, sde, power_spectrum)`.
    """
    y = dmag - float(np.average(dmag, weights=w))
    w_norm = w / float(np.sum(w))
    wy = w_norm * y
    t0 = float(t[0])
    dt = t - t0

    powers = np.zeros(len(freqs), dtype=np.float64)
    best_sr = -1.0
    best_freq = float(freqs[0])
    best_phi0 = 0.0
    best_q = 2.0 / nbins

    for idx, f in enumerate(freqs):
        p = 1.0 / float(f)
        if veto_period_a is not None:
            ok_nh, _, _ = check_non_harmonic_ratio(veto_period_a, p)
            if not ok_nh:
                continue

        b_idx = ((dt * f) % 1.0 * nbins).astype(np.int32)
        r_b = np.bincount(b_idx, weights=w_norm, minlength=nbins)
        s_b = np.bincount(b_idx, weights=wy, minlength=nbins)

        # Circular prefix sums for O(nbins) multi-width box evaluation
        r_ext = np.concatenate([np.zeros(1), np.cumsum(np.concatenate([r_b, r_b[: max(q_widths_bins)]]))])
        s_ext = np.concatenate([np.zeros(1), np.cumsum(np.concatenate([s_b, s_b[: max(q_widths_bins)]]))])

        f_best = 0.0
        f_b0 = 0
        f_w = 2
        for wb in q_widths_bins:
            r_win = r_ext[wb : wb + nbins] - r_ext[:nbins]
            s_win = s_ext[wb : wb + nbins] - s_ext[:nbins]
            # Require positive dimming (s_win > 0) and non-degenerate bin support
            valid = (s_win > 0.0) & (r_win > 0.012) & (r_win < 0.35)
            if not np.any(valid):
                continue
            denom = r_win * (1.0 - r_win)
            sr2 = np.where(valid, (s_win * s_win) / np.maximum(denom, 1e-12), 0.0)
            k_max = int(np.argmax(sr2))
            val = float(sr2[k_max])
            if val > f_best:
                f_best = val
                f_b0 = k_max
                f_w = wb

        sr = float(np.sqrt(f_best))
        powers[idx] = sr
        if sr > best_sr:
            best_sr = sr
            best_freq = float(f)
            best_phi0 = ((f_b0 + 0.5 * f_w) / nbins) % 1.0
            best_q = f_w / float(nbins)

    pos_p = powers[powers > 0]
    if len(pos_p) >= 20:
        med_p = float(np.median(pos_p))
        mad_p = float(np.maximum(1e-9, np.median(np.abs(pos_p - med_p)) * 1.4826))
        sde = (best_sr - med_p) / mad_p
    else:
        sde = 0.0

    best_period = 1.0 / best_freq
    # Convert t0-referenced phase to absolute epoch
    best_t0 = t0 + best_phi0 * best_period
    return best_period, best_t0, best_q, float(sde), powers


def analyze_star_lightcurve(
    source_id: int,
    df_lc: pd.DataFrame,
    known_period_a: Optional[float] = None,
    min_period_b: float = 0.23,
    max_period_b: float = 35.0,
) -> EclipsingSignalResult:
    """
    Full single-star two-period eclipsing analysis on a 66-month Gaia DR4
    `EpochPhotometry` DataFrame (`G`, `BP`, `RP`).
    """
    g_mask = (
        df_lc["g_obs_time"].notna()
        & df_lc["g_mag"].notna()
        & df_lc["g_flux"].notna()
        & df_lc["g_flux_error"].notna()
        & (df_lc["g_flux"] > 0)
        & (df_lc["g_flux_over_error"] > 5.0)
    )
    gdf = df_lc.loc[g_mask].sort_values("g_obs_time")
    n_g = len(gdf)
    if n_g < 45:
        return _empty_result(source_id, n_g, "insufficient_clean_g_transits")

    t_g = gdf["g_obs_time"].to_numpy(dtype=np.float64)
    mag_g = gdf["g_mag"].to_numpy(dtype=np.float64)
    # Convert flux SNR to magnitude uncertainty: sigma_m = 1.085736 / SNR_flux, floored at 0.003 mag
    err_g = np.maximum(0.003, 1.0857362 / gdf["g_flux_over_error"].to_numpy(dtype=np.float64))
    baseline = float(t_g[-1] - t_g[0])
    if baseline < 180.0:
        return _empty_result(source_id, n_g, "short_time_baseline")

    med_g = float(np.median(mag_g))
    rms_raw = float(np.maximum(1e-4, np.median(np.abs(mag_g - med_g)) * 1.4826))
    w_g = 1.0 / (err_g ** 2 + (0.004) ** 2)

    # 1. Determine or refine P_A
    if known_period_a is not None and known_period_a > 0.08:
        p_a = float(known_period_a)
    else:
        f_min_a = max(2.5 / baseline, 1.0 / max_period_b)
        f_max_a = 1.0 / min_period_b
        df_a = 0.25 / baseline
        freqs_a = np.arange(f_min_a, f_max_a, df_a)
        p_a, _, _, _, _ = fast_bls_search(t_g, mag_g - med_g, w_g, freqs_a, nbins=40)

    # Check if 2 * P_A gives a significantly better two-eclipse fit (classic half-period EB alias)
    _, res_1x, t0_1x, dep_1x, snr_1x = fit_and_prewhiten_period(t_g, mag_g, err_g, p_a)
    _, res_2x, t0_2x, dep_2x, snr_2x = fit_and_prewhiten_period(t_g, mag_g, err_g, 2.0 * p_a)
    chi1 = float(np.sum(((res_1x) / err_g) ** 2))
    chi2 = float(np.sum(((res_2x) / err_g) ** 2))
    if chi2 < 0.82 * chi1 and 2.0 * p_a <= 60.0:
        p_a = 2.0 * p_a
        res_a, t0_a, dep_a, snr_a = res_2x, t0_2x, dep_2x, snr_2x
    else:
        res_a, t0_a, dep_a, snr_a = res_1x, t0_1x, dep_1x, snr_1x

    rms_after_a = float(np.maximum(1e-4, np.median(np.abs(res_a - np.median(res_a))) * 1.4826))

    # Mask out primary & secondary eclipse cores of Binary A so sharp Algol under-fits
    # can NEVER leak false dips into the secondary BLS search for Binary B!
    phi_a_fold = ((t_g - t0_a) / p_a) % 1.0
    outside_a_eclipses = (
        (np.abs(_circular_delta(phi_a_fold, 0.0)) > 0.065)
        & (np.abs(_circular_delta(phi_a_fold, 0.5)) > 0.055)
    )
    if np.count_nonzero(outside_a_eclipses) < 35:
        return _empty_result(source_id, n_g, "insufficient_out_of_A_eclipse_transits")

    t_clean = t_g[outside_a_eclipses]
    res_clean = res_a[outside_a_eclipses]
    w_clean = w_g[outside_a_eclipses]

    # 2. Coarse + 10x Zoom BLS search for non-harmonic secondary eclipsing binary P_B on out-of-A-eclipse transits
    f_min_b = max(3.0 / baseline, 1.0 / max_period_b)
    f_max_b = 1.0 / min_period_b
    df_coarse = 0.22 / baseline
    freqs_b = np.arange(f_min_b, f_max_b, df_coarse)
    if len(freqs_b) > 45000:
        freqs_b = np.linspace(f_min_b, f_max_b, 45000)

    p_b_coarse, _, _, sde_b, _ = fast_bls_search(
        t_clean, res_clean, w_clean, freqs_b, nbins=40, q_widths_bins=(1, 2, 3, 4), veto_period_a=p_a
    )

    # Fine 10x zoom around best coarse frequency
    fb0 = 1.0 / p_b_coarse
    zoom_half = 4.0 * df_coarse
    freqs_zoom = np.linspace(max(f_min_b, fb0 - zoom_half), min(f_max_b, fb0 + zoom_half), 320)
    p_b, t0_b, q_b, _, _ = fast_bls_search(
        t_clean, res_clean, w_clean, freqs_zoom, nbins=50, q_widths_bins=(1, 2, 3, 4, 5), veto_period_a=p_a
    )

    ok_nh, harm_lbl, harm_dist = check_non_harmonic_ratio(p_a, p_b)

    # 3. Physical eclipse & multi-cycle jackknife verification on P_B (strictly outside Binary A eclipses!)
    phi_b = ((t_clean - t0_b) / p_b) % 1.0
    dphi_b = np.abs(_circular_delta(phi_b, 0.0))
    half_w = max(0.018, 0.55 * q_b)
    in_b = dphi_b <= half_w
    out_b = dphi_b > max(0.08, 1.5 * q_b)

    n_in_b = int(np.count_nonzero(in_b))
    if n_in_b < 4 or np.count_nonzero(out_b) < 20:
        return EclipsingSignalResult(
            source_id=source_id, n_g_clean=n_g, baseline_days=baseline, median_g_mag=med_g,
            period_a_days=p_a, t0_a_btjd=t0_a, depth_a_mag=dep_a, snr_a=snr_a,
            rms_raw_mag=rms_raw, rms_after_a_mag=rms_after_a,
            period_b_days=p_b, t0_b_btjd=t0_b, duration_b_phase=q_b, depth_b_mag=0.0,
            snr_b=0.0, snr_b_jackknife=0.0, sde_b=sde_b, n_in_eclipse_b=n_in_b, n_cycles_b=0,
            bp_depth_b_mag=0.0, rp_depth_b_mag=0.0, n_bp_in_eclipse_b=0, n_rp_in_eclipse_b=0,
            period_ratio_pa_over_pb=p_a / p_b, nearest_harmonic_label=harm_lbl,
            nearest_harmonic_rel_dist=harm_dist, is_quadruple_candidate=False,
            reject_reason="fewer_than_4_out_of_A_in_eclipse_transits_on_PB",
        )

    out_med = float(np.median(res_clean[out_b]))
    out_mad_sigma = float(np.maximum(0.0025, np.median(np.abs(res_clean[out_b] - out_med)) * 1.4826))
    in_vals = res_clean[in_b] - out_med
    in_w = w_clean[in_b]
    depth_b = float(np.average(in_vals, weights=in_w))
    snr_b = float(depth_b * np.sqrt(n_in_b) / out_mad_sigma)

    # Jackknife (drop single deepest transit) to prevent single cosmic-ray / bad-scan spikes
    sorted_in = np.sort(in_vals)
    jk_vals = sorted_in[:-1]
    jk_depth = float(np.mean(jk_vals)) if len(jk_vals) > 0 else 0.0
    snr_b_jk = float(jk_depth * np.sqrt(max(1, len(jk_vals))) / out_mad_sigma)

    # Count distinct orbital epochs with actual positive dimming (> 1.8 * out_mad_sigma)
    dim_mask = in_b & ((res_clean - out_med) > max(0.012, 1.8 * out_mad_sigma))
    cycle_ids = np.floor((t_clean[dim_mask] - t0_b + 0.5 * p_b) / p_b).astype(np.int64)
    n_cycles_b = int(len(np.unique(cycle_ids)))

    # 4. Tri-band Chromatic Coincidence (BP & RP simultaneous dimming at P_B, T0_B outside A eclipses)
    bp_dep_b, n_bp_in = _measure_band_secondary_dip(df_lc, "bp", p_a, t0_a, p_b, t0_b, half_w)
    rp_dep_b, n_rp_in = _measure_band_secondary_dip(df_lc, "rp", p_a, t0_a, p_b, t0_b, half_w)

    # Final strict quadruple gate
    reasons: List[str] = []
    if not ok_nh:
        reasons.append(f"harmonic_or_alias_{harm_lbl}")
    if depth_b < 0.018:
        reasons.append("shallow_depth_b")
    if snr_b < 8.0:
        reasons.append("low_snr_b")
    if snr_b_jk < 5.8:
        reasons.append("single_spike_jackknife_fail")
    if sde_b < 5.8:
        reasons.append("low_bls_sde_b")
    if n_cycles_b < 3:
        reasons.append("fewer_than_3_distinct_eclipsed_cycles")
    chromatic_ok = (
        (n_bp_in >= 2 and bp_dep_b > 0.008) and (n_rp_in >= 2 and rp_dep_b > 0.008)
    ) or (
        (n_bp_in + n_rp_in >= 3) and (bp_dep_b + rp_dep_b > 0.020) and min(bp_dep_b, rp_dep_b) > -0.006
    )
    if not chromatic_ok:
        reasons.append("failed_bp_rp_chromatic_coincidence")

    is_quad = len(reasons) == 0
    return EclipsingSignalResult(
        source_id=source_id,
        n_g_clean=n_g,
        baseline_days=round(baseline, 3),
        median_g_mag=round(med_g, 4),
        period_a_days=round(p_a, 7),
        t0_a_btjd=round(t0_a, 5),
        depth_a_mag=round(dep_a, 4),
        snr_a=round(snr_a, 2),
        rms_raw_mag=round(rms_raw, 4),
        rms_after_a_mag=round(rms_after_a, 4),
        period_b_days=round(p_b, 7),
        t0_b_btjd=round(t0_b, 5),
        duration_b_phase=round(q_b, 4),
        depth_b_mag=round(depth_b, 4),
        snr_b=round(snr_b, 2),
        snr_b_jackknife=round(snr_b_jk, 2),
        sde_b=round(sde_b, 2),
        n_in_eclipse_b=n_in_b,
        n_cycles_b=n_cycles_b,
        bp_depth_b_mag=round(bp_dep_b, 4),
        rp_depth_b_mag=round(rp_dep_b, 4),
        n_bp_in_eclipse_b=n_bp_in,
        n_rp_in_eclipse_b=n_rp_in,
        period_ratio_pa_over_pb=round(p_a / p_b, 6),
        nearest_harmonic_label=harm_lbl,
        nearest_harmonic_rel_dist=round(harm_dist, 5),
        is_quadruple_candidate=is_quad,
        reject_reason="PASS" if is_quad else ";".join(reasons),
    )


def _measure_band_secondary_dip(
    df_lc: pd.DataFrame,
    band: str,
    p_a: float,
    t0_a: float,
    p_b: float,
    t0_b: float,
    half_w: float,
) -> Tuple[float, int]:
    t_col = f"{band}_obs_time"
    m_col = f"{band}_mag"
    snr_col = f"{band}_flux_over_error"
    if t_col not in df_lc or m_col not in df_lc:
        return 0.0, 0
    mask = df_lc[t_col].notna() & df_lc[m_col].notna()
    if snr_col in df_lc:
        mask = mask & (df_lc[snr_col] > 3.0)
    sub = df_lc.loc[mask]
    if len(sub) < 25:
        return 0.0, 0
    tb = sub[t_col].to_numpy(dtype=np.float64)
    mb = sub[m_col].to_numpy(dtype=np.float64)
    eb = (
        np.maximum(0.005, 1.0857362 / sub[snr_col].to_numpy(dtype=np.float64))
        if snr_col in sub
        else np.full(len(tb), 0.02)
    )
    _, res_b, _, _, _ = fit_and_prewhiten_period(tb, mb, eb, p_a, n_harmonics=3)
    phi_a = ((tb - t0_a) / p_a) % 1.0
    out_a = (np.abs(_circular_delta(phi_a, 0.0)) > 0.065) & (np.abs(_circular_delta(phi_a, 0.5)) > 0.055)
    tb = tb[out_a]
    res_b = res_b[out_a]
    if len(tb) < 15:
        return 0.0, 0
    phi = ((tb - t0_b) / p_b) % 1.0
    dphi = np.abs(_circular_delta(phi, 0.0))
    in_m = dphi <= max(half_w, 0.025)
    out_m = dphi > 0.10
    n_in = int(np.count_nonzero(in_m))
    if n_in == 0 or np.count_nonzero(out_m) < 10:
        return 0.0, n_in
    out_med = float(np.median(res_b[out_m]))
    dip = float(np.median(res_b[in_m]) - out_med)
    return dip, n_in


def _empty_result(source_id: int, n_g: int, reason: str) -> EclipsingSignalResult:
    return EclipsingSignalResult(
        source_id=source_id, n_g_clean=n_g, baseline_days=0.0, median_g_mag=0.0,
        period_a_days=0.0, t0_a_btjd=0.0, depth_a_mag=0.0, snr_a=0.0,
        rms_raw_mag=0.0, rms_after_a_mag=0.0, period_b_days=0.0, t0_b_btjd=0.0,
        duration_b_phase=0.0, depth_b_mag=0.0, snr_b=0.0, snr_b_jackknife=0.0,
        sde_b=0.0, n_in_eclipse_b=0, n_cycles_b=0, bp_depth_b_mag=0.0, rp_depth_b_mag=0.0,
        n_bp_in_eclipse_b=0, n_rp_in_eclipse_b=0, period_ratio_pa_over_pb=0.0,
        nearest_harmonic_label="none", nearest_harmonic_rel_dist=0.0,
        is_quadruple_candidate=False, reject_reason=reason,
    )


def _worker_entry(task: Tuple[int, pd.DataFrame, Optional[float]]) -> EclipsingSignalResult:
    sid, df_lc, p_a = task
    return analyze_star_lightcurve(sid, df_lc, known_period_a=p_a)


def run_parallel_bls_sweep(
    lightcurves: Dict[int, pd.DataFrame],
    known_periods_a: Optional[Dict[int, float]] = None,
    max_workers: int = 32,
) -> List[EclipsingSignalResult]:
    """Execute 32-core parallel hybrid pre-whitening + BLS quadruple search."""
    tasks = [
        (int(sid), df, (known_periods_a or {}).get(int(sid)))
        for sid, df in lightcurves.items()
    ]
    if not tasks:
        return []
    if max_workers <= 1 or len(tasks) <= 3:
        return [_worker_entry(t) for t in tasks]
    workers = min(max_workers, len(tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_worker_entry, tasks, chunksize=max(1, len(tasks) // (workers * 2))))
