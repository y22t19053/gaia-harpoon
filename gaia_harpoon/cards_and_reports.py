"""
Zero-EXIF (`IHDR/IDAT/IEND` Strictly) Four-Panel Diagnostic Verification Cards,
Interactive HTML Lightcurve Bench, and First-Light Discovery Dossier Builder.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .bls_quadruple import fit_and_prewhiten_period


def inspect_png_chunks(png_path: Path) -> List[str]:
    """Return the exact ordered sequence of PNG chunk tags in `png_path`."""
    raw = Path(png_path).read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return ["INVALID_PNG_HEADER"]
    pos = 8
    chunks: List[str] = []
    while pos + 8 <= len(raw):
        ln = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunks.append(raw[pos + 4 : pos + 8].decode("ascii", "replace"))
        pos += 12 + ln
    return chunks


def strip_png_to_minimal_rgb(png_path: Path) -> List[str]:
    """
    Re-encode `png_path` in-place to pure 8-bit RGB containing strictly
    `['IHDR', 'IDAT', 'IEND']` (zero EXIF, zero tEXt, zero iCCP, zero pHYs).
    """
    target = Path(png_path)
    with Image.open(target) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        raw_rgb = rgb.tobytes()

    stride = w * 3
    scanlines = bytearray()
    for y in range(h):
        scanlines.append(0)
        scanlines.extend(raw_rgb[y * stride : (y + 1) * stride])
    compressed = zlib.compress(bytes(scanlines), level=9)

    def _pack_chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    clean_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _pack_chunk(b"IHDR", ihdr)
        + _pack_chunk(b"IDAT", compressed)
        + _pack_chunk(b"IEND", b"")
    )
    target.write_bytes(clean_bytes)
    chunks = inspect_png_chunks(target)
    if chunks != ["IHDR", "IDAT", "IEND"]:
        raise RuntimeError(f"PNG hygiene failure on {target.name}: {chunks}")
    return chunks


def render_verification_card_png(
    out_png: Path,
    df_lc: pd.DataFrame,
    meta: Dict[str, object],
) -> List[str]:
    """
    Render a 4-panel `1600x1080` publication-grade Gaia DR4 verification card
    and strip it immediately to strictly `['IHDR', 'IDAT', 'IEND']`.
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    sid = int(meta["source_id"])
    category = str(meta.get("discovery_category", "GAIA_DR4_CANDIDATE"))
    ra = float(meta.get("ra_deg", 0.0))
    dec = float(meta.get("dec_deg", 0.0))
    p_a = float(meta.get("period_a_days", 1.0))
    p_b = float(meta.get("period_b_days", 0.0))
    t0_a = float(meta.get("t0_a_btjd", 0.0))
    t0_b = float(meta.get("t0_b_btjd", 0.0))
    is_quad = bool(meta.get("is_quadruple", False))

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.8), dpi=100)
    fig.patch.set_facecolor("#0b101b")
    for ax in axes.flat:
        ax.set_facecolor("#121a2b")
        for sp in ax.spines.values():
            sp.set_color("#2c3b59")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.7, alpha=0.8)

    g_sub = df_lc[df_lc["g_obs_time"].notna() & df_lc["g_mag"].notna() & (df_lc["g_flux_over_error"] > 5.0)].sort_values("g_obs_time")
    bp_sub = df_lc[df_lc["bp_obs_time"].notna() & df_lc["bp_mag"].notna() & (df_lc["bp_flux_over_error"] > 3.0)].sort_values("bp_obs_time")
    rp_sub = df_lc[df_lc["rp_obs_time"].notna() & df_lc["rp_mag"].notna() & (df_lc["rp_flux_over_error"] > 3.0)].sort_values("rp_obs_time")

    t_g = g_sub["g_obs_time"].to_numpy(dtype=np.float64)
    m_g = g_sub["g_mag"].to_numpy(dtype=np.float64)
    e_g = np.maximum(0.003, 1.0857362 / g_sub["g_flux_over_error"].to_numpy(dtype=np.float64))

    # Panel 1: 66-month Tri-Band Epoch Lightcurve
    ax1 = axes[0, 0]
    if len(bp_sub) > 0:
        ax1.scatter(bp_sub["bp_obs_time"], bp_sub["bp_mag"], s=14, c="#60a5fa", alpha=0.75, label=f"BP (N={len(bp_sub)})")
    ax1.scatter(t_g, m_g, s=18, c="#facc15", alpha=0.92, label=f"G (N={len(g_sub)})")
    if len(rp_sub) > 0:
        ax1.scatter(rp_sub["rp_obs_time"], rp_sub["rp_mag"], s=14, c="#f87171", alpha=0.75, label=f"RP (N={len(rp_sub)})")
    ax1.invert_yaxis()
    ax1.set_xlabel("Gaia Observation Time [BJD - 2455197.5 TCB, days]", fontsize=10)
    ax1.set_ylabel("Apparent Magnitude [mag]", fontsize=10)
    ax1.set_title(f"A. 66-Month Gaia DR4 Tri-Band Epoch Photometry (G_med={np.median(m_g):.3f})", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    # Panel 2: Primary Period P_A Phase-Folded Lightcurve + Model
    ax2 = axes[0, 1]
    mod_g, res_g, t0_fit_a, dep_a, snr_a = fit_and_prewhiten_period(t_g, m_g, e_g, p_a)
    t_ref_a = t0_a if t0_a > 0 else t0_fit_a
    phi_a = (((t_g - t_ref_a) / p_a + 0.5) % 1.0) - 0.5
    order_a = np.argsort(phi_a)
    ax2.errorbar(phi_a, m_g, yerr=e_g, fmt="o", ms=4.2, color="#facc15", ecolor="#854d0e", alpha=0.88, label="G folded")
    ax2.plot(phi_a[order_a], mod_g[order_a], color="#38bdf8", lw=2.0, label="Hybrid A-model")
    if len(bp_sub) >= 15:
        tb = bp_sub["bp_obs_time"].to_numpy(dtype=np.float64)
        mb = bp_sub["bp_mag"].to_numpy(dtype=np.float64) - float(np.median(bp_sub["bp_mag"]) - np.median(m_g))
        ph_b = (((tb - t_ref_a) / p_a + 0.5) % 1.0) - 0.5
        ax2.scatter(ph_b, mb, s=11, c="#60a5fa", alpha=0.55, label="BP (shifted)")
    if len(rp_sub) >= 15:
        tr = rp_sub["rp_obs_time"].to_numpy(dtype=np.float64)
        mr = rp_sub["rp_mag"].to_numpy(dtype=np.float64) - float(np.median(rp_sub["rp_mag"]) - np.median(m_g))
        ph_r = (((tr - t_ref_a) / p_a + 0.5) % 1.0) - 0.5
        ax2.scatter(ph_r, mr, s=11, c="#f87171", alpha=0.55, label="RP (shifted)")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.5, 0.5)
    ax2.set_xlabel(f"Orbital Phase on P_A = {p_a:.6f} d", fontsize=10)
    ax2.set_ylabel("Magnitude [mag]", fontsize=10)
    ax2.set_title(f"B. Primary Binary / Orbit Fold (P_A = {p_a:.6f} d, Depth = {dep_a:.3f} mag, SNR = {snr_a:.1f})", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    # Panel 3: Secondary Binary P_B Pre-Whitened Fold (Quadruples, strictly Out-of-A-Eclipse!) OR Multi-Band Color Audit
    ax3 = axes[1, 0]
    if is_quad and p_b > 0:
        phi_a0 = ((t_g - t_ref_a) / p_a) % 1.0
        out_a_g = (np.abs(((phi_a0 + 0.5) % 1.0) - 0.5) > 0.065) & (np.abs(((phi_a0 - 0.5 + 0.5) % 1.0) - 0.5) > 0.055)
        phi_b = (((t_g[out_a_g] - t0_b) / p_b + 0.5) % 1.0) - 0.5
        ax3.errorbar(phi_b, res_g[out_a_g], yerr=e_g[out_a_g], fmt="o", ms=4.8, color="#34d399", ecolor="#065f46", alpha=0.94, label="G (out-of-A-ecl)")
        if len(bp_sub) >= 20:
            tb = bp_sub["bp_obs_time"].to_numpy(dtype=np.float64)
            mb = bp_sub["bp_mag"].to_numpy(dtype=np.float64)
            eb = np.maximum(0.005, 1.0857362 / bp_sub["bp_flux_over_error"].to_numpy(dtype=np.float64))
            _, res_bp, _, _, _ = fit_and_prewhiten_period(tb, mb, eb, p_a, n_harmonics=3)
            pa_bp = ((tb - t_ref_a) / p_a) % 1.0
            oa_bp = (np.abs(((pa_bp + 0.5) % 1.0) - 0.5) > 0.065) & (np.abs(((pa_bp - 0.5 + 0.5) % 1.0) - 0.5) > 0.055)
            ph_bp2 = (((tb[oa_bp] - t0_b) / p_b + 0.5) % 1.0) - 0.5
            ax3.scatter(ph_bp2, res_bp[oa_bp], s=16, c="#60a5fa", alpha=0.78, label="BP (out-of-A-ecl)")
        if len(rp_sub) >= 20:
            tr = rp_sub["rp_obs_time"].to_numpy(dtype=np.float64)
            mr = rp_sub["rp_mag"].to_numpy(dtype=np.float64)
            er = np.maximum(0.005, 1.0857362 / rp_sub["rp_flux_over_error"].to_numpy(dtype=np.float64))
            _, res_rp, _, _, _ = fit_and_prewhiten_period(tr, mr, er, p_a, n_harmonics=3)
            pa_rp = ((tr - t_ref_a) / p_a) % 1.0
            oa_rp = (np.abs(((pa_rp + 0.5) % 1.0) - 0.5) > 0.065) & (np.abs(((pa_rp - 0.5 + 0.5) % 1.0) - 0.5) > 0.055)
            ph_rp2 = (((tr[oa_rp] - t0_b) / p_b + 0.5) % 1.0) - 0.5
            ax3.scatter(ph_rp2, res_rp[oa_rp], s=16, c="#f87171", alpha=0.78, label="RP (out-of-A-ecl)")
        ax3.axvline(0.0, color="#fbbf24", linestyle=":", lw=1.2)
        ax3.axhline(0.0, color="#64748b", linestyle="-", lw=0.9)
        ax3.invert_yaxis()
        ax3.set_xlim(-0.5, 0.5)
        ratio = p_a / p_b
        snr_b = float(meta.get("snr_b", 0.0))
        dep_b = float(meta.get("depth_b_mag", 0.0))
        ncyc = int(meta.get("n_cycles_b", 0))
        ax3.set_xlabel(f"Secondary Phase on P_B = {p_b:.6f} d (P_A/P_B = {ratio:.4f}, non-harmonic)", fontsize=10)
        ax3.set_ylabel("P_A-Prewhitened Residual [mag]", fontsize=10)
        ax3.set_title(f"C. Secondary Binary EB_B (P_B = {p_b:.6f} d, Depth = {dep_b:.3f} mag, SNR_B = {snr_b:.1f}, Cycles = {ncyc})", fontsize=11, fontweight="bold")
        ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)
    else:
        # Co-temporal BP - RP color curve vs orbital phase + residual scatter
        merged = df_lc[
            df_lc["g_obs_time"].notna() & df_lc["bp_mag"].notna() & df_lc["rp_mag"].notna()
        ].copy()
        if len(merged) >= 10:
            ph_c = (((merged["g_obs_time"].to_numpy(dtype=np.float64) - t_ref_a) / p_a + 0.5) % 1.0) - 0.5
            bprp = (merged["bp_mag"] - merged["rp_mag"]).to_numpy(dtype=np.float64)
            ax3.scatter(ph_c, bprp, s=22, c="#c084fc", alpha=0.88, label="Epoch BP - RP color")
            ax3.axhline(float(np.median(bprp)), color="#94a3b8", linestyle="--", lw=1.0, label=f"Median BP-RP = {np.median(bprp):.3f}")
            ax3.set_ylabel("Epoch Color BP - RP [mag]", fontsize=10)
        else:
            ax3.scatter(phi_a, res_g, s=18, c="#34d399", alpha=0.88, label="Post-model G residual")
            ax3.invert_yaxis()
            ax3.set_ylabel("Post-Model Residual [mag]", fontsize=10)
        ax3.set_xlim(-0.5, 0.5)
        ax3.set_xlabel(f"Orbital Phase on P = {p_a:.6f} d", fontsize=10)
        extra_note = str(meta.get("physics_badge", "Tri-Band Chromatic Phase Audit"))
        ax3.set_title(f"C. {extra_note}", fontsize=11, fontweight="bold")
        ax3.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)

    # Panel 4: Sub-Arcsecond GaiaSourceEnvironment + 5" De-Blending Map & 4-Catalog Stamp
    ax4 = axes[1, 1]
    theta = np.linspace(0.0, 2.0 * np.pi, 180)
    ax4.plot(2.1 * np.cos(theta), 2.1 * np.sin(theta), color="#f59e0b", linestyle="--", lw=1.3, label='2.1" Gaia AF Window')
    ax4.plot(5.0 * np.cos(theta), 5.0 * np.sin(theta), color="#64748b", linestyle=":", lw=1.2, label='5.0" Outer PSF Wing')
    ax4.scatter([0.0], [0.0], s=190, marker="*", c="#facc15", edgecolors="#ffffff", linewidths=0.8, zorder=5, label=f"Target (G={np.median(m_g):.2f})")

    nbs = meta.get("neighbors", [])
    if isinstance(nbs, list):
        for nb in nbs:
            n_ra = float(nb.get("ra_deg", ra))
            n_dec = float(nb.get("dec_deg", dec))
            dx = (n_ra - ra) * math.cos(math.radians(dec)) * 3600.0
            dy = (n_dec - dec) * 3600.0
            ng = float(nb.get("g_mag", 20.0))
            sz_pt = max(25.0, min(140.0, 90.0 * (10.0 ** (-0.18 * (ng - float(np.median(m_g)))))))
            col = "#f43f5e" if nb.get("source") == "GaiaSourceEnvironment" else "#38bdf8"
            ax4.scatter([dx], [dy], s=sz_pt, c=col, alpha=0.9, zorder=4)
            ax4.annotate(f"G={ng:.1f}", (dx, dy), textcoords="offset points", xytext=(5, 4), color="#e2e8f0", fontsize=8)

    ax4.set_xlim(-5.8, 5.8)
    ax4.set_ylim(-5.8, 5.8)
    ax4.set_aspect("equal", adjustable="box")
    ax4.set_xlabel('Delta RA * cos(Dec) [arcsec] (East Left)', fontsize=10)
    ax4.invert_xaxis()
    ax4.set_ylabel('Delta Dec [arcsec]', fontsize=10)
    deblend_verdict = str(meta.get("deblend_verdict", "CLEAN_ISOLATED"))
    max_blend = float(meta.get("max_possible_blend_depth_mag", 0.0))
    ax4.set_title(f"D. Sub-Arcsec Environment & 4-Catalog Audit ({deblend_verdict})", fontsize=11, fontweight="bold")
    ax4.legend(loc="upper right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8)

    stamp_lines = [
        f"VSX (30\"): {meta.get('vsx_status', 'UNREGISTERED')}",
        f"VizieR + Quadruples: {meta.get('vizier_status', 'UNREGISTERED')}",
        f"SIMBAD (15\"): {meta.get('simbad_status', 'UNREGISTERED')}",
        f"Max Blend Dip <= {max_blend:.4f} mag",
        f"RUWE = {float(meta.get('ruwe', 1.0)):.3f} | Blended = {int(meta.get('blended_flag', 0))}",
    ]
    ax4.text(
        0.03, 0.04, "\n".join(stamp_lines),
        transform=ax4.transAxes, fontsize=8.6, color="#a7f3d0",
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#06281e", edgecolor="#10b981", alpha=0.9),
    )

    fig.suptitle(
        f"gaia-harpoon v1.0.0 | Gaia DR4 {sid} | [{category}] | ICRS ({ra:.5f}, {dec:+.5f})",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(out_png, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)

    return strip_png_to_minimal_rgb(out_png)


def write_interactive_html_bench(out_html: Path, records: Sequence[Dict[str, object]]) -> Path:
    """Write a self-contained zero-CDN offline interactive HTML inspection table (`<= 650` lines)."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    payload_json = json.dumps(list(records), ensure_ascii=False)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>gaia-harpoon v1.0.0 — Gaia DR4 First-Light Discovery Bench</title>
<style>
  body {{ background:#0b101b; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; margin:24px; }}
  h1 {{ font-size:1.35rem; color:#f8fafc; margin-bottom:6px; }}
  .sub {{ color:#94a3b8; font-size:0.9rem; margin-bottom:18px; }}
  .controls {{ display:flex; gap:12px; margin-bottom:14px; flex-wrap:wrap; }}
  select, input {{ background:#131c2e; color:#f1f5f9; border:1px solid #334155; padding:6px 10px; border-radius:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.86rem; background:#111827; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1f2937; text-align:left; }}
  th {{ background:#1e293b; color:#f8fafc; cursor:pointer; }}
  tr:hover {{ background:#172554; }}
  .badge {{ padding:2px 7px; border-radius:4px; font-weight:600; font-size:0.78rem; }}
  .quad {{ background:#064e3b; color:#6ee7b7; }}
  .comp {{ background:#3b0764; color:#d8b4fe; }}
  .ecl {{ background:#1e3a8a; color:#93c5fd; }}
  .preview {{ margin-top:18px; background:#111827; padding:14px; border:1px solid #1e293b; }}
  .preview img {{ max-width:100%; height:auto; display:block; margin-top:8px; }}
</style>
</head>
<body>
<h1>gaia-harpoon v1.0.0 — ESA Gaia DR4 First-Light Verified Discovery Bench</h1>
<div class="sub">Zero-503 4MB-Range Parquet Streamer | Sub-Arcsecond GaiaSourceEnvironment De-Blender | 4-Catalog Anti-Rediscovery Gate | Author: Jason Yao (@y22t19053)</div>
<div class="controls">
  <select id="catFilter"><option value="ALL">All Categories</option><option value="QUAD_2P2">2+2 Doubly Eclipsing Quadruples</option><option value="COMPACT_ELLIPSOIDAL">Uncatalogued Compact-Companion Candidates</option><option value="NEW_DEEP_EB">Uncatalogued High-SNR Eclipsing / Multi-Orbit Systems</option></select>
  <input id="qSearch" type="text" placeholder="Filter by Gaia DR4 source_id or coordinates...">
</div>
<table id="discTable">
  <thead>
    <tr>
      <th>ID</th><th>Gaia DR4 source_id</th><th>Category</th><th>ICRS (RA, Dec)</th>
      <th>G [mag]</th><th>P_A [d]</th><th>P_B [d]</th><th>Depth A / B [mag]</th>
      <th>SNR A / B</th><th>De-Blend Verdict</th><th>4-Catalog Gate</th><th>Card</th>
    </tr>
  </thead>
  <tbody></tbody>
</table>
<div class="preview" id="cardBox" style="display:none;">
  <strong id="cardTitle">Verification Card</strong>
  <img id="cardImg" src="" alt="Zero-EXIF Verification Card">
</div>
<script>
const DATA = {payload_json};
const tbody = document.querySelector("#discTable tbody");
function badgeClass(cat) {{
  if (cat.includes("QUAD")) return "badge quad";
  if (cat.includes("COMPACT")) return "badge comp";
  return "badge ecl";
}}
function render() {{
  const cf = document.getElementById("catFilter").value;
  const q = document.getElementById("qSearch").value.trim().toLowerCase();
  tbody.innerHTML = "";
  DATA.forEach((r, idx) => {{
    if (cf !== "ALL" && r.discovery_category !== cf) return;
    const hay = `${{r.source_id}} ${{r.ra_deg}} ${{r.dec_deg}} ${{r.discovery_category}}`.toLowerCase();
    if (q && !hay.includes(q)) return;
    const tr = document.createElement("tr");
    const pb = r.period_b_days > 0 ? Number(r.period_b_days).toFixed(6) : "-";
    const db = r.depth_b_mag > 0 ? `${{Number(r.depth_a_mag).toFixed(3)}} / ${{Number(r.depth_b_mag).toFixed(3)}}` : `${{Number(r.depth_a_mag).toFixed(3)}} / -`;
    const sb = r.snr_b > 0 ? `${{Number(r.snr_a).toFixed(1)}} / ${{Number(r.snr_b).toFixed(1)}}` : `${{Number(r.snr_a).toFixed(1)}} / -`;
    tr.innerHTML = `<td>GH-${{String(idx+1).padStart(2,'0')}}</td><td><code>${{r.source_id}}</code></td>
      <td><span class="${{badgeClass(r.discovery_category)}}">${{r.discovery_category}}</span></td>
      <td>${{Number(r.ra_deg).toFixed(5)}}, ${{Number(r.dec_deg).toFixed(5)}}</td>
      <td>${{Number(r.median_g_mag).toFixed(3)}}</td><td>${{Number(r.period_a_days).toFixed(6)}}</td>
      <td>${{pb}}</td><td>${{db}}</td><td>${{sb}}</td><td>${{r.deblend_verdict}}</td>
      <td>${{r.four_catalog_gate}}</td>
      <td><a href="#" style="color:#38bdf8" data-card="${{r.card_rel_path}}" data-sid="${{r.source_id}}">Inspect Card</a></td>`;
    tbody.appendChild(tr);
  }});
  tbody.querySelectorAll("a[data-card]").forEach(a => {{
    a.addEventListener("click", ev => {{
      ev.preventDefault();
      document.getElementById("cardBox").style.display = "block";
      document.getElementById("cardTitle").textContent = "Gaia DR4 " + a.dataset.sid + " — Zero-EXIF 4-Panel Verification Card";
      document.getElementById("cardImg").src = a.dataset.card;
    }});
  }});
}}
document.getElementById("catFilter").addEventListener("change", render);
document.getElementById("qSearch").addEventListener("input", render);
render();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")
    return out_html
