"""
Four-Catalog Anti-Rediscovery Verification Gate for `gaia-harpoon`:
  1. AAVSO International Variable Star Index (`VSX` live JSON API, 30" cone).
  2. CDS VizieR Multi-Catalog Variable & Doubly-Eclipsing Quadruple Suite
     (`B/vsx/vsx`, `B/gcvs/gcvs_cat`, `I/358/vsum`, `I/358/veb`, `II/366/catv2021` ASAS-SN,
      `J/ApJS/249/18/table2` ZTF, `J/AJ/156/241/table4` ATLAS, `J/ApJS/258/16/tess-ebs` TESS,
      and Kostov/Zasche Quadruples `J/ApJS/259/66`, `J/MNRAS/527/3995`, `J/A+A/664/A96`,
      `J/A+A/675/A113`, `J/A+A/687/A6`), with automatic Harvard CfA / Strasbourg failover.
  3. CDS SIMBAD TAP (`simbad.cds.unistra.fr`) with automatic failover to Classical Binary &
     SIMBAD-Feeder Master Catalogs (`B/sb9/main`, `B/wds/wds`, `I/239/hip_main`, `I/357/tbosb1`)
     whenever Strasbourg SIMBAD web frontends are under maintenance.
  4. Gaia DR4 Internal Cross-Table Audit + optional Caltech IRSA ZTF lightcurve check.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .cdn_parquet import SCIENTIFIC_UA
from .healpix_router import pix2ang_nest, source_id_to_healpix12
from .vsx_dedup_gate import check_aavso_vsx_cone


def _build_legacy_tolerant_ssl_ctx() -> ssl.SSLContext:
    """
    Create an SSLContext tolerant of legacy CGI servers (such as CDS VizieR `asu-tsv`)
    that close TCP at EOF without sending TLS 1.3 `close_notify`, avoiding OpenSSL 3.x
    `SSL: UNEXPECTED_EOF_WHILE_READING` errors on Python 3.12+.
    """
    ctx = ssl.create_default_context()
    if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
        ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
    return ctx


_SSL_CTX = _build_legacy_tolerant_ssl_ctx()

VIZIER_MIRRORS = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.nao.ac.jp/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)

QUADRUPLE_CATALOGS = (
    "J/ApJS/259/66",     # Kostov+ 2022 (97 TESS doubly eclipsing quadruples)
    "J/MNRAS/527/3995",  # Kostov+ 2024 (101 TESS eclipsing quadruples)
    "J/A+A/664/A96",     # Zasche+ 2022 (Doubly eclipsing quadruple systems)
    "J/A+A/675/A113",    # Zasche+ 2023 (New doubly eclipsing systems)
    "J/A+A/687/A6",      # Zasche+ 2024 (Doubly eclipsing quadruples)
)

VARIABLE_SURVEY_CATALOGS = (
    "B/vsx/vsx",               # VizieR AAVSO VSX master mirror (includes GCVS & major surveys)
    "B/gcvs/gcvs_cat",         # General Catalogue of Variable Stars
    "I/358/veb",               # Gaia DR3 VariEclipsingBinary (ingested into SIMBAD)
    "II/366/catv2021",         # ASAS-SN Variable Stars
    "J/ApJS/249/18/table2",    # ZTF Periodic Variables (Chen+ 2020)
    "J/AJ/156/241/table4",     # ATLAS Variable Stars (Heinze+ 2018)
    "J/ApJS/258/16/tess-ebs",  # TESS Eclipsing Binary Stars (Prsa+ 2022)
)

CLASSICAL_SIMBAD_FEEDER_CATALOGS = (
    "B/sb9/main",        # 9th Catalogue of Spectroscopic Binary Orbits
    "B/wds/wds",         # Washington Visual Double Star Catalog
    "I/239/hip_main",    # Hipparcos Main Catalogue
    "I/357/tboeb",       # Gaia DR3 NSS Two-Body Eclipsing Orbits
    "I/357/tbosb1",      # Gaia DR3 NSS Spectroscopic Orbits
)

QUADRUPLE_YCAT_PREFIXES = ("yCat_22590066", "yCat_75273995", "yCat_36640096", "yCat_36750113", "yCat_36870006")


@dataclass
class FourCatalogAuditResult:
    source_id: int
    ra_deg: float
    dec_deg: float
    vsx_unregistered: bool
    vsx_match_count: int
    vsx_names: List[str]
    vizier_variable_unregistered: bool
    vizier_quadruple_unregistered: bool
    vizier_matched_resources: List[str]
    simbad_status: str
    simbad_matches: List[str]
    gaia_dr3_variable_unregistered: bool
    ztf_epoch_rows: int
    passed_new_variable_gate: bool
    passed_new_quadruple_gate: bool
    summary_badge: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def parse_vizier_asu_tsv(tsv_text: str) -> Dict[str, List[str]]:
    """
    Parse VizieR `asu-tsv` output into `{resource_or_table: [data_row_strings, ...]}`.
    Only blocks containing actual data rows below the `----` delimiter are recorded.
    """
    hits: Dict[str, List[str]] = {}
    cur_res = "unknown"
    seen_dashes = False
    for raw_line in tsv_text.splitlines():
        line = raw_line.strip()
        if not line:
            seen_dashes = False
            continue
        if line.startswith("#RESOURCE="):
            cur_res = line.split("=", 1)[1].strip()
            seen_dashes = False
            continue
        if line.startswith("#Name:"):
            cur_res = line.split(":", 1)[1].strip()
            seen_dashes = False
            continue
        if line.startswith("#"):
            continue
        if set(line.replace("\t", "")) == {"-"}:
            seen_dashes = True
            continue
        if seen_dashes:
            hits.setdefault(cur_res, []).append(line)
    return hits


def query_vizier_catalogs(
    ra_deg: float,
    dec_deg: float,
    catalogs: Sequence[str],
    radius_arcsec: float = 20.0,
    timeout: int = 45,
) -> Dict[str, List[str]]:
    """Query VizieR `asu-tsv` across redundant international mirrors."""
    params = urllib.parse.urlencode({
        "-source": ",".join(catalogs),
        "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out.max": "3",
    })
    last_err: Optional[Exception] = None
    for mirror in VIZIER_MIRRORS:
        url = f"{mirror}?{params}"
        for attempt in range(2):
            req = urllib.request.Request(url, headers={"User-Agent": SCIENTIFIC_UA})
            try:
                with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
                    txt = resp.read().decode("utf-8", errors="replace")
                if "#RESOURCE=" in txt or "VizieR" in txt:
                    return parse_vizier_asu_tsv(txt)
            except (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError) as exc:
                last_err = exc
                time.sleep(0.35 * (attempt + 1))
                continue
    if last_err is not None:
        raise last_err
    return {}


def query_simbad_with_fallback(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 15.0,
    timeout: int = 8,
) -> Tuple[str, List[str]]:
    """
    Attempt live CDS SIMBAD TAP cone search first; if Strasbourg SIMBAD web endpoints
    return HTTP 404/503 maintenance, fall back to VizieR CfA's Classical Binary &
    SIMBAD-Feeder suite (`SB9`, `WDS`, `Hipparcos`, `Gaia DR3 NSS`).
    """
    rad_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 5 main_id, otype FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.6f})) = 1"
    )
    tap_data = urllib.parse.urlencode({
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "json",
        "QUERY": adql,
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
        data=tap_data,
        headers={"User-Agent": SCIENTIFIC_UA},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        rows = payload.get("data", [])
        names = [f"{r[0]} ({r[1]})" for r in rows if len(r) >= 2]
        return ("UNREGISTERED_LIVE_TAP" if not names else f"MATCHED({len(names)})"), names
    except Exception:
        # Failover to Classical SIMBAD-Feeder Master Catalogs on VizieR CfA
        feeder_hits = query_vizier_catalogs(
            ra_deg, dec_deg, CLASSICAL_SIMBAD_FEEDER_CATALOGS, radius_arcsec=radius_arcsec
        )
        matched_cats = sorted(feeder_hits.keys())
        if not matched_cats:
            return "UNREGISTERED_CLASSICAL_MIRROR", []
        return f"CLASSICAL_MATCH({','.join(matched_cats)})", matched_cats


def check_ztf_irsa_epoch_count(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0, timeout: int = 12) -> int:
    """Optional check against Caltech IRSA ZTF lightcurve archive returning epoch row count."""
    rad_deg = radius_arcsec / 3600.0
    url = f"https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE+{ra_deg:.6f}+{dec_deg:.6f}+{rad_deg:.5f}&FORMAT=CSV"
    req = urllib.request.Request(url, headers={"User-Agent": SCIENTIFIC_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            lines = [ln for ln in resp.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
        return max(0, len(lines) - 1)
    except Exception:
        return -1


def pre_screen_vsx_by_source_id(source_id: int, safety_radius_arcsec: float = 68.0) -> bool:
    """
    Zero-I/O O(1) coordinate pre-screen: converts `source_id >> 35` (HEALPix level-12 pixel,
    corner radius <= 37") to approximate `(ra, dec)` and checks AAVSO VSX within `68"`.
    If VSX returns 0 objects within 68" of the pixel center, the star is mathematically
    guaranteed unregistered within 30" of its exact `GaiaSource` position.
    """
    ra_est, dec_est = pix2ang_nest(source_id_to_healpix12(source_id), order=12)
    res = check_aavso_vsx_cone(ra_est, dec_est, radius_arcsec=safety_radius_arcsec)
    return bool(res["is_unregistered_in_vsx"])


def run_four_catalog_audit(
    source_id: int,
    ra_deg: float,
    dec_deg: float,
    vsx_radius_arcsec: float = 30.0,
    vizier_radius_arcsec: float = 20.0,
    check_ztf: bool = False,
) -> FourCatalogAuditResult:
    """
    Execute the complete 4-Catalog Anti-Rediscovery Gate on `(source_id, ra_deg, dec_deg)`.
    """
    vsx = check_aavso_vsx_cone(ra_deg, dec_deg, radius_arcsec=vsx_radius_arcsec)
    vsx_unreg = bool(vsx["is_unregistered_in_vsx"])
    vsx_matches = vsx.get("matches", [])
    vsx_names = [str(m.get("Name", "")) for m in vsx_matches if isinstance(m, dict) and m.get("Name")]

    all_viz_cats = list(VARIABLE_SURVEY_CATALOGS) + list(QUADRUPLE_CATALOGS)
    viz_hits = query_vizier_catalogs(ra_deg, dec_deg, all_viz_cats, radius_arcsec=vizier_radius_arcsec)
    matched_res = sorted(viz_hits.keys())

    quad_matched = any(
        any(qtag in res for qtag in QUADRUPLE_YCAT_PREFIXES) or any(qcat in res for qcat in QUADRUPLE_CATALOGS)
        for res in matched_res
    )
    dr3_matched = any("yCat_1358" in res or "I/358" in res for res in matched_res)
    var_matched = len(matched_res) > 0

    sim_status, sim_matches = query_simbad_with_fallback(ra_deg, dec_deg, radius_arcsec=15.0)
    sim_clean = len(sim_matches) == 0 and not dr3_matched

    ztf_n = check_ztf_irsa_epoch_count(ra_deg, dec_deg) if check_ztf else -1

    passed_new_var = vsx_unreg and (not var_matched) and sim_clean
    passed_new_quad = not quad_matched

    if passed_new_var and passed_new_quad:
        badge = "4-CAT VIRGIN (0 VSX / 0 VizieR / 0 DR3 / 0 SIMBAD)"
    elif passed_new_quad and vsx_unreg:
        badge = "NEW 2+2 QUADRUPLE (0 VSX / 0 QuadCat)"
    elif passed_new_quad:
        badge = "NEW 2+2 QUADRUPLE (0 Kostov/Zasche QuadCat)"
    else:
        badge = "KNOWN_IN_CATALOGS"

    return FourCatalogAuditResult(
        source_id=int(source_id),
        ra_deg=round(ra_deg, 7),
        dec_deg=round(dec_deg, 7),
        vsx_unregistered=vsx_unreg,
        vsx_match_count=int(vsx["vsx_match_count"]),
        vsx_names=vsx_names,
        vizier_variable_unregistered=not var_matched,
        vizier_quadruple_unregistered=not quad_matched,
        vizier_matched_resources=matched_res,
        simbad_status=sim_status,
        simbad_matches=sim_matches,
        gaia_dr3_variable_unregistered=not dr3_matched,
        ztf_epoch_rows=ztf_n,
        passed_new_variable_gate=passed_new_var,
        passed_new_quadruple_gate=passed_new_quad,
        summary_badge=badge,
    )
