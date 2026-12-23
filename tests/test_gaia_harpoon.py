"""
Automated Unit & Live Integration Verification Suite for `gaia-harpoon` v1.0.0.

Covers:
  1. Bit-exact HEALPix NESTED level-12 (`source_id >> 35`) & quadtree region prefix math.
  2. 4 MB-chunked `ChunkedHTTPRangeFile` seek/read determinism.
  3. 2+2 Doubly Eclipsing Quadruple BLS recovery vs. 1+1 Harmonic & Single-Spike rejection.
  4. Sub-arcsecond `GaiaSourceEnvironment` flux-conservation de-blending physics.
  5. Strict 3-chunk (`IHDR`, `IDAT`, `IEND`) zero-EXIF PNG verification card output.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from gaia_harpoon.bls_quadruple import (
    analyze_star_lightcurve,
    check_non_harmonic_ratio,
)
from gaia_harpoon.cards_and_reports import (
    inspect_png_chunks,
    render_verification_card_png,
)
from gaia_harpoon.catalog_gates import (
    parse_vizier_asu_tsv,
    run_four_catalog_audit,
)
from gaia_harpoon.cli import main as cli_main
from gaia_harpoon.cdn_parquet import MAX_RANGE_CHUNK, read_parquet_table_shard
from gaia_harpoon.env_deblender import (
    angular_sep_arcsec,
    compute_max_blend_eclipse_depth_mag,
)
from gaia_harpoon.healpix_router import (
    GaiaDR4ShardRouter,
    ang2pix_nest,
    cone_healpix_prefixes,
    healpix12_to_prefix,
    pix2ang_nest,
    prefix_to_source_id_bounds,
    source_id_to_healpix12,
)


class TestGaiaHarpoonEngine(unittest.TestCase):

    def test_healpix_nested_math_and_quadtree_prefixes(self) -> None:
        self.assertEqual(MAX_RANGE_CHUNK, 4_000_000)
        self.assertEqual(healpix12_to_prefix(0, level=12), "0000000000000")
        self.assertEqual(healpix12_to_prefix(201326591, level=12), "B333333333333")

        lo, hi = prefix_to_source_id_bounds("000")
        self.assertEqual(lo, 0)
        self.assertEqual(source_id_to_healpix12(hi), 1048575)

        lo_b, hi_b = prefix_to_source_id_bounds("B333")
        self.assertEqual(source_id_to_healpix12(lo_b), 767 * 262144)
        self.assertEqual(source_id_to_healpix12(hi_b), 768 * 262144 - 1)

        # Round-trip pixel center accuracy across all 12 HEALPix base faces
        for face in range(12):
            ipix = (face << 24) | 1234567
            ra, dec = pix2ang_nest(ipix, order=12)
            ipix_back = ang2pix_nest(ra, dec, order=12)
            self.assertEqual(ipix, ipix_back)

        cone = cone_healpix_prefixes(45.0, 0.5, radius_arcsec=15.0, level=3)
        self.assertGreaterEqual(len(cone), 1)

    def test_live_gaia_dr4_healpix_bit_identity(self) -> None:
        """Verify ang2pix_nest(ra, dec, 12) == (source_id >> 35) on real ESA Gaia DR4 stars."""
        router = GaiaDR4ShardRouter()
        _, shards = router.resolve_region_shards("GaiaSource", 138577120584320)
        self.assertGreaterEqual(len(shards), 1)
        url, sz = shards[0]
        df, dl_bytes = read_parquet_table_shard(
            url,
            sz,
            columns=["source_id", "ra", "dec", "healpix_id"],
            filter_source_ids=[4295806720, 138577120584320],
        )
        self.assertGreaterEqual(len(df), 1)
        self.assertGreater(dl_bytes, 0)
        for _, row in df.iterrows():
            sid = int(row["source_id"])
            h12_from_sid = source_id_to_healpix12(sid)
            h12_from_coo = ang2pix_nest(float(row["ra"]), float(row["dec"]), order=12)
            self.assertEqual(h12_from_sid, h12_from_coo)

    def test_quadruple_bls_recovery_and_false_positive_rejection(self) -> None:
        rng = np.random.default_rng(20261218)
        # Simulate 140 Gaia 66-month transits
        t = np.sort(rng.uniform(1700.0, 3680.0, size=140))
        p_a_true = 1.4321
        p_b_true = 3.7189
        ok_nh, _, _ = check_non_harmonic_ratio(p_a_true, p_b_true)
        self.assertTrue(ok_nh)

        #Harmonic veto check
        ok_h, lbl_h, _ = check_non_harmonic_ratio(2.0, 4.004)
        self.assertFalse(ok_h)
        self.assertEqual(lbl_h, "2:1")

        phi_a = ((t - 1710.12) / p_a_true) % 1.0
        da1 = ((phi_a + 0.5) % 1.0) - 0.5
        da2 = ((phi_a - 0.5 + 0.5) % 1.0) - 0.5
        ecl_a = 0.36 * np.exp(-0.5 * (da1 / 0.024) ** 2) + 0.21 * np.exp(-0.5 * (da2 / 0.024) ** 2)

        phi_b = ((t - 1712.45) / p_b_true) % 1.0
        db1 = ((phi_b + 0.5) % 1.0) - 0.5
        ecl_b = 0.11 * np.exp(-0.5 * (db1 / 0.022) ** 2)

        noise_g = rng.normal(0.0, 0.0045, size=len(t))
        g_mag = 14.20 + ecl_a + ecl_b + noise_g
        bp_mag = 14.55 + ecl_a + 0.105 * np.exp(-0.5 * (db1 / 0.022) ** 2) + rng.normal(0.0, 0.008, size=len(t))
        rp_mag = 13.70 + ecl_a + 0.112 * np.exp(-0.5 * (db1 / 0.022) ** 2) + rng.normal(0.0, 0.007, size=len(t))

        df_quad = pd.DataFrame({
            "g_obs_time": t,
            "g_mag": g_mag,
            "g_flux": 1e5 * (10.0 ** (-0.4 * (g_mag - 14.2))),
            "g_flux_error": 400.0,
            "g_flux_over_error": 250.0,
            "bp_obs_time": t,
            "bp_mag": bp_mag,
            "bp_flux_over_error": 130.0,
            "rp_obs_time": t,
            "rp_mag": rp_mag,
            "rp_flux_over_error": 150.0,
        })
        res_q = analyze_star_lightcurve(999001, df_quad, known_period_a=p_a_true)
        self.assertTrue(res_q.is_quadruple_candidate, msg=f"Unexpected reject: {res_q.reject_reason}")
        self.assertAlmostEqual(res_q.period_b_days, p_b_true, delta=0.01)

        # Pure 1+1 binary without EB_B must be rejected as quadruple
        g_single = 14.20 + ecl_a + noise_g
        df_single = df_quad.copy()
        df_single["g_mag"] = g_single
        df_single["bp_mag"] = 14.55 + ecl_a + rng.normal(0.0, 0.008, size=len(t))
        df_single["rp_mag"] = 13.70 + ecl_a + rng.normal(0.0, 0.007, size=len(t))
        res_s = analyze_star_lightcurve(999002, df_single, known_period_a=p_a_true)
        self.assertFalse(res_s.is_quadruple_candidate)

        # Single-epoch cosmic glitch (2 points 0.074 d apart) must fail multi-cycle gate
        df_spike = df_single.copy()
        df_spike.loc[10:11, "g_mag"] += 0.45
        df_spike.loc[10:11, "bp_mag"] += 0.45
        df_spike.loc[10:11, "rp_mag"] += 0.45
        res_sp = analyze_star_lightcurve(999003, df_spike, known_period_a=p_a_true)
        self.assertFalse(res_sp.is_quadruple_candidate)

    def test_deblend_flux_conservation_and_zero_exif_png(self) -> None:
        sep = angular_sep_arcsec(45.0, 0.0, 45.0, 1.0 / 3600.0)
        self.assertAlmostEqual(sep, 1.0, places=4)

        # Faint neighbor (G=19.5 at 1.2") around G=14.0 target -> <= 0.007 mag max dip
        faint_dip = compute_max_blend_eclipse_depth_mag(14.0, [(1.2, 19.5)])
        self.assertLess(faint_dip, 0.008)

        # Bright neighbor (G=14.2 at 0.8") around G=14.0 target -> > 0.5 mag max dip
        bright_dip = compute_max_blend_eclipse_depth_mag(14.0, [(0.8, 14.2)])
        self.assertGreater(bright_dip, 0.50)

        # Render 4-panel verification card and verify strict IHDR/IDAT/IEND zero-EXIF chunks
        rng = np.random.default_rng(42)
        t = np.linspace(1700.0, 3600.0, 90)
        df_lc = pd.DataFrame({
            "g_obs_time": t,
            "g_mag": 14.0 + 0.25 * np.exp(-0.5 * ((((t / 1.5) % 1.0 - 0.5) / 0.03) ** 2)),
            "g_flux_over_error": np.full(len(t), 180.0),
            "bp_obs_time": t,
            "bp_mag": 14.3 + rng.normal(0.0, 0.01, len(t)),
            "bp_flux_over_error": np.full(len(t), 90.0),
            "rp_obs_time": t,
            "rp_mag": 13.6 + rng.normal(0.0, 0.01, len(t)),
            "rp_flux_over_error": np.full(len(t), 100.0),
        })
        with tempfile.TemporaryDirectory() as tmp:
            out_card = Path(tmp) / "test_card.png"
            chunks = render_verification_card_png(
                out_card,
                df_lc,
                meta={
                    "source_id": 138577120584320,
                    "discovery_category": "QUAD_2P2",
                    "ra_deg": 45.12345,
                    "dec_deg": 0.54321,
                    "period_a_days": 1.5,
                    "period_b_days": 3.7,
                    "t0_a_btjd": 1700.75,
                    "t0_b_btjd": 1701.20,
                    "is_quadruple": True,
                    "snr_b": 14.2,
                    "depth_b_mag": 0.095,
                    "n_cycles_b": 5,
                    "deblend_verdict": "CLEAN_ISOLATED",
                    "max_possible_blend_depth_mag": 0.0,
                    "neighbors": [],
                },
            )
            self.assertEqual(chunks, ["IHDR", "IDAT", "IEND"])
            self.assertEqual(inspect_png_chunks(out_card), ["IHDR", "IDAT", "IEND"])

    def test_four_catalog_parser_and_cli_route(self) -> None:
        sample_tsv = (
            "#RESOURCE=yCat_22590066\n"
            "TIC\tPer\n"
            " \td\n"
            "-------\t-------\n"
            "9493888\t2.09899\n"
            "#RESOURCE=yCat_2366\n"
        )
        parsed = parse_vizier_asu_tsv(sample_tsv)
        self.assertIn("yCat_22590066", parsed)
        self.assertNotIn("yCat_2366", parsed)

        # Known Kostov+ 2022 quadruple TGV-1 must be caught by anti-rediscovery gate
        audit_known = run_four_catalog_audit(277142591660752128, 69.510209, 55.731524)
        self.assertFalse(audit_known.passed_new_quadruple_gate)
        self.assertFalse(audit_known.passed_new_variable_gate)

        rc = cli_main(["route", "--source-id", "138577120584320", "--table", "Variability/VariEclipsingBinary"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
