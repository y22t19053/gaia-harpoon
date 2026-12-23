"""
Command-Line Interface for `gaia-harpoon` v1.0.0.

Subcommands:
  route        Resolve any Gaia DR4 `source_id` or `(ra, dec)` cone to CDN77 Parquet shards.
  fetch        Stream 66-month `G/BP/RP` `EpochPhotometry` for one or more `source_id`s to TSV.
  verify-star  Run full BLS multi-period analysis + sub-arcsecond `GaiaSourceEnvironment`
               de-blending + 4-Catalog Anti-Rediscovery Gate + Zero-EXIF 4-panel PNG card.
  strip-png    Strip PNG file(s) in-place to strictly `['IHDR', 'IDAT', 'IEND']` zero-EXIF RGB.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .bls_quadruple import analyze_star_lightcurve
from .cards_and_reports import render_verification_card_png, strip_png_to_minimal_rgb
from .catalog_gates import run_four_catalog_audit
from .cdn_parquet import stream_epoch_photometry_batch
from .env_deblender import evaluate_batch_deblending
from .healpix_router import GaiaDR4ShardRouter, source_id_to_healpix12, source_id_to_prefix
from .sweep_pipeline import run_multi_region_discovery_sweep


def _cmd_route(args: argparse.Namespace) -> int:
    router = GaiaDR4ShardRouter(cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    if args.source_id is not None:
        sid = int(args.source_id)
        reg, shards = router.resolve_region_shards(args.table, sid)
        payload = {
            "source_id": sid,
            "healpix12_nested": source_id_to_healpix12(sid),
            "quadtree_prefix_13": source_id_to_prefix(sid, level=12),
            "table": args.table,
            "matched_region": reg,
            "shard_count": len(shards),
            "shards": [{"url": u, "bytes": s} for u, s in shards],
        }
    else:
        shards = router.resolve_shards_for_cone(args.table, args.ra, args.dec, radius_arcsec=args.radius)
        payload = {
            "ra_deg": args.ra,
            "dec_deg": args.dec,
            "radius_arcsec": args.radius,
            "table": args.table,
            "shard_count": len(shards),
            "shards": [{"url": u, "bytes": s} for u, s in shards],
        }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    sids = [int(x.strip()) for x in args.source_ids.split(",") if x.strip()]
    router = GaiaDR4ShardRouter(cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    lcs, stats = stream_epoch_photometry_batch(sids, router)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for sid, df in lcs.items():
        fp = out_dir / f"gaia_dr4_{sid}_epoch_photometry.tsv"
        df.to_csv(fp, sep="\t", index=False)
        written.append({"source_id": sid, "transits": len(df), "file": fp.name})
    print(json.dumps({"stats": stats, "files": written}, indent=2))
    return 0 if len(written) > 0 else 1


def _cmd_verify_star(args: argparse.Namespace) -> int:
    sid = int(args.source_id)
    router = GaiaDR4ShardRouter(cache_dir=Path(args.cache_dir) if args.cache_dir else None)
    lcs, stats = stream_epoch_photometry_batch([sid], router)
    if sid not in lcs:
        print(json.dumps({"error": f"source_id {sid} not found in EpochPhotometry"}), file=sys.stderr)
        return 1
    df_lc = lcs[sid]
    bls = analyze_star_lightcurve(sid, df_lc, known_period_a=args.period_a)
    sig_depth = bls.depth_b_mag if bls.is_quadruple_candidate else max(0.05, bls.depth_a_mag)
    deblend_map = evaluate_batch_deblending([sid], {sid: sig_depth}, router)
    deb = deblend_map[sid]
    cat = run_four_catalog_audit(sid, deb.ra_deg, deb.dec_deg, check_ztf=args.check_ztf)

    chunks: List[str] = []
    if args.card:
        card_path = Path(args.card)
        chunks = render_verification_card_png(
            card_path,
            df_lc,
            meta={
                "source_id": sid,
                "discovery_category": "QUAD_2P2" if bls.is_quadruple_candidate else "GAIA_DR4_VARIABLE",
                "ra_deg": deb.ra_deg,
                "dec_deg": deb.dec_deg,
                "period_a_days": bls.period_a_days,
                "period_b_days": bls.period_b_days,
                "t0_a_btjd": bls.t0_a_btjd,
                "t0_b_btjd": bls.t0_b_btjd,
                "is_quadruple": bls.is_quadruple_candidate,
                "snr_b": bls.snr_b,
                "depth_b_mag": bls.depth_b_mag,
                "n_cycles_b": bls.n_cycles_b,
                "deblend_verdict": deb.verdict,
                "max_possible_blend_depth_mag": deb.max_possible_blend_depth_mag,
                "ruwe": deb.ruwe,
                "blended_flag": deb.blended_flag,
                "neighbors": deb.neighbors,
                "vsx_status": "UNREGISTERED" if cat.vsx_unregistered else f"KNOWN({','.join(cat.vsx_names)})",
                "vizier_status": "UNREGISTERED" if cat.vizier_variable_unregistered else f"HIT({len(cat.vizier_matched_resources)})",
                "simbad_status": cat.simbad_status,
            },
        )

    out = {
        "stream_stats": stats,
        "bls_analysis": bls.to_dict(),
        "deblending": deb.to_dict(),
        "four_catalog_audit": cat.to_dict(),
        "card_png_chunks": chunks,
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_strip_png(args: argparse.Namespace) -> int:
    target = Path(args.path)
    pngs = [target] if target.is_file() else sorted(target.rglob("*.png"))
    results = []
    for p in pngs:
        chunks = strip_png_to_minimal_rgb(p)
        results.append({"file": p.name, "chunks": chunks})
    print(json.dumps({"stripped_count": len(results), "files": results}, indent=2))
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    summary = run_multi_region_discovery_sweep(
        out_dir=Path(args.out_dir),
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        veb_per_face=args.veb_per_face,
        max_epoch_rowgroups=args.max_rowgroups,
        cpu_workers=args.workers,
        max_showcase=args.max_showcase,
    )
    print(json.dumps(summary, indent=2))
    return 0 if int(summary["verified_showcase_count"]) > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gaia-harpoon",
        description="Serverless Zero-503 ESA Gaia DR4 4MB-Range Parquet Streamer & Multi-Star Discovery CLI",
    )
    p.add_argument("--version", action="version", version=f"gaia-harpoon {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("route", help="Resolve source_id or ICRS cone to CDN77 Parquet shards")
    pr.add_argument("--table", default="Photometry/EpochPhotometry", help="Gaia DR4 table path")
    pr.add_argument("--source-id", type=int, default=None, help="Gaia DR4 source_id")
    pr.add_argument("--ra", type=float, default=0.0, help="ICRS RA in degrees")
    pr.add_argument("--dec", type=float, default=0.0, help="ICRS Dec in degrees")
    pr.add_argument("--radius", type=float, default=10.0, help="Cone radius in arcseconds")
    pr.add_argument("--cache-dir", default=None, help="Optional shard index cache directory")
    pr.set_defaults(func=_cmd_route)

    pf = sub.add_parser("fetch", help="Stream 66-month EpochPhotometry lightcurves to TSV")
    pf.add_argument("source_ids", help="Comma-separated Gaia DR4 source_ids")
    pf.add_argument("--out-dir", default=".", help="Output directory for TSV files")
    pf.add_argument("--cache-dir", default=None, help="Optional shard index cache directory")
    pf.set_defaults(func=_cmd_fetch)

    pv = sub.add_parser("verify-star", help="Full BLS + De-Blend + 4-Catalog audit + Zero-EXIF PNG card")
    pv.add_argument("source_id", type=int, help="Gaia DR4 source_id")
    pv.add_argument("--period-a", type=float, default=None, help="Optional known primary period in days")
    pv.add_argument("--card", default=None, help="Optional output path for Zero-EXIF 4-panel PNG card")
    pv.add_argument("--check-ztf", action="store_true", help="Also query IRSA ZTF epoch count")
    pv.add_argument("--cache-dir", default=None, help="Optional shard index cache directory")
    pv.set_defaults(func=_cmd_verify_star)

    ps = sub.add_parser("strip-png", help="Strip PNG(s) in-place to strictly IHDR/IDAT/IEND zero-EXIF RGB")
    ps.add_argument("path", help="PNG file or directory")
    ps.set_defaults(func=_cmd_strip_png)

    pw = sub.add_parser("sweep", help="Run 32-core multi-region Gaia DR4 discovery & 4-catalog audit sweep")
    pw.add_argument("--out-dir", default="benchmarks", help="Output benchmark directory")
    pw.add_argument("--cache-dir", default=None, help="Optional shard index cache directory")
    pw.add_argument("--workers", type=int, default=32, help="Parallel BLS worker processes")
    pw.add_argument("--veb-per-face", type=int, default=10, help="VariEclipsingBinary shards per HEALPix face")
    pw.add_argument("--max-rowgroups", type=int, default=22, help="Max EpochPhotometry row groups to stream")
    pw.add_argument("--max-showcase", type=int, default=12, help="Max showcase discoveries to emit")
    pw.set_defaults(func=_cmd_sweep)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
