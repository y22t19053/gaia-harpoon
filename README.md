# gaia-harpoon

**Serverless Zero-503 ESA Gaia DR4 4MB-Range Parquet Streamer, Sub-Arcsecond `GaiaSourceEnvironment` De-Blender, and 32-Core `2+2` Quadruple / Variable-Star Discovery Engine (`AGPL-3.0-only`).**

Interactive First-Light Benchmark: **https://y22t19053.github.io/gaia-harpoon/**

## Why `gaia-harpoon`?

ESA Gaia Data Release 4 (DR4) spans 1.5 trillion observations and ~343 TB across 120 Hive-partitioned Apache Parquet tables (`cdn.gea.esac.esa.int/Gaia/gdr4/`). Querying lightcurves for large candidate lists over synchronous TAP / DataLink queues regularly triggers `HTTP 503` backpressure or requires multi-terabyte bulk mirrors.

`gaia-harpoon` routes directly to individual CDN Parquet shards in O(1) time and streams only the exact column chunks required:

1. **O(1) HEALPix Level-12 Shard Routing**: Maps any Gaia DR4 `source_id` directly to its nested level-12 pixel (`source_id >> 35`) and resolves Hive-partitioned shards without full-table metadata scans.
2. **4 MB Chunked HTTP Range Parquet Reader**: Reads the 64 KB Parquet footer first, locates exact row-group byte offsets for target `source_id`s, and streams `G`, `BP`, and `RP` `EpochPhotometry` in `<= 4 MB` HTTP Range chunks (zero `HTTP 503` TAP queue failures).
3. **Sub-Arcsecond `GaiaSourceEnvironment` Flux-Budget De-Blender**: Cross-checks companion stars within milliarcsecond-to-5-arcsecond apertures and rejects false eclipses explainable by blended neighbors (`CLEAN_ISOLATED` / `DEBLENDED_SAFE_BY_FLUX_BUDGET`).
4. **32-Core `2+2` Quadruple & Ellipsoidal Pre-Whitening**: Runs multi-core Box-Least-Squares (BLS) search + Hybrid Fourier / Dual-Gaussian pre-whitening to isolate secondary eclipsing pairs (`P_B`), compact-companion ellipsoidal systems, and high-SNR eclipsing binaries, gated against `AAVSO VSX`, `CDS VizieR`, `Gaia DR3`, and `CDS SIMBAD`.

## First-Light DR4 Telemetry & Verified Showcase (`v1.0.0`)

From `benchmarks/sweep_telemetry.json` and `benchmarks/dr4_first_light_discoveries.tsv`:

| Metric | Value |
| :--- | :--- |
| Total end-to-end sweep elapsed | `565.45 s` (`32` CPU workers, `88.68 s` BLS stage) |
| Shards scanned (`VCC` / `VEB` / `NSS`) | `1,258` / `167` / `493` shards (`6,224` / `475,913` / `5,359` rows) |
| `EpochPhotometry` stars analyzed | `163` stars (`655,516,577` bytes streamed over HTTP Range) |
| Verified showcase systems | `7` (`1` `QUAD_2P2`, `1` `NSS_ECLIPSING_TRIPLE`, `1` `COMPACT_ELLIPSOIDAL`, `4` `NEW_DEEP_EB`) |

Highlights from `benchmarks/dr4_first_light_discoveries.tsv`:

* **`GH-DR4-01` (`3340027531584629248`, `QUAD_2P2`)**: `P_A = 2.661369 d` (`0.5456 mag`, `SNR 54.15`) + pre-whitened `P_B = 27.382141 d` (`0.0454 mag`, `SNR 8.55`, jackknife `7.45`, `4` cycles, `CLEAN_ISOLATED`, unrecorded in Kostov/Zasche QuadCat).
* **`GH-DR4-02` (`6033383728926411648`, `COMPACT_ELLIPSOIDAL`)**: `P_A = 21.157275 d`, `f(M)` lower-bound mass ratio indicator `3.401` (`3-sigma`: `1.1271`), `DEBLENDED_SAFE_BY_FLUX_BUDGET` (`max_possible_blend_depth = 0.01904 mag` vs `0.2443 mag` depth), `4-CAT VIRGIN`.
* **`GH-DR4-03` (`4322674031257647744`, `NSS_ECLIPSING_TRIPLE`)** and **`GH-DR4-04`..`GH-DR4-07` (`NEW_DEEP_EB`)**: `0.0585` to `0.5959 mag` depths (`SNR 79.2` to `338.84`), all `4-CAT VIRGIN`.

Detailed tables and diagnostic verification cards are published in [`docs/DR4_FIRST_LIGHT_DOSSIER.md`](docs/DR4_FIRST_LIGHT_DOSSIER.md) and the [interactive HTML bench](https://y22t19053.github.io/gaia-harpoon/).

## Installation & Quick Start

Requires Python `>= 3.10`.

```bash
git clone https://github.com/y22t19053/gaia-harpoon.git
cd gaia-harpoon
pip install .
```

CLI subcommands (`gaia-harpoon`):

```bash
# 1. Resolve HEALPix level-12 Parquet shards for a Gaia DR4 source_id
gaia-harpoon route --source-id 3340027531584629248

# 2. Stream 66-month G/BP/RP EpochPhotometry TSVs via <= 4 MB HTTP Range chunks
gaia-harpoon fetch 3340027531584629248 --out-dir ./out

# 3. Full BLS + GaiaSourceEnvironment de-blend + 4-Catalog audit + Zero-EXIF 4-panel PNG card
gaia-harpoon verify-star 3340027531584629248 --card ./card.png

# 4. Run 32-core multi-region discovery sweep
gaia-harpoon sweep --out-dir ./benchmarks --workers 32

# 5. Strip PNG metadata chunks in-place to strictly [IHDR, IDAT, IEND]
gaia-harpoon strip-png ./benchmarks/cards
```

## Verification

Run the deterministic unit test suite:

```bash
python -m unittest discover -s tests -v
```

## License & Citation

* **Code**: `AGPL-3.0-only` (see [`LICENSE`](LICENSE))
* **Catalog / Verification Cards**: `CC BY 4.0`
* **Citation**: See [`CITATION.cff`](CITATION.cff)
