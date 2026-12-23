# gaia-harpoon First-Light ESA Gaia DR4 Dossier (`v1.0.0`)

This dossier summarizes the reproducible `v1.0.0` sweep recorded in `benchmarks/sweep_telemetry.json` and `benchmarks/dr4_first_light_discoveries.tsv`, along with zero-EXIF four-panel diagnostic cards in `cards/`.

## Architecture Summary

1. **O(1) Level-12 HEALPix Routing (`gaia_harpoon/healpix_router.py`)**: Computes the level-12 nested HEALPix index via `source_id >> 35` and maps directly onto ESA's Hive-partitioned Gaia DR4 Parquet shard layout.
2. **Bounded Range Streaming (`gaia_harpoon/cdn_parquet.py`)**: Downloads only the Parquet footer and target column-chunk byte ranges in `<= 4 MB` slices (`total_parquet_bytes_streamed = 655,516,577` across `163` EpochPhotometry targets).
3. **Neighbor Flux De-Blending (`gaia_harpoon/env_deblender.py`)**: Queries `GaiaSourceEnvironment` companions within sub-arcsecond and `5"` radii and verifies that observed eclipse depths cannot arise from unresolved field blends.
4. **32-Core Pre-Whitened BLS (`gaia_harpoon/bls_quadruple.py`, `gaia_harpoon/sweep_pipeline.py`)**: Fits and removes the primary orbit before running secondary BLS sweeps across `32` workers (`88.68 s`), filtering candidates through `AAVSO VSX`, `CDS VizieR`, `Gaia DR3`, and `CDS SIMBAD` (`gaia_harpoon/catalog_gates.py`).

## Verified Candidates (`benchmarks/dr4_first_light_discoveries.tsv`)

| ID | `source_id` | Category | `P_A` [d] | `Depth A` [mag] | `P_B` [d] | `Depth B` [mag] | De-Blend Verdict | 4-Catalog Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `GH-DR4-01` | `3340027531584629248` | `QUAD_2P2` | `2.661369` | `0.5456` | `27.382141` | `0.0454` | `CLEAN_ISOLATED` | `NEW 2+2 QUADRUPLE` |
| `GH-DR4-02` | `6033383728926411648` | `COMPACT_ELLIPSOIDAL` | `21.157275` | `0.2443` | `-` | `-` | `DEBLENDED_SAFE_BY_FLUX_BUDGET` | `4-CAT VIRGIN` |
| `GH-DR4-03` | `4322674031257647744` | `NSS_ECLIPSING_TRIPLE` | `3.779410` | `0.0585` | `3.779400` | `-` | `CLEAN_ISOLATED` | `4-CAT VIRGIN` |
| `GH-DR4-04` | `2644025989617277952` | `NEW_DEEP_EB` | `4.062034` | `0.5869` | `-` | `-` | `CLEAN_ISOLATED` | `4-CAT VIRGIN` |
| `GH-DR4-05` | `4905474876830204928` | `NEW_DEEP_EB` | `18.532031` | `0.3829` | `-` | `-` | `CLEAN_ISOLATED` | `4-CAT VIRGIN` |
| `GH-DR4-06` | `3140671406157929856` | `NEW_DEEP_EB` | `4.317424` | `0.5959` | `-` | `-` | `CLEAN_ISOLATED` | `4-CAT VIRGIN` |
| `GH-DR4-07` | `4658054347923580416` | `NEW_DEEP_EB` | `5.960417` | `0.5009` | `-` | `-` | `DEBLENDED_SAFE_BY_FLUX_BUDGET` | `4-CAT VIRGIN` |

## Reproducibility

```bash
python -m unittest discover -s tests -v
```

Interactive bench and card viewer: [`index.html`](index.html).
