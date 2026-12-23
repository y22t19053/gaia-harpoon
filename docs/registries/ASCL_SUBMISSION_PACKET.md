# Astrophysics Source Code Library (ASCL.net / NASA ADS) Submission Packet

## 1. Official Registry Metadata (`ascl.net/submissions`)

* **Code Name**: `gaia-harpoon`
* **Version**: `1.0.0`
* **Release Date**: `2026-12-18`
* **Author**: Jason Yao (Independent Researcher, `@y22t19053`)
* **Contact Email**: `jason.yao@users.noreply.github.com`
* **Canonical Code Site**: https://github.com/y22t19053/gaia-harpoon
* **Software License**: GNU Affero General Public License v3.0 only (`SPDX-License-Identifier: AGPL-3.0-only`)
* **Catalog & Verification Cards License**: Creative Commons Attribution 4.0 International (`CC BY 4.0`)
* **Programming Language**: Python (>= 3.10)
* **Core Dependencies**: `pyarrow`, `numpy`, `scipy`, `pandas`, `matplotlib`, `Pillow`

## 2. Concise ASCL Abstract (165 Words — Ready to Paste)

`gaia-harpoon` is a serverless Python library and multi-core command-line engine for streaming and mining the 343 TB European Space Agency (ESA) Gaia Data Release 4 (DR4) time-domain archive directly from ESA's underlying Hive-partitioned Apache Parquet object store (`cdn.gea.esac.esa.int/Gaia/gdr4/`) without TAP/DataLink queue bottlenecks or `HTTP 503` timeouts. By combining an exact closed-form HEALPix level-12 NESTED quadtree shard router (`source_id >> 35`) with 64 KB Parquet footer binary search and 4 MB-chunked HTTP Range requests, `gaia-harpoon` extracts targeted 66-month tri-band (`G`, `BP`, `RP`) `EpochPhotometry` lightcurves in sub-second latency while avoiding single-stream CDN resets. On top of this zero-bulk-download transport layer, `gaia-harpoon` provides a 32-core parallel Hybrid Fourier + Dual-Gaussian eclipse pre-whitener and Box-Least-Squares (BLS) multi-period solver for `2+2` doubly eclipsing quadruple star systems and compact-companion ellipsoidal binaries, coupled with sub-arcsecond `GaiaSourceEnvironment` flux-conservation neighbor de-blending and an automated four-catalog anti-rediscovery gate (`AAVSO VSX`, `CDS VizieR`, `CDS SIMBAD`, and `Gaia DR4`).

## 3. Refereed / Archival Context & ADS Indexing Notes

* **Primary Data Release Addressed**: ESA Gaia Data Release 4 (released December 2, 2026; 1.5 trillion observations across 120 Parquet tables).
* **Suggested ASCL Subject Keywords**:
  * Gaia Data Release 4
  * Eclipsing binary stars
  * Multiple stars / Quadruple systems
  * Time-domain astronomy
  * Apache Parquet / HTTP Range streaming
  * Photometric de-blending
* **First-Light Verification Benchmark**: Includes full reproducible CLI commands, `benchmarks/dr4_first_light_discoveries.tsv`, and zero-EXIF four-panel diagnostic verification cards in `benchmarks/cards/`.
