# Community Astronomy Tool Directory Submission Packets

## 1. Pull Request Entry for `mbiesiad/awesome-astronomy`

* **Target Section**: `Software and Tools` -> `Python Packages & Data Access`
* **Exact Markdown Bullet**:

```markdown
- [gaia-harpoon](https://github.com/y22t19053/gaia-harpoon) - Serverless 4MB-Range Apache Parquet streamer, sub-arcsecond `GaiaSourceEnvironment` neighbor de-blender, and multi-core `2+2` doubly eclipsing quadruple / variable-star discovery engine for ESA Gaia DR4 (`AGPL-3.0-only`).
```

* **PR Title**: `Add gaia-harpoon (Serverless ESA Gaia DR4 Parquet streamer & multi-star discovery engine)`
* **PR Body Summary**:
  * Streams targeted 66-month `G/BP/RP` epoch photometry from ESA Gaia DR4's Hive-partitioned Parquet CDN (`cdn.gea.esac.esa.int/Gaia/gdr4/`) via O(1) HEALPix level-12 quadtree routing (`source_id >> 35`) and `<= 4 MB` HTTP Range chunks (zero `HTTP 503` TAP queue failures and zero 343 TB bulk downloads).
  * Includes automated `GaiaSourceEnvironment` milliarcsecond-scale flux-budget neighbor de-blending, multi-core Box-Least-Squares quadruple pre-whitening, unit + live DR4 integration tests, and reproducible first-light DR4 variable/multi-star benchmarks.

## 2. Pull Request Entry for `mpi-astronomy/awesome-astro-datascience`

* **Target Section**: `Time Series & Light Curves` / `Big Data & Cloud Archives`
* **Exact Markdown Bullet**:

```markdown
- [gaia-harpoon](https://github.com/y22t19053/gaia-harpoon) — Zero-queue HTTP-Range Parquet reader and 32-core BLS multi-period lightcurve discovery pipeline for ESA Gaia DR4's 343 TB `EpochPhotometry` and `GaiaSourceEnvironment` tables.
```

* **PR Title**: `Add gaia-harpoon: Serverless HTTP-Range Parquet streaming & BLS discovery pipeline for Gaia DR4`
* **PR Verification Checklist**:
  * Open-source license clearly declared (`GNU AGPL-3.0-only` + `CITATION.cff`).
  * Automated test suite (`python -m unittest discover -s tests -v`) passes with deterministic synthetic and live ESA Gaia DR4 checks.
  * Standalone CLI (`gaia-harpoon`) installable via `pip install .`.
