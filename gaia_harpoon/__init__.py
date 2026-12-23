"""
gaia-harpoon: Serverless Zero-503 ESA Gaia DR4 4MB-Range Parquet Streamer,
Sub-Arcsecond Neighbor De-Blender, and Multi-Star Discovery Engine.

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""

from .cdn_parquet import (
    ChunkedHTTPRangeFile,
    GAIA_DR4_CDN_ROOT,
    MAX_RANGE_CHUNK,
    fetch_range_bytes,
    list_table_shards,
    read_parquet_table_shard,
    stream_epoch_photometry_batch,
)
from .healpix_router import (
    GaiaDR4ShardRouter,
    ang2pix_nest,
    cone_healpix_prefixes,
    healpix12_to_prefix,
    pix2ang_nest,
    source_id_to_healpix12,
    source_id_to_prefix,
)
from .vsx_dedup_gate import check_aavso_vsx_cone

__version__ = "1.0.0"
__author__ = "Jason Yao"

__all__ = [
    "__version__",
    "__author__",
    "GAIA_DR4_CDN_ROOT",
    "MAX_RANGE_CHUNK",
    "ChunkedHTTPRangeFile",
    "fetch_range_bytes",
    "list_table_shards",
    "read_parquet_table_shard",
    "stream_epoch_photometry_batch",
    "GaiaDR4ShardRouter",
    "ang2pix_nest",
    "pix2ang_nest",
    "cone_healpix_prefixes",
    "source_id_to_healpix12",
    "healpix12_to_prefix",
    "source_id_to_prefix",
    "check_aavso_vsx_cone",
]
