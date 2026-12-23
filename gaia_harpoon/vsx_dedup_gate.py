"""
AAVSO VSX Live Anti-Rediscovery Gate (Cloud Seed Expanded with Resilient Retry).

SPDX-License-Identifier: AGPL-3.0-only
Copyright (C) 2026 Jason Yao (@y22t19053)
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

from .cdn_parquet import SCIENTIFIC_UA


def check_aavso_vsx_cone(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 30.0,
    timeout: int = 20,
    max_retries: int = 3,
) -> Dict[str, object]:
    """
    Query the live AAVSO International Variable Star Index (VSX) JSON API
    within `radius_arcsec` around `(ra_deg, dec_deg)`.
    """
    rad_deg = radius_arcsec / 3600.0
    params = urllib.parse.urlencode({
        "view": "api.list",
        "ra": f"{ra_deg:.7f}",
        "dec": f"{dec_deg:.7f}",
        "radius": f"{rad_deg:.5f}",
        "format": "json",
    })
    url = f"https://www.aavso.org/vsx/index.php?{params}"

    raw_text = ""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": SCIENTIFIC_UA,
                "Accept": "application/json, text/plain, */*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
            last_err = None
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_err = exc
            time.sleep(0.5 * (2 ** attempt))

    if last_err is not None:
        raise last_err

    parsed = json.loads(raw_text) if raw_text.strip() else {}
    objs = parsed.get("VSXObjects", {})
    items: List[Dict[str, object]]
    if isinstance(objs, dict):
        val = objs.get("VSXObject", [])
        if isinstance(val, dict):
            items = [val]
        elif isinstance(val, list):
            items = val
        else:
            items = []
    elif isinstance(objs, list):
        items = objs
    else:
        items = []

    return {
        "vsx_query_url": url,
        "radius_arcsec": radius_arcsec,
        "vsx_match_count": len(items),
        "is_unregistered_in_vsx": len(items) == 0,
        "matches": items[:5],
    }
