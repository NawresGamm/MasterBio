"""Semantic Scholar Graph API — OA PDF lookup (+ optional API key).

Uses SEMANTIC_SCHOLAR_API_KEY via header ``x-api-key``.
Approved keys are typically limited to ~1 request/second — we throttle
locally to stay under that limit.

Docs: https://api.semanticscholar.org/api-docs/graph
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional
from urllib.parse import quote

import requests

from literature.dedupe import normalize_doi

logger = logging.getLogger(__name__)

_BASE = "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
_MIN_INTERVAL_SEC = 1.05  # stay under 1 req/s cumulative limit
_lock = threading.Lock()
_last_request_at = 0.0


def _throttle() -> None:
    global _last_request_at
    with _lock:
        now = time.monotonic()
        wait = _MIN_INTERVAL_SEC - (now - _last_request_at)
        if wait > 0:
            time.sleep(wait)
        _last_request_at = time.monotonic()


def _headers() -> dict[str, str]:
    headers: dict[str, str] = {"Accept": "application/json"}
    api_key = (os.getenv("SEMANTIC_SCHOLAR_API_KEY") or "").strip()
    if api_key:
        headers["x-api-key"] = api_key
    else:
        logger.debug("SEMANTIC_SCHOLAR_API_KEY not set; using anonymous S2 quota")
    return headers


def get_s2_oa_pdf_url(doi: str, timeout: int = 30) -> Optional[str]:
    """Return openAccessPdf.url for a DOI, or None."""
    nd = normalize_doi(doi)
    if not nd:
        return None

    _throttle()
    url = _BASE.format(doi=quote(nd, safe=""))
    try:
        resp = requests.get(
            url,
            params={"fields": "openAccessPdf,isOpenAccess"},
            headers=_headers(),
            timeout=timeout,
        )
    except requests.RequestException as exc:
        logger.warning("Semantic Scholar request failed for %s: %s", nd, exc)
        return None

    if resp.status_code == 429:
        logger.warning("Semantic Scholar rate-limited for %s; backing off", nd)
        time.sleep(2.0)
        return None
    if resp.status_code != 200:
        logger.debug("Semantic Scholar HTTP %s for %s", resp.status_code, nd)
        return None

    payload = resp.json() or {}
    data = payload.get("openAccessPdf") or {}
    pdf_url = data.get("url")
    return pdf_url if isinstance(pdf_url, str) and pdf_url.strip() else None
