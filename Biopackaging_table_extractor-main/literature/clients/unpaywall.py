from __future__ import annotations

from typing import Optional

import requests

from literature.dedupe import normalize_doi

UNPAYWALL_URL = "https://api.unpaywall.org/v2"
_RETRY_STATUSES = {429, 500, 502, 503, 504}


def _get_with_retry(
    url: str,
    *,
    params: dict | None = None,
    max_retries: int = 2,
    timeout: int = 30,
) -> requests.Response:
    last: requests.Response | None = None
    for attempt in range(max_retries + 1):
        resp = requests.get(url, params=params, timeout=timeout)
        last = resp
        if resp.status_code in _RETRY_STATUSES and attempt < max_retries:
            continue
        return resp
    assert last is not None
    return last


def _pdf_urls_from_payload(data: dict) -> list[str]:
    """Prefer explicit PDF URLs from best + all OA locations (no landing pages)."""
    urls: list[str] = []
    seen: set[str] = set()

    def add(u: object) -> None:
        if isinstance(u, str) and u.strip() and u not in seen:
            seen.add(u)
            urls.append(u.strip())

    best = data.get("best_oa_location") or {}
    add(best.get("url_for_pdf"))
    for loc in data.get("oa_locations") or []:
        if isinstance(loc, dict):
            add(loc.get("url_for_pdf"))
    return urls


def get_oa_pdf_url(doi: str, email: str) -> Optional[str]:
    """Return first Unpaywall url_for_pdf, or None if no direct PDF link."""
    nd = normalize_doi(doi)
    if not nd:
        return None
    resp = _get_with_retry(f"{UNPAYWALL_URL}/{nd}", params={"email": email})
    resp.raise_for_status()
    urls = _pdf_urls_from_payload(resp.json())
    return urls[0] if urls else None


def get_oa_pdf_urls(doi: str, email: str) -> list[str]:
    """All distinct Unpaywall url_for_pdf candidates for a DOI."""
    nd = normalize_doi(doi)
    if not nd:
        return []
    resp = _get_with_retry(f"{UNPAYWALL_URL}/{nd}", params={"email": email})
    resp.raise_for_status()
    return _pdf_urls_from_payload(resp.json())
