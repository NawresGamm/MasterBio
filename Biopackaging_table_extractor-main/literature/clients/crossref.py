from __future__ import annotations

from typing import Any, Dict, Optional

import requests

from literature.dedupe import normalize_doi

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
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


def _format_authors(items: list) -> Optional[str]:
    names = []
    for item in items:
        given = item.get("given", "")
        family = item.get("family", "")
        name = f"{given} {family}".strip()
        if name:
            names.append(name)
    return "; ".join(names) if names else None


def enrich_crossref(doi: str) -> Optional[Dict[str, Any]]:
    nd = normalize_doi(doi)
    if not nd:
        return None
    resp = _get_with_retry(f"{CROSSREF_WORKS_URL}/{nd}")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    msg = resp.json().get("message", {})
    title = (msg.get("title") or [None])[0]
    return {
        "title": title,
        "authors": _format_authors(msg.get("author", [])),
        "year": msg.get("published-print", {}).get("date-parts", [[None]])[0][0]
        or msg.get("published-online", {}).get("date-parts", [[None]])[0][0],
        "doi": msg.get("DOI") or nd,
        "venue": msg.get("container-title", [None])[0],
        "abstract": msg.get("abstract"),
        "source": "crossref",
        "doc_type": msg.get("type"),
    }
