from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

import requests

from literature.dedupe import normalize_doi

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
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


def _reconstruct_abstract(inverted_index: Optional[dict]) -> Optional[str]:
    if not inverted_index:
        return None
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions[i] = word
    if not positions:
        return None
    return " ".join(positions[i] for i in sorted(positions))


def _normalize_work(work: dict) -> dict:
    authors = "; ".join(
        a.get("author", {}).get("display_name", "")
        for a in work.get("authorships", [])
        if a.get("author", {}).get("display_name")
    )
    pl = work.get("primary_location") or {}
    source = pl.get("source") or {}
    record: Dict[str, Any] = {
        "title": work.get("display_name"),
        "authors": authors or None,
        "year": work.get("publication_year"),
        "doi": work.get("doi"),
        "venue": source.get("display_name"),
        "abstract": _reconstruct_abstract(work.get("abstract_inverted_index")),
        "source": "openalex",
        "doc_type": work.get("type"),
    }
    oa = work.get("open_access") or {}
    if oa.get("oa_status"):
        record["oa_status"] = oa["oa_status"]
    return record


def search_openalex(
    query: str,
    *,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    max_results: int = 100,
    mailto: Optional[str] = None,
    exclude_dois: Optional[Set[str]] = None,
    max_pages: int = 25,
) -> List[Dict[str, Any]]:
    """Search OpenAlex OA works, paginating until max_results new DOIs (not in exclude)."""
    exclude: Set[str] = set()
    for d in exclude_dois or set():
        nd = normalize_doi(d)
        if nd:
            exclude.add(nd)

    filters: List[str] = ["is_oa:true", "type:article"]
    if year_from is not None and year_to is not None:
        filters.append(f"publication_year:{year_from}-{year_to}")
    elif year_from is not None:
        filters.append(f"publication_year:{year_from}-")
    elif year_to is not None:
        filters.append(f"publication_year:-{year_to}")

    per_page = min(200, max(max_results, 25))
    out: List[Dict[str, Any]] = []
    seen_batch: Set[str] = set()

    for page in range(1, max_pages + 1):
        if len(out) >= max_results:
            break
        params: Dict[str, Any] = {
            "search": query,
            "filter": ",".join(filters),
            "per-page": per_page,
            "page": page,
        }
        if mailto:
            params["mailto"] = mailto

        resp = _get_with_retry(OPENALEX_WORKS_URL, params=params)
        resp.raise_for_status()
        results = resp.json().get("results", []) or []
        if not results:
            break

        for work in results:
            rec = _normalize_work(work)
            nd = normalize_doi(rec.get("doi"))
            if not nd or nd in exclude or nd in seen_batch:
                continue
            seen_batch.add(nd)
            rec["doi"] = nd
            out.append(rec)
            if len(out) >= max_results:
                break

        if len(results) < per_page:
            break

    return out
