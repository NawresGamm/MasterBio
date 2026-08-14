"""Google Scholar search via SerpAPI (legal API wrapper, not HTML scraping).

Requires ``SERPAPI_API_KEY`` and the ``google-search-results`` package
(``from serpapi import GoogleScholarSearch``).
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Set

from literature.dedupe import normalize_doi

logger = logging.getLogger(__name__)

_DOI_RE = re.compile(
    r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b",
    re.IGNORECASE,
)


def _extract_doi(*texts: Optional[str]) -> Optional[str]:
    for text in texts:
        if not text:
            continue
        m = _DOI_RE.search(text)
        if m:
            return normalize_doi(m.group(1))
    return None


def _extract_year(summary: Optional[str]) -> Optional[int]:
    if not summary:
        return None
    matches = re.findall(r"\b((?:19|20)\d{2})\b", summary)
    if not matches:
        return None
    return int(matches[-1])


def _pdf_urls_from_resources(resources: Any) -> List[str]:
    urls: List[str] = []
    if not isinstance(resources, list):
        return urls
    for res in resources:
        if not isinstance(res, dict):
            continue
        fmt = str(res.get("file_format") or "").upper()
        link = res.get("link")
        if not isinstance(link, str) or not link.strip():
            continue
        if fmt == "PDF" or link.lower().endswith(".pdf"):
            urls.append(link.strip())
    return urls


def _normalize_organic(item: dict) -> Optional[Dict[str, Any]]:
    title = item.get("title")
    if not isinstance(title, str) or not title.strip():
        return None
    pub = item.get("publication_info") or {}
    summary = pub.get("summary") if isinstance(pub, dict) else None
    authors = None
    if isinstance(pub, dict) and isinstance(pub.get("authors"), list):
        names = [
            a.get("name")
            for a in pub["authors"]
            if isinstance(a, dict) and a.get("name")
        ]
        if names:
            authors = "; ".join(names)
    link = item.get("link") if isinstance(item.get("link"), str) else None
    snippet = item.get("snippet") if isinstance(item.get("snippet"), str) else None
    doi = _extract_doi(link, snippet, summary, title)
    result_type = str(item.get("type") or "article").strip().lower() or "article"
    # Scholar marks some rows as [PDF] / [HTML] / [CITATION] / [BOOK] etc.
    if result_type in {"citation", "book", "pdf"}:
        # "pdf" badge is still an article with a PDF link
        if result_type == "pdf":
            result_type = "article"
        elif result_type != "pdf":
            pass
    record: Dict[str, Any] = {
        "title": title.strip(),
        "authors": authors,
        "year": _extract_year(summary if isinstance(summary, str) else None),
        "doi": doi,
        "venue": summary,
        "abstract": snippet,
        "source": "serpapi_scholar",
        "doc_type": "article" if result_type not in {"review", "book", "book-chapter"} else result_type,
        "scholar_pdf_urls": _pdf_urls_from_resources(item.get("resources")),
        "scholar_link": link,
    }
    return record


def search_google_scholar(
    query: str,
    *,
    max_results: int = 100,
    api_key: Optional[str] = None,
    hl: str = "en",
    exclude_dois: Optional[Set[str]] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> tuple[List[Dict[str, Any]], Optional[str]]:
    """Search Google Scholar via SerpAPI.

    Returns ``(records, error_message)``. ``error_message`` is set when the
    API key is invalid or the request fails; ``records`` may still be empty.
    """
    key = (api_key or os.getenv("SERPAPI_API_KEY") or "").strip()
    if not key:
        msg = "SERPAPI_API_KEY not set; skipping Google Scholar search"
        logger.warning(msg)
        return [], msg

    try:
        from serpapi import GoogleScholarSearch
    except ImportError:
        msg = "Package google-search-results not installed; pip install google-search-results"
        logger.warning(msg)
        return [], msg

    exclude: Set[str] = set()
    for d in exclude_dois or set():
        nd = normalize_doi(d)
        if nd:
            exclude.add(nd)

    params_base: Dict[str, Any] = {
        "engine": "google_scholar",
        "q": query,
        "hl": hl,
        "api_key": key,
    }
    if year_from is not None:
        params_base["as_ylo"] = int(year_from)
    if year_to is not None:
        params_base["as_yhi"] = int(year_to)

    out: List[Dict[str, Any]] = []
    seen_batch: Set[str] = set()
    start = 0
    page_size = 20
    max_pages = max(1, (max_results + page_size - 1) // page_size + 2)
    last_error: Optional[str] = None

    for _ in range(max_pages):
        if len(out) >= max_results:
            break
        params = dict(params_base)
        params["start"] = start
        params["num"] = page_size
        try:
            raw = GoogleScholarSearch(params).get_dict()
        except Exception as exc:
            last_error = str(exc)
            logger.warning("SerpAPI Google Scholar search failed: %s", exc)
            break
        if isinstance(raw.get("error"), str) and raw["error"].strip():
            last_error = raw["error"].strip()
            logger.warning("SerpAPI Google Scholar error: %s", last_error)
            break
        organic = raw.get("organic_results") or []
        if not organic:
            break
        for item in organic:
            if not isinstance(item, dict):
                continue
            rec = _normalize_organic(item)
            if not rec:
                continue
            nd = normalize_doi(rec.get("doi"))
            if nd:
                if nd in exclude or nd in seen_batch:
                    continue
                seen_batch.add(nd)
                rec["doi"] = nd
            else:
                title_key = (rec.get("title") or "").strip().lower()
                if not title_key or title_key in seen_batch:
                    continue
                if not rec.get("scholar_pdf_urls") and not rec.get("scholar_link"):
                    continue
                seen_batch.add(title_key)
            out.append(rec)
            if len(out) >= max_results:
                break
        start += page_size
        if not (raw.get("serpapi_pagination") or {}).get("next") and len(organic) < page_size:
            break

    return out, last_error
