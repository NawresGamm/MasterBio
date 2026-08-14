from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from literature.clients.review_classifier import is_review_by_abstract

_KEEP = {"article", "journal-article", "research-article"}
_DROP = {
    "review", "book-chapter", "book", "editorial", "letter",
    "conference", "proceedings", "proceedings-article", "preprint",
    "erratum", "retraction", "paratext",
    "systematic-review", "meta-analysis",
}

_REVIEW_TITLE_RE = re.compile(
    r"(?i)\b("
    r"a\s+review|an\s+overview|systematic\s+review|literature\s+review|"
    r"state[- ]of[- ]the[- ]art|meta[- ]analysis|scoping\s+review|"
    r"narrative\s+review|critical\s+review|comprehensive\s+review"
    r")\b"
)


def is_research_journal_article(
    doc_type: Optional[str],
    title: Optional[str] = None,
    abstract: Optional[str] = None,
) -> bool:
    if title and _REVIEW_TITLE_RE.search(str(title)):
        return False
    if not doc_type or not str(doc_type).strip():
        if not (title and str(title).strip()):
            return False
        # Ambiguous Scholar-like row: optional LLM only when enabled.
        verdict = is_review_by_abstract(title, abstract)
        if verdict is True:
            return False
        return True
    t = str(doc_type).strip().lower().replace("_", "-")
    if t in _DROP:
        return False
    if t in _KEEP:
        return True
    return False


def filter_research_articles(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        r
        for r in records
        if is_research_journal_article(r.get("doc_type"), r.get("title"), r.get("abstract"))
    ]


def in_year_range(
    year: Optional[int],
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> bool:
    if year is None:
        return False
    try:
        y = int(year)
    except (TypeError, ValueError):
        return False
    if year_from is not None and y < int(year_from):
        return False
    if year_to is not None and y > int(year_to):
        return False
    return True


def filter_by_year(
    records: List[Dict[str, Any]],
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
) -> List[Dict[str, Any]]:
    if year_from is None and year_to is None:
        return list(records)
    return [r for r in records if in_year_range(r.get("year"), year_from, year_to)]
