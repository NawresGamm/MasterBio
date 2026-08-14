from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import requests

from literature.dedupe import normalize_doi
from literature.download import is_pdf_bytes

ELSEVIER_ARTICLE_URL = "https://api.elsevier.com/content/article/doi/{doi}"


def is_likely_elsevier_doi(doi: str) -> bool:
    """Heuristic: common Elsevier DOI prefixes (API still validates entitlement)."""
    nd = normalize_doi(doi) or ""
    return nd.startswith("10.1016/") or nd.startswith("10.1006/")


def download_elsevier_pdf(
    doi: str,
    dest: Path,
    *,
    api_key: Optional[str] = None,
    inst_token: Optional[str] = None,
    timeout: int = 60,
) -> Path:
    """
    Fetch PDF via Elsevier Article Retrieval API.
    Requires ELSEVIER_API_KEY (and optional ELSEVIER_INSTTOKEN for institutional access).
    """
    key = api_key or os.getenv("ELSEVIER_API_KEY")
    if not key:
        raise ValueError("ELSEVIER_API_KEY not set")
    nd = normalize_doi(doi)
    if not nd:
        raise ValueError(f"Invalid DOI: {doi!r}")

    token = inst_token if inst_token is not None else os.getenv("ELSEVIER_INSTTOKEN")
    headers = {
        "Accept": "application/pdf",
        "X-ELS-APIKey": key,
    }
    if token:
        headers["X-ELS-Insttoken"] = token

    url = ELSEVIER_ARTICLE_URL.format(doi=quote(nd, safe="/"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = dest.read_bytes()
        if is_pdf_bytes(existing):
            return dest
        dest.unlink(missing_ok=True)

    resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    resp.raise_for_status()
    content = resp.content
    if not is_pdf_bytes(content):
        ctype = (resp.headers.get("Content-Type") or "").lower()
        raise ValueError(
            f"Elsevier response is not a PDF for {nd} (Content-Type={ctype!r}, bytes={len(content)})"
        )
    dest.write_bytes(content)
    return dest
