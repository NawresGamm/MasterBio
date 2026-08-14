from __future__ import annotations

import random
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter, Retry

from literature.dedupe import normalize_doi

_UNSAFE_CHARS = re.compile(r"[^\w.\-]+")

# En-tête crédible de navigateur : plusieurs éditeurs (MDPI notamment)
# renvoient un 403 sur les requêtes scriptées mal identifiées, même
# pour des articles réellement en open access.
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
    "Connection": "keep-alive",
}

_session = requests.Session()
_session.mount(
    "https://",
    HTTPAdapter(max_retries=Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )),
)


def doi_to_filename(doi: str) -> str:
    nd = normalize_doi(doi) or doi.strip()
    safe = _UNSAFE_CHARS.sub("_", nd)
    return f"{safe}.pdf"


def is_pdf_bytes(content: bytes) -> bool:
    """True if body looks like a PDF (magic header), not HTML/error pages."""
    if not content or len(content) < 5:
        return False
    head = content.lstrip()[:16]
    return head.startswith(b"%PDF")


def _looks_like_html(content: bytes) -> bool:
    sample = content.lstrip()[:200].lower()
    return sample.startswith(b"<!doctype") or sample.startswith(b"<html") or b"<html" in sample[:100]


def download_pdf(url: str, dest: Path, *, polite_delay: float = 1.5) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        existing = dest.read_bytes()
        if is_pdf_bytes(existing):
            return dest
        dest.unlink(missing_ok=True)

    domain = urlparse(url).netloc
    headers = dict(_BROWSER_HEADERS)
    headers["Referer"] = f"https://{domain}/"

    # Délai poli + gigue aléatoire : évite le blocage anti-bot déclenché
    # par des requêtes trop rapprochées (MDPI en particulier limite
    # agressivement les clients qui enchaînent les téléchargements).
    if polite_delay > 0:
        time.sleep(polite_delay + random.uniform(0, 1.0))

    resp = _session.get(url, timeout=60, headers=headers, allow_redirects=True)
    resp.raise_for_status()
    content = resp.content
    ctype = (resp.headers.get("Content-Type") or "").lower()

    if not is_pdf_bytes(content):
        kind = "HTML" if _looks_like_html(content) else "non-PDF"
        raise ValueError(
            f"Download is {kind}, not a PDF (Content-Type={ctype!r}, url={url!r})"
        )

    dest.write_bytes(content)
    return dest
