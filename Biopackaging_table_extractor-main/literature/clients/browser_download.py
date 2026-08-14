"""Playwright Chromium fallback for publisher PDF URLs that block ``requests``.

Cloudflare / bot management often accepts a real browser TLS fingerprint
while rejecting scripted HTTP clients. For MDPI-like sites we first open the
HTML article page (to pass JS challenges / set cookies), then fetch the PDF
with the same browser context.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse, urlunparse

from literature.download import is_pdf_bytes

logger = logging.getLogger(__name__)


def _landing_url_for_pdf(url: str) -> Optional[str]:
    """Derive an HTML article URL from a publisher PDF URL when possible."""
    u = urlparse(url)
    host = (u.netloc or "").lower()
    path = u.path or ""

    # MDPI: /2073-4360/15/4/793/pdf → /2073-4360/15/4/793
    if "mdpi.com" in host and "/pdf" in path:
        new_path = path.split("/pdf")[0]
        return urlunparse((u.scheme, u.netloc, new_path, "", "", ""))

    # Hindawi downloads often need the article page first
    if "hindawi.com" in host and path.endswith(".pdf"):
        return None

    # Generic: strip trailing /pdf
    if path.rstrip("/").endswith("/pdf"):
        new_path = path.rstrip("/")[:-4]
        return urlunparse((u.scheme, u.netloc, new_path, "", "", ""))

    return None


class BrowserDownloader:
    """Reuse one Chromium instance for a whole literature run."""

    def __init__(self, *, headless: bool = True, timeout_ms: int = 90_000) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self._pw = None
        self._browser = None
        self._context = None

    def __enter__(self) -> "BrowserDownloader":
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "playwright is not installed. Run: "
                "pip install playwright && playwright install chromium"
            ) from exc
        self._pw = sync_playwright().start()
        # Prefer full Chromium over headless_shell when available (better CF pass rates).
        launch_kwargs = {
            "headless": self.headless,
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        try:
            self._browser = self._pw.chromium.launch(**launch_kwargs)
        except Exception:
            # Sandbox / missing browser binary — re-raise with install hint
            raise
        self._context = self._browser.new_context(
            accept_downloads=True,
            ignore_https_errors=True,
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
            ),
            extra_http_headers={
                "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        # Soften navigator.webdriver detection a bit
        self._context.add_init_script(
            "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self._context is not None:
                self._context.close()
            if self._browser is not None:
                self._browser.close()
        finally:
            if self._pw is not None:
                self._pw.stop()
            self._context = None
            self._browser = None
            self._pw = None

    def _warmup(self, page, url: str) -> None:
        landing = _landing_url_for_pdf(url)
        if not landing:
            return
        try:
            page.goto(landing, wait_until="domcontentloaded", timeout=self.timeout_ms)
            # Allow Cloudflare / MDPI JS challenges to settle
            page.wait_for_timeout(4500)
        except Exception as exc:
            logger.debug("Warmup navigation failed for %s: %s", landing, exc)

    def _fetch_via_context_request(self, url: str) -> Optional[bytes]:
        assert self._context is not None
        try:
            resp = self._context.request.get(url, timeout=self.timeout_ms)
            if not resp.ok:
                return None
            body = resp.body()
            return body if is_pdf_bytes(body) else None
        except Exception as exc:
            logger.debug("context.request.get failed for %s: %s", url, exc)
            return None

    def _fetch_via_response_intercept(self, page, url: str) -> Optional[bytes]:
        try:
            with page.expect_response(
                lambda r: "application/pdf" in (r.headers.get("content-type") or "").lower()
                or (r.url.endswith(".pdf") and r.status == 200),
                timeout=self.timeout_ms,
            ) as ri:
                page.goto(url, wait_until="commit", timeout=self.timeout_ms)
            body = ri.value.body()
            return body if is_pdf_bytes(body) else None
        except Exception as exc:
            logger.debug("PDF response intercept failed for %s: %s", url, exc)
            return None

    def _fetch_via_goto_body(self, page, url: str) -> Optional[bytes]:
        try:
            resp = page.goto(url, wait_until="networkidle", timeout=self.timeout_ms)
            if resp is not None:
                body = resp.body()
                if is_pdf_bytes(body):
                    return body
            # Some viewers embed PDF after JS; try context request again post-nav
            return self._fetch_via_context_request(url)
        except Exception as exc:
            logger.debug("goto body failed for %s: %s", url, exc)
            return None

    def download(self, url: str, dest: Path) -> Path:
        if self._context is None:
            raise RuntimeError("BrowserDownloader must be used as a context manager")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and is_pdf_bytes(dest.read_bytes()):
            return dest
        if dest.exists():
            dest.unlink(missing_ok=True)

        page = self._context.new_page()
        content: Optional[bytes] = None
        try:
            self._warmup(page, url)
            content = self._fetch_via_context_request(url)
            if not content:
                content = self._fetch_via_response_intercept(page, url)
            if not content:
                content = self._fetch_via_goto_body(page, url)
        finally:
            page.close()

        if not content or not is_pdf_bytes(content):
            raise ValueError(f"Browser download is not a PDF for url={url!r}")
        dest.write_bytes(content)
        return dest
