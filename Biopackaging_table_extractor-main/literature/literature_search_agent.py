"""LangChain tool orchestrating literature search, OpenAcess download, and catalog."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from literature.catalog import write_catalog
from literature.clients.browser_download import BrowserDownloader
from literature.clients.openalex import search_openalex
from literature.clients.pmc import get_pmc_id_from_url, get_pmc_oa_pdf_url
from literature.clients.semantic_scholar import get_s2_oa_pdf_url
from literature.clients.serpapi_scholar import search_google_scholar
from literature.clients.unpaywall import get_oa_pdf_urls
from literature.dedupe import dedupe_by_doi, normalize_doi
from literature.download import doi_to_filename, download_pdf
from literature.filters import filter_by_year, filter_research_articles
from literature.presets import load_preset
from literature.seen import load_seen_dois, merge_seen, reset_seen_dois, save_seen_dois
from shared.agentic_config import BASE_DIR, LITERATURE_DIR, ensure_dirs

logger = logging.getLogger(__name__)


def _default_pdf_dir() -> Path:
    env = os.getenv("PDF_FOLDER")
    if env:
        return Path(env)
    return BASE_DIR / "pdfs"


def _try_pmc_download(failed_urls: list[str], dest: Path) -> bool:
    for url in failed_urls:
        pmcid = get_pmc_id_from_url(url)
        if not pmcid:
            continue
        try:
            oa_url = get_pmc_oa_pdf_url(pmcid)
            if not oa_url:
                continue
            download_pdf(oa_url, dest)
            return True
        except Exception as exc:
            logger.warning("PMC OA API download failed for %s: %s", pmcid, exc)
    return False


def _try_semantic_scholar_download(doi: str, dest: Path) -> bool:
    try:
        s2_url = get_s2_oa_pdf_url(doi)
        if not s2_url:
            return False
        download_pdf(s2_url, dest)
        return True
    except Exception as exc:
        logger.warning("Semantic Scholar PDF download failed for %s: %s", doi, exc)
        return False


def _try_urls(urls: List[str], dest: Path, *, source: str) -> bool:
    for pdf_url in urls:
        try:
            download_pdf(pdf_url, dest)
            return True
        except Exception as exc:
            logger.warning("PDF download failed via %s (%s): %s", source, pdf_url, exc)
    return False


def _merge_raw(openalex_rows: List[Dict[str, Any]], scholar_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prefer OpenAlex metadata; keep Scholar PDF URLs when DOI matches."""
    by_doi: Dict[str, Dict[str, Any]] = {}
    no_doi: List[Dict[str, Any]] = []

    for rec in openalex_rows:
        row = dict(rec)
        nd = normalize_doi(row.get("doi"))
        if nd:
            row["doi"] = nd
            by_doi[nd] = row
        else:
            no_doi.append(row)

    for rec in scholar_rows:
        row = dict(rec)
        nd = normalize_doi(row.get("doi"))
        pdfs = list(row.get("scholar_pdf_urls") or [])
        if nd and nd in by_doi:
            existing = by_doi[nd]
            merged_pdfs = list(existing.get("scholar_pdf_urls") or [])
            for u in pdfs:
                if u not in merged_pdfs:
                    merged_pdfs.append(u)
            existing["scholar_pdf_urls"] = merged_pdfs
            if not existing.get("source"):
                existing["source"] = "openalex+scholar"
            else:
                existing["source"] = f"{existing.get('source')}+scholar"
            continue
        if nd:
            row["doi"] = nd
            by_doi[nd] = row
        else:
            no_doi.append(row)

    return list(by_doi.values()) + no_doi


def run_literature_search(
    preset_id: Optional[str] = "default",
    max_results: Optional[int] = None,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    download_pdfs: bool = True,
    *,
    pdf_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    reset_seen: bool = False,
) -> Dict[str, Any]:
    ensure_dirs()
    preset = load_preset(preset_id)
    pid = preset["id"]
    yf = year_from if year_from is not None else preset.get("year_from")
    yt = year_to if year_to is not None else preset.get("year_to")
    limit = max_results if max_results is not None else int(preset.get("max_results") or 100)
    unpaywall_email = os.getenv("UNPAYWALL_EMAIL")

    pdf_path = pdf_dir or _default_pdf_dir()
    lit_dir = out_dir or LITERATURE_DIR
    lit_dir.mkdir(parents=True, exist_ok=True)
    pdf_path.mkdir(parents=True, exist_ok=True)
    paywalled_path = lit_dir / "paywalled_queue.jsonl"

    if reset_seen:
        reset_seen_dois(lit_dir)
    seen = load_seen_dois(lit_dir)

    can_download = download_pdfs and bool(unpaywall_email or os.getenv("SERPAPI_API_KEY"))
    if download_pdfs and not unpaywall_email:
        logger.warning("UNPAYWALL_EMAIL not set; Unpaywall lookups disabled (Scholar/S2/PMC still tried).")

    fetch_target = max(limit * 3, limit + 50)
    openalex_rows = search_openalex(
        preset["query"],
        year_from=yf,
        year_to=yt,
        max_results=fetch_target,
        mailto=os.getenv("OPENALEX_MAILTO"),
        exclude_dois=seen,
    )
    scholar_query = preset.get("scholar_query") or preset["query"]
    scholar_rows, scholar_error = search_google_scholar(
        scholar_query,
        max_results=fetch_target,
        exclude_dois=seen,
        year_from=yf,
        year_to=yt,
    )
    raw = _merge_raw(openalex_rows, scholar_rows)
    n_found = len(raw)
    n_openalex = len(openalex_rows)
    n_scholar = len(scholar_rows)

    kept_all = filter_by_year(
        dedupe_by_doi(filter_research_articles(raw)),
        year_from=yf,
        year_to=yt,
    )
    kept: list[Dict[str, Any]] = []
    for rec in kept_all:
        nd = normalize_doi(rec.get("doi"))
        if nd:
            if nd in seen:
                continue
            kept.append(rec)
        else:
            # Scholar-only PDF candidates without DOI
            if not rec.get("scholar_pdf_urls"):
                continue
            title_key = f"title:{(rec.get('title') or '').strip().lower()}"
            if title_key in seen or title_key == "title:":
                continue
            kept.append(rec)
        if len(kept) >= limit:
            break

    n_oa_downloaded = 0
    n_skipped = 0
    n_pmc = 0
    n_s2 = 0
    n_scholar_pdf = 0
    n_browser = 0
    catalog_records: list[Dict[str, Any]] = []
    processed_keys: list[str] = []

    use_browser = os.getenv("USE_BROWSER_FALLBACK", "1").strip() != "0"
    browser_cm = BrowserDownloader() if (can_download and use_browser) else None

    def _process_records(browser_downloader: Optional[BrowserDownloader]) -> None:
        nonlocal n_oa_downloaded, n_skipped, n_pmc, n_s2, n_scholar_pdf, n_browser

        for record in kept:
            row = dict(record)
            row["preset_id"] = pid
            row.setdefault("oa_status", "unknown")
            row["pdf_path"] = None
            doi = row.get("doi")
            nd = normalize_doi(doi)
            if nd:
                processed_keys.append(nd)
            else:
                processed_keys.append(f"title:{(row.get('title') or '').strip().lower()}")

            if not can_download:
                n_skipped += 1
                continue

            scholar_pdfs = list(row.get("scholar_pdf_urls") or [])
            dest_name = doi_to_filename(doi) if nd else doi_to_filename(
                "title-" + re_sub_title(row.get("title") or "unknown")
            )
            dest = pdf_path / dest_name
            downloaded = False
            failed_urls: list[str] = []
            last_err: Optional[Exception] = None

            for pdf_url in scholar_pdfs:
                try:
                    download_pdf(pdf_url, dest)
                    row["pdf_path"] = str(dest)
                    row["oa_status"] = "oa"
                    row["pdf_source"] = "serpapi_scholar"
                    n_oa_downloaded += 1
                    n_scholar_pdf += 1
                    catalog_records.append(row)
                    downloaded = True
                    break
                except Exception as exc:
                    last_err = exc
                    failed_urls.append(pdf_url)
                    logger.warning("Scholar PDF failed for %s: %s", pdf_url, exc)

            pdf_urls: list[str] = []
            if not downloaded and nd and unpaywall_email:
                try:
                    pdf_urls = get_oa_pdf_urls(nd, unpaywall_email)
                except Exception as exc:
                    logger.warning("Unpaywall lookup failed for %s: %s", nd, exc)
                for pdf_url in pdf_urls:
                    try:
                        download_pdf(pdf_url, dest)
                        row["pdf_path"] = str(dest)
                        row["oa_status"] = "oa"
                        row["pdf_source"] = "unpaywall"
                        n_oa_downloaded += 1
                        catalog_records.append(row)
                        downloaded = True
                        break
                    except Exception as exc:
                        last_err = exc
                        failed_urls.append(pdf_url)
                        logger.warning("PDF download failed for %s via %s: %s", nd, pdf_url, exc)

            if not downloaded and nd and _try_semantic_scholar_download(nd, dest):
                row["pdf_path"] = str(dest)
                row["oa_status"] = "oa"
                row["pdf_source"] = "semantic_scholar"
                n_oa_downloaded += 1
                n_s2 += 1
                catalog_records.append(row)
                downloaded = True

            if not downloaded and _try_pmc_download(failed_urls, dest):
                row["pdf_path"] = str(dest)
                row["oa_status"] = "oa"
                row["pdf_source"] = "pmc"
                n_oa_downloaded += 1
                n_pmc += 1
                catalog_records.append(row)
                downloaded = True

            # 5) Real browser fingerprint for Cloudflare / bot-managed publishers
            if not downloaded and browser_downloader is not None:
                # Prefer publisher PDF URLs; also retry PMC links that returned HTML
                browser_targets: list[str] = []
                for u in failed_urls:
                    if u not in browser_targets:
                        browser_targets.append(u)
                for u in scholar_pdfs:
                    if u not in browser_targets:
                        browser_targets.append(u)
                for url in browser_targets[:3]:
                    try:
                        browser_downloader.download(url, dest)
                        row["pdf_path"] = str(dest)
                        row["oa_status"] = "oa"
                        row["pdf_source"] = "browser"
                        n_oa_downloaded += 1
                        n_browser += 1
                        catalog_records.append(row)
                        downloaded = True
                        break
                    except Exception as exc:
                        last_err = exc
                        logger.warning("Browser download failed for %s via %s: %s", nd, url, exc)

            if not downloaded:
                if last_err:
                    logger.warning(
                        "All PDF sources failed for %s: %s",
                        nd or row.get("title"),
                        last_err,
                    )
                n_skipped += 1

    if browser_cm is not None:
        try:
            with browser_cm as browser_downloader:
                _process_records(browser_downloader)
        except Exception as exc:
            logger.warning(
                "Browser fallback unavailable (%s); continuing without Playwright",
                exc,
            )
            _process_records(None)
    else:
        _process_records(None)

    seen = merge_seen(seen, processed_keys)
    seen_file = save_seen_dois(lit_dir, seen)

    csv_path, _ = write_catalog(catalog_records, lit_dir)

    return {
        "n_found": n_found,
        "n_openalex": n_openalex,
        "n_scholar": n_scholar,
        "scholar_error": scholar_error,
        "n_kept": len(kept),
        "n_new_target": limit,
        "n_oa_downloaded": n_oa_downloaded,
        "n_scholar_pdf_downloaded": n_scholar_pdf,
        "n_pmc_downloaded": n_pmc,
        "n_semantic_scholar_downloaded": n_s2,
        "n_browser_downloaded": n_browser,
        "n_skipped": n_skipped,
        "n_paywalled": n_skipped,
        "n_elsevier_downloaded": 0,
        "n_seen_total": len(seen),
        "seen_path": str(seen_file),
        "catalog_path": str(csv_path),
        "paywalled_path": str(paywalled_path),
        "pdf_dir": str(pdf_path),
    }


def re_sub_title(title: str) -> str:
    import re
    return re.sub(r"[^\w.\-]+", "_", title.strip())[:80] or "unknown"


@tool
def literature_search_agent_tool(
    preset_id: Optional[str] = "default",
    max_results: int = 100,
    year_from: Optional[int] = None,
    year_to: Optional[int] = None,
    download_pdfs: bool = True,
    reset_seen: bool = False,
) -> str:
    """Search OpenAlex + Google Scholar (SerpAPI), download OA PDFs, write catalog."""
    result = run_literature_search(
        preset_id=preset_id,
        max_results=max_results,
        year_from=year_from,
        year_to=year_to,
        download_pdfs=download_pdfs,
        reset_seen=reset_seen,
    )
    return json.dumps(result, ensure_ascii=False)
