"""PubMed Central official Open Access API.

PMC blocks direct scraping of its /pdf/ article URLs (returns an HTML
interstitial/verification page instead of the PDF). The official OA
service endpoint below is the legitimate, documented way to resolve a
PMCID to a real download link for articles in the PMC OA subset.

Docs: https://www.ncbi.nlm.nih.gov/pmc/tools/oai/
"""
from __future__ import annotations

import re
from typing import Optional

import requests

_OA_FCGI = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"


def get_pmc_id_from_url(url: str) -> Optional[str]:
    """Extract a PMCID (e.g. 'PMC10297947') from a pmc.ncbi.nlm.nih.gov URL."""
    m = re.search(r"PMC(\d+)", url)
    return f"PMC{m.group(1)}" if m else None


def get_pmc_oa_pdf_url(pmcid: str, timeout: int = 30) -> Optional[str]:
    """Resolve a PMCID to a legitimate PDF (or tar.gz) download URL via the
    official PMC OA service. Returns None if the article isn't in the OA
    subset or has no direct PDF listed.
    """
    resp = requests.get(_OA_FCGI, params={"id": pmcid}, timeout=timeout)
    resp.raise_for_status()
    text = resp.text

    m = re.search(r'href="([^"]+\.pdf)"', text)
    if m:
        return m.group(1).replace("ftp://", "https://")

    # Some records only expose a tar.gz bundle containing the PDF; not
    # handled here (would require extraction) but flagged for future work.
    return None
