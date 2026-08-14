"""HTTP clients for literature metadata APIs."""

from literature.clients.crossref import enrich_crossref
from literature.clients.openalex import search_openalex
from literature.clients.unpaywall import get_oa_pdf_url

__all__ = ["search_openalex", "enrich_crossref", "get_oa_pdf_url"]
