import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from literature.clients.unpaywall import get_oa_pdf_url
from literature.download import doi_to_filename, download_pdf, is_pdf_bytes
from literature.literature_search_agent import run_literature_search
from literature.presets import load_preset
from literature.catalog import write_catalog, append_paywalled
from literature.clients.openalex import search_openalex
from literature.filters import is_research_journal_article, filter_research_articles
from literature.dedupe import normalize_doi, dedupe_by_doi


def test_load_default_preset():
    p = load_preset("default")
    assert p["id"] == "default"
    assert isinstance(p["query"], str) and len(p["query"]) > 5
    assert p["max_results"] >= 100
    assert p["year_from"] == 2021
    assert p["year_to"] == 2026


def test_filter_drops_reviews_and_books():
    assert is_research_journal_article("article") is True
    assert is_research_journal_article("journal-article") is True
    assert is_research_journal_article("review") is False
    assert is_research_journal_article("book-chapter") is False
    assert is_research_journal_article(None) is False
    assert is_research_journal_article("article", "Starch films: A review") is False
    kept = filter_research_articles([
        {"doi": "10.1/a", "doc_type": "article", "title": "Edible film study"},
        {"doi": "10.1/b", "doc_type": "review", "title": "Something"},
        {"doi": "10.1/c", "doc_type": "book-chapter", "title": "Chapter"},
        {"doi": "10.1/d", "doc_type": "article", "title": "A comprehensive review of packaging"},
    ])
    assert [r["doi"] for r in kept] == ["10.1/a"]


def test_filter_by_year_2021_2026():
    from literature.filters import filter_by_year

    rows = [
        {"doi": "10.1/old", "year": 2019, "doc_type": "article"},
        {"doi": "10.1/ok", "year": 2023, "doc_type": "article"},
        {"doi": "10.1/future", "year": 2027, "doc_type": "article"},
        {"doi": "10.1/unknown", "year": None, "doc_type": "article"},
    ]
    kept = filter_by_year(rows, year_from=2021, year_to=2026)
    assert [r["doi"] for r in kept] == ["10.1/ok"]


def test_dedupe_by_doi():
    assert normalize_doi("https://doi.org/10.1000/XYZ") == "10.1000/xyz"
    out = dedupe_by_doi([
        {"doi": "10.1000/ABC", "title": "first"},
        {"doi": "https://doi.org/10.1000/abc", "title": "dup"},
        {"doi": "10.1000/other", "title": "other"},
        {"doi": None, "title": "nodoi"},
    ])
    dois = [r.get("doi") for r in out]
    assert normalize_doi(dois[0]) == "10.1000/abc"
    assert any(normalize_doi(d) == "10.1000/other" for d in dois if d)
    # records without DOI are kept (cannot dedupe) — at most one pass-through each
    assert sum(1 for r in out if not r.get("doi")) == 1


def test_search_openalex_normalizes_mock():
    payload = {
        "results": [
            {
                "display_name": "Edible starch film",
                "publication_year": 2020,
                "type": "article",
                "doi": "https://doi.org/10.1000/test",
                "authorships": [{"author": {"display_name": "A Author"}}],
                "primary_location": {"source": {"display_name": "Food Pack"}},
                "abstract_inverted_index": None,
            }
        ]
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = payload
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.clients.openalex.requests.get", return_value=mock_resp) as get:
        rows = search_openalex("starch film", max_results=10)
    assert len(rows) == 1
    assert rows[0]["title"] == "Edible starch film"
    assert rows[0]["doi"] == "10.1000/test"
    assert rows[0]["doc_type"] == "article"
    assert rows[0]["source"] == "openalex"
    called_params = get.call_args.kwargs.get("params") or get.call_args[1].get("params")
    assert "is_oa:true" in called_params.get("filter", "")
    assert "type:article" in called_params.get("filter", "")


def test_search_openalex_skips_exclude_dois():
    payload = {
        "results": [
            {
                "display_name": "Old",
                "publication_year": 2020,
                "type": "article",
                "doi": "https://doi.org/10.1/old",
                "authorships": [],
                "primary_location": {"source": {"display_name": "V"}},
                "abstract_inverted_index": None,
            },
            {
                "display_name": "New",
                "publication_year": 2021,
                "type": "article",
                "doi": "https://doi.org/10.1/new",
                "authorships": [],
                "primary_location": {"source": {"display_name": "V"}},
                "abstract_inverted_index": None,
            },
        ]
    }
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = payload
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.clients.openalex.requests.get", return_value=mock_resp):
        rows = search_openalex("q", max_results=10, exclude_dois={"10.1/old"})
    assert [r["doi"] for r in rows] == ["10.1/new"]


def test_unpaywall_returns_pdf_url_or_none():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "best_oa_location": {"url_for_pdf": "https://example.org/paper.pdf"}
    }
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.clients.unpaywall.requests.get", return_value=mock_resp):
        url = get_oa_pdf_url("10.1000/test", "me@example.com")
    assert url == "https://example.org/paper.pdf"


def test_doi_to_filename_safe():
    name = doi_to_filename("10.1000/foo/bar")
    assert "/" not in name and "\\" not in name
    assert name.endswith(".pdf")


def test_download_pdf_writes_bytes(tmp_path):
    dest = tmp_path / "a.pdf"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"%PDF-1.4 mock"
    mock_resp.headers = {"Content-Type": "application/pdf"}
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.download._session.get", return_value=mock_resp):
        path = download_pdf("https://example.org/a.pdf", dest, polite_delay=0)
    assert path.exists()
    assert path.read_bytes().startswith(b"%PDF")


def test_download_pdf_rejects_html(tmp_path):
    dest = tmp_path / "fake.pdf"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"<!DOCTYPE html><html><body>paywall</body></html>"
    mock_resp.headers = {"Content-Type": "text/html"}
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.download._session.get", return_value=mock_resp):
        try:
            download_pdf("https://example.org/a.pdf", dest, polite_delay=0)
            assert False, "expected ValueError"
        except ValueError as exc:
            assert "HTML" in str(exc) or "not a PDF" in str(exc)
    assert not dest.exists()


def test_download_pdf_replaces_corrupt_existing(tmp_path):
    dest = tmp_path / "a.pdf"
    dest.write_bytes(b"<html>old</html>")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"%PDF-1.4 ok"
    mock_resp.headers = {"Content-Type": "application/pdf"}
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.download._session.get", return_value=mock_resp):
        path = download_pdf("https://example.org/a.pdf", dest, polite_delay=0)
    assert is_pdf_bytes(path.read_bytes())


def test_run_literature_search_catalog_only_successful_oa(tmp_path, monkeypatch):
    monkeypatch.setenv("UNPAYWALL_EMAIL", "me@example.com")
    monkeypatch.delenv("ELSEVIER_API_KEY", raising=False)
    papers = [
        {"title": "OA", "authors": "A", "year": 2021, "doi": "10.1/oa",
         "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article"},
        {"title": "Closed", "authors": "B", "year": 2021, "doi": "10.1/closed",
         "venue": "V", "abstract": "", "source": "openalex", "doc_type": "review"},
        {"title": "Pay", "authors": "C", "year": 2022, "doi": "10.1/pay",
         "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article"},
    ]
    with patch("literature.literature_search_agent.search_openalex", return_value=papers), \
         patch("literature.literature_search_agent.search_google_scholar", return_value=([], None)), \
         patch("literature.literature_search_agent.get_oa_pdf_urls",
               side_effect=lambda doi, email: ["https://x.org/a.pdf"] if doi.endswith("oa") else []), \
         patch("literature.literature_search_agent._try_semantic_scholar_download", return_value=False), \
         patch("literature.literature_search_agent._try_pmc_download", return_value=False), \
         patch("literature.literature_search_agent.download_pdf") as dl:
        dl.side_effect = lambda url, dest, **kw: dest.write_bytes(b"%PDF") or dest
        summary = run_literature_search(
            preset_id="default",
            max_results=10,
            download_pdfs=True,
            pdf_dir=tmp_path / "pdfs",
            out_dir=tmp_path / "lit",
        )
    assert summary["n_kept"] == 2
    assert summary["n_oa_downloaded"] == 1
    assert summary["n_skipped"] == 1
    assert summary["n_paywalled"] == 1
    assert Path(summary["catalog_path"]).exists()
    catalog_text = Path(summary["catalog_path"]).read_text(encoding="utf-8")
    assert "10.1/oa" in catalog_text
    assert "10.1/pay" not in catalog_text
    assert not (tmp_path / "lit" / "paywalled_queue.jsonl").exists()


def test_download_elsevier_pdf_client_still_works(tmp_path, monkeypatch):
    """Elsevier client kept for optional manual use; not wired in the agent."""
    from literature.clients.elsevier import download_elsevier_pdf

    monkeypatch.setenv("ELSEVIER_API_KEY", "test-key")
    dest = tmp_path / "e.pdf"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"%PDF-1.4 elsevier"
    mock_resp.headers = {"Content-Type": "application/pdf"}
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.clients.elsevier.requests.get", return_value=mock_resp) as get:
        path = download_elsevier_pdf("10.1016/j.foodhyd.2017.09.008", dest)
    assert path.exists() and is_pdf_bytes(path.read_bytes())
    assert get.call_args.kwargs["headers"]["X-ELS-APIKey"] == "test-key"


def test_serpapi_scholar_normalizes_organic():
    from literature.clients.serpapi_scholar import _normalize_organic

    rec = _normalize_organic({
        "title": "Biopack film",
        "type": "Pdf",
        "link": "https://doi.org/10.1000/xyz",
        "snippet": "About packaging",
        "publication_info": {"summary": "A Author - Journal, 2020"},
        "resources": [{"file_format": "PDF", "link": "https://ex.org/a.pdf"}],
    })
    assert rec is not None
    assert rec["doi"] == "10.1000/xyz"
    assert rec["year"] == 2020
    assert rec["scholar_pdf_urls"] == ["https://ex.org/a.pdf"]
    assert rec["source"] == "serpapi_scholar"


def test_merge_openalex_and_scholar_prefers_pdf_urls(tmp_path, monkeypatch):
    monkeypatch.setenv("UNPAYWALL_EMAIL", "me@example.com")
    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp")
    openalex = [{
        "title": "Same", "authors": "A", "year": 2023, "doi": "10.1/same",
        "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article",
    }]
    scholar = [{
        "title": "Same", "authors": "A", "year": 2023, "doi": "10.1/same",
        "venue": "V", "abstract": "", "source": "serpapi_scholar", "doc_type": "article",
        "scholar_pdf_urls": ["https://scholar.example/a.pdf"],
    }]
    with patch("literature.literature_search_agent.search_openalex", return_value=openalex), \
         patch("literature.literature_search_agent.search_google_scholar", return_value=(scholar, None)), \
         patch("literature.literature_search_agent.get_oa_pdf_urls", return_value=[]), \
         patch("literature.literature_search_agent._try_semantic_scholar_download", return_value=False), \
         patch("literature.literature_search_agent._try_pmc_download", return_value=False), \
         patch("literature.literature_search_agent.download_pdf") as dl:
        dl.side_effect = lambda url, dest, **kw: dest.write_bytes(b"%PDF") or dest
        summary = run_literature_search(
            preset_id="default", max_results=5, download_pdfs=True,
            pdf_dir=tmp_path / "pdfs", out_dir=tmp_path / "lit",
        )
    assert summary["n_scholar_pdf_downloaded"] == 1
    assert summary["n_oa_downloaded"] == 1
    assert summary.get("n_elsevier_downloaded", 0) == 0


def test_seen_dois_skips_previous_run(tmp_path, monkeypatch):
    monkeypatch.setenv("UNPAYWALL_EMAIL", "me@example.com")
    monkeypatch.delenv("ELSEVIER_API_KEY", raising=False)
    batch1 = [{
        "title": "One", "authors": "A", "year": 2022, "doi": "10.1/one",
        "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article",
    }]
    batch2 = [{
        "title": "Two", "authors": "B", "year": 2024, "doi": "10.1/two",
        "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article",
    }]
    with patch("literature.literature_search_agent.search_openalex", return_value=batch1), \
         patch("literature.literature_search_agent.search_google_scholar", return_value=([], None)), \
         patch("literature.literature_search_agent.get_oa_pdf_urls", return_value=["https://x.org/a.pdf"]), \
         patch("literature.literature_search_agent.download_pdf",
               side_effect=lambda url, dest, **kw: dest.write_bytes(b"%PDF") or dest), \
         patch("literature.literature_search_agent._try_semantic_scholar_download", return_value=False), \
         patch("literature.literature_search_agent._try_pmc_download", return_value=False):
        s1 = run_literature_search(
            preset_id="default", max_results=10, download_pdfs=True,
            pdf_dir=tmp_path / "pdfs", out_dir=tmp_path / "lit",
        )
    assert s1["n_kept"] == 1
    assert Path(s1["seen_path"]).exists()

    with patch("literature.literature_search_agent.search_openalex", return_value=batch1 + batch2) as search, \
         patch("literature.literature_search_agent.search_google_scholar", return_value=([], None)), \
         patch("literature.literature_search_agent.get_oa_pdf_urls", return_value=["https://x.org/a.pdf"]), \
         patch("literature.literature_search_agent.download_pdf",
               side_effect=lambda url, dest, **kw: dest.write_bytes(b"%PDF") or dest), \
         patch("literature.literature_search_agent._try_semantic_scholar_download", return_value=False), \
         patch("literature.literature_search_agent._try_pmc_download", return_value=False):
        s2 = run_literature_search(
            preset_id="default", max_results=10, download_pdfs=True,
            pdf_dir=tmp_path / "pdfs", out_dir=tmp_path / "lit",
        )
    # Second run should ask OpenAlex to exclude already-seen DOIs
    assert "10.1/one" in (search.call_args.kwargs.get("exclude_dois") or set())
    assert s2["n_kept"] == 1
    catalog = Path(s2["catalog_path"]).read_text(encoding="utf-8")
    assert "10.1/two" in catalog
    assert "10.1/one" not in catalog


def test_s2_oa_pdf_url_uses_api_key_header(monkeypatch):
    from literature.clients import semantic_scholar as s2

    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-s2-key")
    monkeypatch.setattr(s2, "_MIN_INTERVAL_SEC", 0)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"openAccessPdf": {"url": "https://cdn.example/p.pdf"}}
    with patch("literature.clients.semantic_scholar.requests.get", return_value=mock_resp) as get:
        url = s2.get_s2_oa_pdf_url("10.1000/abc")
    assert url == "https://cdn.example/p.pdf"
    assert get.call_args.kwargs["headers"]["x-api-key"] == "test-s2-key"


def test_browser_downloader_writes_pdf(tmp_path):
    from literature.clients.browser_download import BrowserDownloader

    class _FakeAPIResp:
        ok = True

        def body(self):
            return b"%PDF-1.4 browser"

    class _FakeRequest:
        def get(self, url, timeout=0):
            return _FakeAPIResp()

    class _FakePage:
        def goto(self, url, **kwargs):
            return None

        def wait_for_timeout(self, ms):
            return None

        def close(self):
            return None

    class _FakeCtx:
        def __init__(self):
            self.request = _FakeRequest()

        def new_page(self):
            return _FakePage()

        def close(self):
            return None

        def add_init_script(self, script):
            return None

    class _FakeBrowser:
        def close(self):
            return None

    dest = tmp_path / "b.pdf"
    bd = BrowserDownloader()
    bd._browser = _FakeBrowser()
    bd._context = _FakeCtx()
    path = bd.download("https://www.mdpi.com/2073-4360/15/4/793/pdf", dest)
    assert path.exists() and path.read_bytes().startswith(b"%PDF")


def test_catalog_and_paywalled(tmp_path):
    rows = [{
        "title": "T", "authors": "A", "year": 2020, "doi": "10.1/x",
        "venue": "V", "abstract": "", "source": "openalex",
        "oa_status": "closed", "pdf_path": None, "preset_id": "default",
        "doc_type": "article",
    }]
    csv_p, jsonl_p = write_catalog(rows, tmp_path)
    assert csv_p.exists() and jsonl_p.exists()
    q = tmp_path / "paywalled_queue.jsonl"
    append_paywalled(rows[0], q)
    line = q.read_text(encoding="utf-8").strip()
    assert json.loads(line)["doi"] == "10.1/x"
