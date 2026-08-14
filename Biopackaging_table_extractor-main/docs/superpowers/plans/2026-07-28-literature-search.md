# Literature Search Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LangChain literature agent that searches OpenAlex with biopackaging presets, keeps research journal articles only, downloads OA PDFs into `pdfs/`, and queues paywalled DOIs.

**Architecture:** Pure helpers (`filters`, `dedupe`, `catalog`, `download`) + thin HTTP clients (OpenAlex, Crossref, Unpaywall) under `literature/`. `literature_search_agent_tool` orchestrates; `langchain_agentic_pipeline.py` runs it before extraction.

**Tech Stack:** Python 3, `requests` (or `urllib` if preferred), PyYAML, `langchain_core.tools`, pytest with `unittest.mock` / `responses` (stdlib mock is enough).

## Global Constraints

- Free APIs only: OpenAlex, Crossref, Unpaywall (no Scholar scrape / no Scopus)
- Document types: research journal articles only (exclude review, book-chapter, book, editorial, letter, conference, proceedings, preprint, erratum, retraction)
- Missing/ambiguous type → exclude (fail closed)
- Delivery: catalog + OA PDF download + paywalled queue (no paywall bypass)
- Queries from `query_presets.yaml` (default preset id `default`)
- PDFs → project `pdfs/`; catalog → `output/literature/`
- Never invent DOI / OA status
- Per-paper fail-open; missing `UNPAYWALL_EMAIL` → catalog OK, downloads skipped with warning
- Paths under: `Biopackaging_table_extractor-main/`
- Spec: `docs/superpowers/specs/2026-07-28-literature-search-design.md`

## File map

| File | Responsibility |
|---|---|
| Create: `literature/__init__.py` | Package marker |
| Create: `literature/query_presets.yaml` | Biopackaging search presets |
| Create: `literature/filters.py` | Doc-type keep/drop |
| Create: `literature/dedupe.py` | DOI normalize + unique |
| Create: `literature/presets.py` | Load preset by id |
| Create: `literature/clients/openalex.py` | Search → normalized records |
| Create: `literature/clients/crossref.py` | Optional DOI enrich |
| Create: `literature/clients/unpaywall.py` | OA PDF URL |
| Create: `literature/download.py` | Save PDF to `pdfs/` |
| Create: `literature/catalog.py` | Write catalog + paywalled queue |
| Create: `literature/literature_search_agent.py` | `@tool` orchestrator |
| Create: `literature/test_literature.py` | Unit tests (mocked HTTP) |
| Modify: `langchain_agentic_pipeline.py` | Wire literature step + CLI flags |
| Modify: `shared/agentic_config.py` | Optional `LITERATURE_DIR` / PDF path helpers |

---

### Task 1: Presets, filters, dedupe (pure)

**Files:**
- Create: `Biopackaging_table_extractor-main/literature/__init__.py`
- Create: `Biopackaging_table_extractor-main/literature/query_presets.yaml`
- Create: `Biopackaging_table_extractor-main/literature/presets.py`
- Create: `Biopackaging_table_extractor-main/literature/filters.py`
- Create: `Biopackaging_table_extractor-main/literature/dedupe.py`
- Create: `Biopackaging_table_extractor-main/literature/test_literature.py`

**Interfaces:**
- Produces:
  - `load_preset(preset_id: str | None = "default", path: Path | None = None) -> dict` with keys `id`, `query`, `year_from`, `year_to`, `max_results`
  - `normalize_doi(doi: str | None) -> str | None`
  - `dedupe_by_doi(records: list[dict]) -> list[dict]`
  - `is_research_journal_article(doc_type: str | None) -> bool`
  - `filter_research_articles(records: list[dict]) -> list[dict]` (uses record key `doc_type`)

- [ ] **Step 1: Write failing tests**

Create `literature/test_literature.py`:

```python
from pathlib import Path

from literature.presets import load_preset
from literature.filters import is_research_journal_article, filter_research_articles
from literature.dedupe import normalize_doi, dedupe_by_doi


def test_load_default_preset():
    p = load_preset("default")
    assert p["id"] == "default"
    assert isinstance(p["query"], str) and len(p["query"]) > 5
    assert p["max_results"] >= 1


def test_filter_drops_reviews_and_books():
    assert is_research_journal_article("article") is True
    assert is_research_journal_article("journal-article") is True
    assert is_research_journal_article("review") is False
    assert is_research_journal_article("book-chapter") is False
    assert is_research_journal_article(None) is False
    kept = filter_research_articles([
        {"doi": "10.1/a", "doc_type": "article"},
        {"doi": "10.1/b", "doc_type": "review"},
        {"doi": "10.1/c", "doc_type": "book-chapter"},
    ])
    assert [r["doi"] for r in kept] == ["10.1/a"]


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
```

- [ ] **Step 2: Run tests — expect FAIL**

```powershell
cd Biopackaging_table_extractor-main
..\venv\Scripts\python.exe -m pytest literature/test_literature.py -v
```

Expected: import errors / missing modules.

- [ ] **Step 3: Implement presets/filters/dedupe + YAML**

`literature/__init__.py`: empty or docstring.

`literature/query_presets.yaml`:

```yaml
- id: default
  query: "edible film biopolymer starch chitosan mechanical properties packaging"
  year_from: 2015
  year_to: null
  max_results: 50
- id: edible_starch_mechanical
  query: "edible film starch chitosan mechanical properties"
  year_from: 2015
  year_to: null
  max_results: 50
- id: barrier_wvp
  query: "edible film water vapor permeability WVTR bioplastic packaging"
  year_from: 2015
  year_to: null
  max_results: 50
- id: plasticizer_effects
  query: "edible film plasticizer glycerol mechanical barrier properties"
  year_from: 2015
  year_to: null
  max_results: 50
```

`literature/presets.py`:

```python
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

_DEFAULT = Path(__file__).with_name("query_presets.yaml")

def load_preset(preset_id: Optional[str] = "default", path: Optional[Path] = None) -> Dict[str, Any]:
    pid = (preset_id or "default").strip()
    data = yaml.safe_load((path or _DEFAULT).read_text(encoding="utf-8")) or []
    for row in data:
        if str(row.get("id")) == pid:
            return {
                "id": row["id"],
                "query": row["query"],
                "year_from": row.get("year_from"),
                "year_to": row.get("year_to"),
                "max_results": int(row.get("max_results") or 50),
            }
    raise KeyError(f"Unknown preset_id: {pid}")
```

`literature/filters.py`:

```python
from __future__ import annotations
from typing import Any, Dict, List, Optional

_KEEP = {"article", "journal-article", "research-article"}
_DROP = {
    "review", "book-chapter", "book", "editorial", "letter",
    "conference", "proceedings", "proceedings-article", "preprint",
    "erratum", "retraction", "paratext",
}

def is_research_journal_article(doc_type: Optional[str]) -> bool:
    if not doc_type or not str(doc_type).strip():
        return False
    t = str(doc_type).strip().lower().replace("_", "-")
    if t in _DROP:
        return False
    if t in _KEEP:
        return True
    # OpenAlex sometimes uses "article" subtypes; fail closed otherwise
    return False

def filter_research_articles(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in records if is_research_journal_article(r.get("doc_type"))]
```

`literature/dedupe.py`:

```python
from __future__ import annotations
from typing import Any, Dict, List, Optional

def normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi or not str(doi).strip():
        return None
    d = str(doi).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix):]
    return d.strip() or None

def dedupe_by_doi(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in records:
        nd = normalize_doi(r.get("doi"))
        if nd is None:
            out.append(r)
            continue
        if nd in seen:
            continue
        seen.add(nd)
        rr = dict(r)
        rr["doi"] = nd
        out.append(rr)
    return out
```

Add `PyYAML` to project deps if missing (`requirements.txt` or note in commit to install `pyyaml`).

- [ ] **Step 4: Run tests — expect PASS**

```powershell
..\venv\Scripts\python.exe -m pytest literature/test_literature.py -v
```

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/literature
git commit -m "Add literature presets, doc-type filters, and DOI dedupe."
```

---

### Task 2: HTTP clients (mocked)

**Files:**
- Create: `Biopackaging_table_extractor-main/literature/clients/__init__.py`
- Create: `Biopackaging_table_extractor-main/literature/clients/openalex.py`
- Create: `Biopackaging_table_extractor-main/literature/clients/crossref.py`
- Create: `Biopackaging_table_extractor-main/literature/clients/unpaywall.py`
- Modify: `Biopackaging_table_extractor-main/literature/test_literature.py`

**Interfaces:**
- Consumes: none from Task 1 except normalized record shape
- Produces:
  - `search_openalex(query: str, *, year_from=None, year_to=None, max_results=50, mailto=None) -> list[dict]`
  - `enrich_crossref(doi: str) -> dict | None`
  - `get_oa_pdf_url(doi: str, email: str) -> str | None`
  - Normalized record keys: `title`, `authors`, `year`, `doi`, `venue`, `abstract`, `source`, `doc_type`, `oa_status` (optional)

- [ ] **Step 1: Write failing client tests (mocked)**

Append to `test_literature.py`:

```python
from unittest.mock import patch, MagicMock
from literature.clients.openalex import search_openalex
from literature.clients.unpaywall import get_oa_pdf_url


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
    with patch("literature.clients.openalex.requests.get", return_value=mock_resp):
        rows = search_openalex("starch film", max_results=10)
    assert len(rows) == 1
    assert rows[0]["title"] == "Edible starch film"
    assert rows[0]["doi"] == "https://doi.org/10.1000/test" or "10.1000/test" in rows[0]["doi"]
    assert rows[0]["doc_type"] == "article"
    assert rows[0]["source"] == "openalex"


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
```

- [ ] **Step 2: Run — expect FAIL**

```powershell
..\venv\Scripts\python.exe -m pytest literature/test_literature.py::test_search_openalex_normalizes_mock literature/test_literature.py::test_unpaywall_returns_pdf_url_or_none -v
```

- [ ] **Step 3: Implement clients**

Minimal `openalex.py` using `https://api.openalex.org/works` with `search`, `filter=publication_year:...`, `per-page`, `mailto` query param. Map `type` → `doc_type`, authors joined by `; `, venue from `primary_location.source.display_name`.

Minimal `unpaywall.py` using `https://api.unpaywall.org/v2/{doi}?email=...` → `best_oa_location.url_for_pdf`.

Minimal `crossref.py`: `https://api.crossref.org/works/{doi}` → optional enrich; return `None` on 404.

Use `requests` with timeout=30 and simple retry (1–2) on 429/5xx.

- [ ] **Step 4: Run full literature tests — PASS**

```powershell
..\venv\Scripts\python.exe -m pytest literature/test_literature.py -v
```

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/literature/clients Biopackaging_table_extractor-main/literature/test_literature.py
git commit -m "Add OpenAlex and Unpaywall clients for literature search."
```

---

### Task 3: Download + catalog writers

**Files:**
- Create: `Biopackaging_table_extractor-main/literature/download.py`
- Create: `Biopackaging_table_extractor-main/literature/catalog.py`
- Modify: `Biopackaging_table_extractor-main/literature/test_literature.py`

**Interfaces:**
- Produces:
  - `doi_to_filename(doi: str) -> str`
  - `download_pdf(url: str, dest: Path) -> Path` (skip if exists)
  - `write_catalog(records: list[dict], out_dir: Path) -> tuple[Path, Path]` → `(catalog.csv, catalog.jsonl)`
  - `append_paywalled(record: dict, path: Path) -> None`

- [ ] **Step 1: Failing tests**

```python
import json
from pathlib import Path
from literature.download import doi_to_filename, download_pdf
from literature.catalog import write_catalog, append_paywalled


def test_doi_to_filename_safe():
    name = doi_to_filename("10.1000/foo/bar")
    assert "/" not in name and "\\" not in name
    assert name.endswith(".pdf")


def test_download_pdf_writes_bytes(tmp_path):
    dest = tmp_path / "a.pdf"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"%PDF-1.4 mock"
    mock_resp.raise_for_status = MagicMock()
    with patch("literature.download.requests.get", return_value=mock_resp):
        path = download_pdf("https://example.org/a.pdf", dest)
    assert path.exists()
    assert path.read_bytes().startswith(b"%PDF")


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
```

- [ ] **Step 2: Run — FAIL then implement**

`download.py`: sanitize DOI → filename; if `dest.exists()` return dest; else GET stream write.

`catalog.py`: ensure dir; write CSV with fieldnames from spec; JSONL one object per line; append paywalled JSONL.

- [ ] **Step 3: Tests PASS + commit**

```powershell
..\venv\Scripts\python.exe -m pytest literature/test_literature.py -v
git add Biopackaging_table_extractor-main/literature/download.py Biopackaging_table_extractor-main/literature/catalog.py Biopackaging_table_extractor-main/literature/test_literature.py
git commit -m "Add literature PDF download and catalog writers."
```

---

### Task 4: `literature_search_agent_tool` orchestration

**Files:**
- Create: `Biopackaging_table_extractor-main/literature/literature_search_agent.py`
- Modify: `Biopackaging_table_extractor-main/shared/agentic_config.py` (add `LITERATURE_DIR = OUTPUT_DIR / "literature"` and ensure in `ensure_dirs`)
- Modify: `Biopackaging_table_extractor-main/literature/test_literature.py`

**Interfaces:**
- Consumes: all helpers from Tasks 1–3
- Produces: `@tool literature_search_agent_tool(...) -> str` JSON with keys from spec

- [ ] **Step 1: Failing test for orchestrator with full mocks**

```python
import json
from literature.literature_search_agent import run_literature_search


def test_run_literature_search_oa_and_paywall(tmp_path, monkeypatch):
    monkeypatch.setenv("UNPAYWALL_EMAIL", "me@example.com")
    papers = [
        {"title": "OA", "authors": "A", "year": 2021, "doi": "10.1/oa",
         "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article"},
        {"title": "Closed", "authors": "B", "year": 2021, "doi": "10.1/closed",
         "venue": "V", "abstract": "", "source": "openalex", "doc_type": "review"},
        {"title": "Pay", "authors": "C", "year": 2022, "doi": "10.1/pay",
         "venue": "V", "abstract": "", "source": "openalex", "doc_type": "article"},
    ]
    with patch("literature.literature_search_agent.search_openalex", return_value=papers), \
         patch("literature.literature_search_agent.get_oa_pdf_url",
               side_effect=lambda doi, email: "https://x.org/a.pdf" if doi.endswith("oa") else None), \
         patch("literature.literature_search_agent.download_pdf") as dl:
        dl.side_effect = lambda url, dest: dest.write_bytes(b"%PDF") or dest
        summary = run_literature_search(
            preset_id="default",
            max_results=10,
            download_pdfs=True,
            pdf_dir=tmp_path / "pdfs",
            out_dir=tmp_path / "lit",
        )
    assert summary["n_kept"] == 2  # review dropped
    assert summary["n_oa_downloaded"] == 1
    assert summary["n_paywalled"] == 1
    assert Path(summary["catalog_path"]).exists()
```

Also export `@tool` wrapping `run_literature_search` reading env paths (`PDF_FOLDER` / project `pdfs`, `LITERATURE_DIR`).

- [ ] **Step 2: Implement orchestrator**

Pseudo-order inside `run_literature_search`:
1. `load_preset`
2. `search_openalex`
3. `filter_research_articles` → `dedupe_by_doi`
4. For each: Unpaywall if email set and `download_pdfs`; else mark paywalled/skip download
5. `write_catalog`; append paywalled
6. Return summary dict (tool dumps JSON)

- [ ] **Step 3: Tests PASS + commit**

```powershell
..\venv\Scripts\python.exe -m pytest literature/test_literature.py -v
git add Biopackaging_table_extractor-main/literature/literature_search_agent.py Biopackaging_table_extractor-main/shared/agentic_config.py Biopackaging_table_extractor-main/literature/test_literature.py
git commit -m "Add literature_search_agent LangChain tool orchestration."
```

---

### Task 5: Wire `langchain_agentic_pipeline.py`

**Files:**
- Modify: `Biopackaging_table_extractor-main/langchain_agentic_pipeline.py`

**Interfaces:**
- Consumes: `literature_search_agent_tool`
- Produces: pipeline step + CLI flags `--skip-literature`, `--literature-only`, `--preset`

- [ ] **Step 1: Update orchestrator**

```python
from literature.literature_search_agent import literature_search_agent_tool

def run_agentic_pipeline(..., skip_literature: bool = False, literature_only: bool = False, preset: str = "default"):
    ensure_dirs()
    literature_result = None
    if not skip_literature:
        literature_result = json.loads(literature_search_agent_tool.invoke({
            "preset_id": preset,
            "max_results": 50,
            "download_pdfs": True,
        }))
        if literature_only:
            return {"literature_agent": literature_result}

    # existing extraction → prediction → xai
    ...
    return {..., "literature_agent": literature_result}
```

Add argparse flags matching the design. Default behavior: run literature then extraction (literature failures should warn but not hard-block extraction unless `literature_only`).

- [ ] **Step 2: Smoke import**

```powershell
..\venv\Scripts\python.exe -c "from literature.literature_search_agent import literature_search_agent_tool; from langchain_agentic_pipeline import run_agentic_pipeline; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Commit**

```powershell
git add Biopackaging_table_extractor-main/langchain_agentic_pipeline.py
git commit -m "Wire literature search agent before extraction in pipeline."
```

---

### Task 6: Manual verification notes (no code)

**Files:** none

- [ ] **Step 1: Document operator run**

```powershell
# set UNPAYWALL_EMAIL in .env first
..\venv\Scripts\python.exe langchain_agentic_pipeline.py --literature-only --preset default
```

Expect: `output/literature/catalog.*`, optional PDFs in `pdfs/`, paywalled queue.

- [ ] **Step 2: Confirm non-goals**

No Scholar scrape; no Scopus; reviews excluded by filter tests.

---

## Spec coverage check

| Spec requirement | Task |
|---|---|
| Presets YAML | Task 1 |
| Research-article filter fail-closed | Task 1 |
| DOI dedupe | Task 1 |
| OpenAlex / Unpaywall / Crossref | Task 2 |
| OA download + skip existing | Task 3 |
| Catalog + paywalled queue | Task 3 |
| LangChain tool + summary JSON | Task 4 |
| Pipeline before extraction + CLI | Task 5 |
| Mocked unit tests | Tasks 1–4 |
| No paywall bypass / no Scholar | Global + Task 6 |

## Placeholder / consistency review

- Fixed: tool return keys match design (`n_found`, `n_kept`, `n_oa_downloaded`, `n_paywalled`, paths).
- Fixed: `doc_type` missing → excluded.
- Note: implementer may add `requests`/`pyyaml` to a requirements file if not already present — do not invent Scholar clients.
