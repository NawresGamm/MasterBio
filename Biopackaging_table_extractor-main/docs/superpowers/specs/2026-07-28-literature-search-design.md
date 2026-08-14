# Literature Search Agent Design

**Date:** 2026-07-28  
**Status:** Approved (brainstorming)  
**Approach:** LangChain `@tool` agent in package `literature/`, wired before extraction in the agentic pipeline

## Goals

1. Automate discovery of scientific **research journal articles** for the biopackaging / edible-film topic.
2. Build a durable **catalog** (metadata + DOI + OA status).
3. **Download open-access PDFs** into `pdfs/` for the existing extraction pipeline.
4. Queue **paywalled** papers for manual follow-up (no paywall bypass).
5. Avoid chronophage manual search while staying within legal free APIs.

## Non-goals

- Google Scholar official API or HTML scraping
- Scopus / Web of Science (requires institutional keys; out of v1)
- Downloading copyrighted paywalled full text without entitlement
- Reviews, book chapters, editorials, conference papers, preprints (v1)
- Replacing `agentfusion` extraction logic

## Decisions locked

| Topic | Choice |
|---|---|
| Delivery | Catalog + OA PDF download + paywalled queue |
| APIs | Free only: OpenAlex (primary search), Crossref (DOI enrich), Unpaywall (OA PDF URL) |
| Document types | Research journal articles only |
| Queries | Preset YAML for biopackaging (optional override later if needed) |
| Integration style | LangChain tool agent (`literature_search_agent_tool`) + pipeline step before extraction |

---

## Architecture

```
query_presets.yaml
        ↓
OpenAlex search (filter: is_oa:true + years)
        ↓
type filter (research article only)
        ↓
DOI dedupe (+ optional Crossref enrich)
        ↓
Unpaywall lookup
   ├─ OA PDF URL → download OK → catalog + pdfs/{doi_safe}.pdf
   └─ no URL / download fail → skip (not catalogued)
        ↓
catalog.csv + catalog.jsonl  (successful free PDFs only)
        ↓
langchain_agentic_pipeline (before extraction)
```

### Package layout

```
Biopackaging_table_extractor-main/
  literature/
    __init__.py
    query_presets.yaml
    literature_search_agent.py   # @tool entry point
    filters.py
    dedupe.py
    download.py
    catalog.py
    clients/
      openalex.py
      crossref.py
      unpaywall.py
    test_literature.py
  langchain_agentic_pipeline.py  # wire literature step
```

---

## §1 — Components

| Module | Responsibility |
|---|---|
| `clients/openalex.py` | Search works by query + year bounds; return normalized records |
| `clients/crossref.py` | Optional DOI metadata fill (title/year/type) |
| `clients/unpaywall.py` | Given DOI + email → best OA PDF URL or None |
| `filters.py` | Keep research journal articles; drop review/book/editorial/conference/preprint |
| `dedupe.py` | Unique by normalized DOI |
| `download.py` | Stream PDF to `pdfs/`; skip if file exists; polite rate limit |
| `catalog.py` | Write catalog + paywalled queue under `output/literature/` |
| `literature_search_agent.py` | LangChain `@tool` orchestrating the pipeline |

### Tool contract

```text
literature_search_agent_tool(
  preset_id: str | None = "default",
  max_results: int = 50,
  year_from: int | None = None,
  year_to: int | None = None,
  download_pdfs: bool = True,
) -> JSON str
```

Return JSON keys: `n_found`, `n_kept`, `n_oa_downloaded`, `n_paywalled`, `catalog_path`, `paywalled_path`, `pdf_dir`.

---

## §2 — Presets, filters, outputs

### Presets (`query_presets.yaml`)

Each entry:

```yaml
- id: edible_starch_mechanical
  query: 'edible film starch chitosan mechanical properties'
  year_from: 2015
  year_to: null
  max_results: 50
```

Include a small set of biopackaging-focused presets (starch/chitosan edible films, WVP/WVTR barrier, plasticizer effects). First preset or `id: default` is the tool default.

### Document-type filter (strict)

**Keep:** OpenAlex/Crossref types equivalent to research `journal-article` / `article`.

**Exclude:** `review`, `book-chapter`, `book`, `editorial`, `letter`, `conference`, `proceedings`, `preprint`, `erratum`, `retraction`.

If type is missing/ambiguous: prefer exclude (fail closed on type).

### Outputs

| Path | Content |
|---|---|
| `output/literature/catalog.csv` | Flattened catalog rows |
| `output/literature/catalog.jsonl` | One JSON object per kept paper |
| `output/literature/paywalled_queue.jsonl` | Papers without OA PDF |
| `pdfs/` | Downloaded OA PDFs; filename derived from DOI (filesystem-safe) |

Catalog fields (minimum): `title`, `authors`, `year`, `doi`, `venue`, `abstract`, `source` (`openalex`), `oa_status`, `pdf_path`, `preset_id`, `doc_type`.

### Operational rules

- Deduplicate by DOI (case-insensitive; strip `https://doi.org/` prefix).
- Do not re-download if target PDF already exists.
- Rate-limit HTTP clients; retry transient 429/5xx with backoff.
- Never invent DOI, page, or OA status.

---

## §3 — Pipeline integration & config

### Orchestrator

Update `langchain_agentic_pipeline.py` order:

1. Literature search (unless `--skip-literature`)
2. Extraction
3. Prediction
4. XAI

CLI flags:

- `--skip-literature` — skip acquisition
- `--literature-only` — run literature tool then exit
- `--preset <id>` — select preset

### Environment

| Variable | Purpose |
|---|---|
| `UNPAYWALL_EMAIL` | Required for Unpaywall polite pool |
| `OPENALEX_MAILTO` | Optional mailto for OpenAlex courtesy |

Reuse existing `_safe_load_dotenv` / `shared.agentic_config` loading patterns.

### Error handling

- Per-paper fail-open: log warning, continue batch.
- Missing `UNPAYWALL_EMAIL`: search+catalog still work; PDF download disabled with clear error/warning.
- Network failures: retry then skip that item.

### Testing

Unit tests with mocked HTTP responses:

1. Filter drops reviews / book chapters
2. DOI dedupe keeps one record
3. OA path writes `pdf_path` and file bytes (temp dir)
4. Non-OA path appends paywalled queue only
5. Preset YAML loads by id

No live network required in CI/unit tests.

---

## Integration with extraction

Downloaded PDFs land in the same `pdfs/` folder that `agentfusion.run_single_model()` already scans (`*.pdf` top-level). No change required to extraction for v1 beyond optional pipeline ordering.

---

## Out of scope / later

- Scopus / SerpAPI Google Scholar adapters behind feature flags
- Human review UI for paywalled queue
- Automatic institutional proxy authentication
- Semantic Scholar as secondary search source

---

## Addendum 2026-07-28 — Free / OA-only catalog

**Status:** Approved  
**Mode:** Option 3 (OpenAlex OA filter + catalog only successful PDF downloads)

### Behavior

1. OpenAlex requests always include `filter=is_oa:true` (plus year filters when set).
2. `catalog.csv` / `catalog.jsonl` contain **only** papers whose PDF was written under `pdfs/`.
3. Missing Unpaywall URL, download 403/timeout, or missing `UNPAYWALL_EMAIL`: **skip** — not written to catalog; no paywalled queue append for these skips.
4. Tool summary adds `n_skipped`; `n_paywalled` remains as an alias of `n_skipped` for compatibility.

### Rationale

Operators want free full text only. Marking a paper OA in OpenAlex is necessary but not sufficient (publisher 403s); successful download is the source of truth for the catalog.

---

## Addendum 2026-07-28 — Elsevier API fallback

**Status:** Approved

When Unpaywall PDF URLs fail (or are absent) and `ELSEVIER_API_KEY` is set, for likely Elsevier DOIs (`10.1016/`, `10.1006/`) call:

`GET https://api.elsevier.com/content/article/doi/{doi}` with `Accept: application/pdf` and `X-ELS-APIKey`.

Optional `ELSEVIER_INSTTOKEN` for institutional entitlement. Response must pass `%PDF` magic check. Catalog field `pdf_source` = `elsevier` when used. Entitlement-limited: not a paywall bypass.

---

## Addendum 2026-07-29 — 100 new papers + seen DOI memory

**Status:** Approved

1. Default `max_results` is **100** (presets + pipeline `--literature-max-results`).
2. Persist `output/literature/seen_dois.json`. Each run considers only DOIs **not** already seen; processed DOIs (downloaded or skipped) are added to the set.
3. OpenAlex paginates and skips `exclude_dois` until enough new candidates are collected.
4. CLI `--reset-literature-seen` clears the memory to allow repeating earlier papers.

---

## Addendum 2026-07-29 — Semantic Scholar API key

**Status:** Approved

- Env: `SEMANTIC_SCHOLAR_API_KEY` sent as `x-api-key`.
- Client throttles to ~1 req/s (approved key limit).
- Fallback order: Unpaywall → **Semantic Scholar** → Elsevier → PMC.
- Still only catalogs successful `%PDF` downloads.

---

## Addendum 2026-07-29 — SerpAPI Google Scholar fusion (Elsevier off)

**Status:** Approved

- `SERPAPI_API_KEY` + package `google-search-results` (`GoogleScholarSearch`).
- Discovery = **OpenAlex ∪ Google Scholar**; merge on DOI; Scholar `resources` PDF links tried first.
- Preset field `scholar_query` (default preset uses `biopackaging AND Formulations`).
- **Elsevier fallback removed** from the download chain (client file may remain unused).
- Order: Scholar PDF → Unpaywall → Semantic Scholar → PMC.

---

## Addendum 2026-07-29 — Playwright browser fallback + optional LLM review filter

**Status:** Approved

1. **Playwright** (`literature/clients/browser_download.py`): after Unpaywall/S2/PMC fail, retry up to 2 `failed_urls` with a shared Chromium instance (`USE_BROWSER_FALLBACK=1` by default). Validates `%PDF`. Counter: `n_browser_downloaded`.
2. **Optional LLM review filter** (`USE_LLM_REVIEW_FILTER=1`): only for rows without `doc_type` (ambiguous Scholar). Default off.
3. Install: `pip install playwright && playwright install chromium`.
