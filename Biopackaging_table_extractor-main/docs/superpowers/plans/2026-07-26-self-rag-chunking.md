# Self-RAG Chunking Critic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Per PDF, run one LLM chunking critic on child chunk size/overlap and re-index at most once when the score is low.

**Architecture:** Pure helpers live in `extraction/self_rag.py` (clamp + parse + prompt). `agentfusion.py` passes explicit `chunk_size`/`overlap` into `extract_and_chunk`, calls the critic after the first index, and optionally rebuilds Chroma once. No relevance/reliability critics.

**Tech Stack:** Python 3, existing NVIDIA `call_llm_agent` / `parse_json_response` in `agentfusion.py`, pytest for pure helpers.

## Global Constraints

- Scope: chunking Self-RAG only (no relevance/reliability critics, no `rejected_self_rag_*.jsonl`)
- Granularity: per PDF (params not shared across corpus)
- Re-index: at most once per PDF when `chunking_score < 0.6` and `reindex=true`
- Bounds: `chunk_size` ∈ [400, 1500], `overlap` ∈ [50, 400], `overlap < chunk_size / 2`
- Fail-open: critic timeout / bad JSON → keep default chunking
- CLI: `--self-rag` default ON, `--no-self-rag` disables
- Paths under project root: `Biopackaging_table_extractor-main/extraction/`

## File map

| File | Responsibility |
|---|---|
| Create: `extraction/self_rag.py` | Prompt, clamp, parse critic JSON, thin `evaluate_chunking` wrapper |
| Create: `extraction/test_self_rag.py` | Unit tests for clamp + parse (no NVIDIA) |
| Modify: `extraction/agentfusion.py` | Parameterize `extract_and_chunk`, hook in `process_pdf`, CLI flags |

---

### Task 1: Pure Self-RAG helpers + tests

**Files:**
- Create: `Biopackaging_table_extractor-main/extraction/self_rag.py`
- Create: `Biopackaging_table_extractor-main/extraction/test_self_rag.py`

**Interfaces:**
- Produces:
  - `clamp_chunk_params(chunk_size: int, overlap: int) -> tuple[int, int]`
  - `parse_chunking_critic_result(raw_obj: dict) -> dict` with keys `chunking_score`, `issues`, `suggested_chunk_size`, `suggested_overlap`, `reindex`
  - `should_reindex(result: dict, threshold: float = 0.6) -> bool`
  - `CHUNKING_CRITIC_SYSTEM: str`
  - `build_chunking_critic_prompt(stats: dict) -> str`

- [ ] **Step 1: Write failing tests**

Create `extraction/test_self_rag.py`:

```python
from self_rag import clamp_chunk_params, parse_chunking_critic_result, should_reindex


def test_clamp_chunk_params_bounds():
    assert clamp_chunk_params(100, 10) == (400, 50)
    assert clamp_chunk_params(5000, 900) == (1500, 400)
    size, ov = clamp_chunk_params(800, 500)
    assert size == 800
    assert ov < size / 2
    assert ov <= 400


def test_parse_chunking_critic_result_normalizes():
    raw = {
        "chunking_score": "0.4",
        "issues": ["too_large"],
        "suggested_chunk_size": 600,
        "suggested_overlap": 120,
        "reindex": True,
    }
    out = parse_chunking_critic_result(raw)
    assert out["chunking_score"] == 0.4
    assert out["suggested_chunk_size"] == 600
    assert out["suggested_overlap"] == 120
    assert out["reindex"] is True
    assert out["issues"] == ["too_large"]


def test_should_reindex_threshold():
    assert should_reindex({"chunking_score": 0.5, "reindex": True}) is True
    assert should_reindex({"chunking_score": 0.7, "reindex": True}) is False
    assert should_reindex({"chunking_score": 0.2, "reindex": False}) is False
```

- [ ] **Step 2: Run tests — expect FAIL**

```powershell
cd Biopackaging_table_extractor-main\extraction
..\..\venv\Scripts\python.exe -m pytest test_self_rag.py -v
```

Expected: `ModuleNotFoundError: No module named 'self_rag'` (or import errors).

- [ ] **Step 3: Implement `self_rag.py`**

```python
"""Self-RAG chunking critic helpers (per-PDF chunk_size / overlap only)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

CHUNK_SIZE_MIN = 400
CHUNK_SIZE_MAX = 1500
OVERLAP_MIN = 50
OVERLAP_MAX = 400
DEFAULT_REINDEX_THRESHOLD = 0.6

CHUNKING_CRITIC_SYSTEM = """
You evaluate text chunking quality for scientific PDF RAG (bioplastic papers).

Given current chunk_size, overlap, page count, mean chunk length, and sample child chunks,
decide if the split is adequate for retrieving formulation / methods / properties context.

Return ONLY valid JSON:
{
  "chunking_score": 0.0-1.0,
  "issues": ["too_large"|"too_small"|"weak_overlap"|"noisy_boundaries"],
  "suggested_chunk_size": <int>,
  "suggested_overlap": <int>,
  "reindex": true|false
}
Rules:
- reindex=true only if chunking clearly hurts retrieval (score < 0.6).
- suggested_chunk_size in [400, 1500], suggested_overlap in [50, 400],
  and overlap < chunk_size/2.
- Prefer modest changes over extreme sizes.
No markdown, no explanation.
"""


def clamp_chunk_params(chunk_size: int, overlap: int) -> Tuple[int, int]:
    size = int(chunk_size)
    ov = int(overlap)
    size = max(CHUNK_SIZE_MIN, min(CHUNK_SIZE_MAX, size))
    ov = max(OVERLAP_MIN, min(OVERLAP_MAX, ov))
    max_ov = max(OVERLAP_MIN, size // 2 - 1)
    if ov >= size / 2:
        ov = max(OVERLAP_MIN, min(ov, max_ov))
    return size, ov


def parse_chunking_critic_result(raw_obj: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(raw_obj, dict):
        raw_obj = {}
    try:
        score = float(raw_obj.get("chunking_score", 1.0))
    except (TypeError, ValueError):
        score = 1.0
    score = max(0.0, min(1.0, score))

    issues = raw_obj.get("issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]

    try:
        sug_size = int(raw_obj.get("suggested_chunk_size", 800))
    except (TypeError, ValueError):
        sug_size = 800
    try:
        sug_ov = int(raw_obj.get("suggested_overlap", 150))
    except (TypeError, ValueError):
        sug_ov = 150
    sug_size, sug_ov = clamp_chunk_params(sug_size, sug_ov)

    reindex = bool(raw_obj.get("reindex", False))
    return {
        "chunking_score": score,
        "issues": [str(x) for x in issues],
        "suggested_chunk_size": sug_size,
        "suggested_overlap": sug_ov,
        "reindex": reindex,
    }


def should_reindex(result: Dict[str, Any], threshold: float = DEFAULT_REINDEX_THRESHOLD) -> bool:
    return bool(result.get("reindex")) and float(result.get("chunking_score", 1.0)) < threshold


def build_chunking_critic_prompt(stats: Dict[str, Any]) -> str:
    samples: List[str] = stats.get("sample_chunks") or []
    sample_block = "\n---\n".join(samples[:5]) if samples else "(none)"
    return (
        "Evaluate chunking for this scientific PDF.\n\n"
        f"page_count: {stats.get('page_count')}\n"
        f"chunk_size: {stats.get('chunk_size')}\n"
        f"overlap: {stats.get('overlap')}\n"
        f"n_children: {stats.get('n_children')}\n"
        f"n_parents: {stats.get('n_parents')}\n"
        f"mean_child_len: {stats.get('mean_child_len')}\n\n"
        f"SAMPLE CHILD CHUNKS:\n{sample_block}\n\n"
        "Return ONLY JSON."
    )
```

- [ ] **Step 4: Run tests — expect PASS**

```powershell
cd Biopackaging_table_extractor-main\extraction
..\..\venv\Scripts\python.exe -m pytest test_self_rag.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add Biopackaging_table_extractor-main/extraction/self_rag.py Biopackaging_table_extractor-main/extraction/test_self_rag.py
git commit -m "Add Self-RAG chunking critic helpers and unit tests."
```

---

### Task 2: Parameterize `extract_and_chunk` + wire critic in `process_pdf`

**Files:**
- Modify: `Biopackaging_table_extractor-main/extraction/agentfusion.py`

**Interfaces:**
- Consumes: `clamp_chunk_params`, `parse_chunking_critic_result`, `should_reindex`, `CHUNKING_CRITIC_SYSTEM`, `build_chunking_critic_prompt` from `self_rag`
- Produces:
  - `extract_and_chunk(pdf_path, chunk_size=None, overlap=None) -> (children, parents)`
  - `maybe_rechunk_with_self_rag(pdf_path, chunks, parents, model, enabled=True) -> (chunks, parents, meta)`
  - `process_pdf(..., self_rag: bool = True)`
  - CLI `--self-rag` / `--no-self-rag`

- [ ] **Step 1: Import helpers near other extraction imports**

After `from table_extractor import TableExtractor` (or similar local imports), add:

```python
from self_rag import (
    CHUNKING_CRITIC_SYSTEM,
    build_chunking_critic_prompt,
    clamp_chunk_params,
    parse_chunking_critic_result,
    should_reindex,
)
```

- [ ] **Step 2: Change `extract_and_chunk` signature to accept sizes**

Replace the function head and child-split loop to use local variables:

```python
def extract_and_chunk(pdf_path, chunk_size=None, overlap=None):
    """
    Parent Document Retriever indexing.
    Optional chunk_size / overlap override module defaults (Self-RAG re-index).
    """
    chunk_size = int(chunk_size) if chunk_size is not None else CHUNK_SIZE
    overlap = int(overlap) if overlap is not None else CHUNK_OVERLAP
    chunk_size, overlap = clamp_chunk_params(chunk_size, overlap)

    doc = fitz.open(pdf_path)
    children = []
    parents = {}
    child_id = 0
    parent_id_n = 0

    for page_num, page in enumerate(doc):
        text = page.get_text() or ""
        if len(text.strip()) < 50:
            continue

        p_start = 0
        while p_start < len(text):
            parent_text = text[p_start:p_start + PARENT_SIZE]
            if len(parent_text.strip()) < 80:
                break
            parent_id = f"parent_{page_num + 1}_{parent_id_n}"
            parents[parent:parent_id] = {  # NOTE: implementer must write parents[parent_id]
                "text": parent_text,
                "page": page_num + 1,
            }
            parent_id_n += 1

            c_start = 0
            while c_start < len(parent_text):
                child_text = parent_text[c_start:c_start + chunk_size]
                if len(child_text.strip()) > 40:
                    children.append({
                        "id": f"chunk_{child_id}",
                        "text": child_text,
                        "page": page_num + 1,
                        "parent_id": parent_id,
                    })
                    child_id += 1
                c_start += max(1, chunk_size - overlap)
                if c_start >= len(parent_text):
                    break

            p_start += max(1, PARENT_SIZE - PARENT_OVERLAP)
            if p_start >= len(text):
                break

    doc.close()
    return children, parents
```

**Important for implementer:** use `parents[parent_id] = {...}` (the typo `parents[parent:parent_id]` above is documentation noise — write the correct dict key).

- [ ] **Step 3: Add `maybe_rechunk_with_self_rag` before `process_pdf`**

```python
def _chunking_stats(pdf_path, chunks, parents, chunk_size, overlap):
    lengths = [len(c.get("text") or "") for c in chunks] or [0]
    samples = []
    step = max(1, len(chunks) // 5) if chunks else 1
    for c in chunks[::step][:5]:
        t = (c.get("text") or "").replace("\n", " ")
        samples.append(t[:350])
    try:
        page_count = fitz.open(pdf_path).page_count
    except Exception:
        page_count = None
    return {
        "page_count": page_count,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "n_children": len(chunks),
        "n_parents": len(parents),
        "mean_child_len": round(sum(lengths) / max(1, len(lengths)), 1),
        "sample_chunks": samples,
    }


def maybe_rechunk_with_self_rag(pdf_path, chunks, parents, model, enabled=True,
                                chunk_size=None, overlap=None):
    """
    One LLM critic on chunking. At most one re-index with suggested params.
    Returns (chunks, parents, meta_dict).
    """
    chunk_size = int(chunk_size) if chunk_size is not None else CHUNK_SIZE
    overlap = int(overlap) if overlap is not None else CHUNK_OVERLAP
    chunk_size, overlap = clamp_chunk_params(chunk_size, overlap)
    meta = {
        "self_rag_chunking_score": None,
        "chunk_size_used": chunk_size,
        "overlap_used": overlap,
        "self_rag_reindexed": False,
    }
    if not enabled:
        return chunks, parents, meta

    stats = _chunking_stats(pdf_path, chunks, parents, chunk_size, overlap)
    try:
        raw = call_llm_agent(
            CHUNKING_CRITIC_SYSTEM,
            build_chunking_critic_prompt(stats),
            model,
        )
        parsed = parse_json_response(raw)
        obj = parsed[0] if isinstance(parsed, list) else parsed
        result = parse_chunking_critic_result(obj)
    except Exception as e:
        print(f"  [WARN] Self-RAG chunking critic ignore ({e}) — keep defaults")
        return chunks, parents, meta

    meta["self_rag_chunking_score"] = result["chunking_score"]
    print(
        f"  → Self-RAG chunking : score={result['chunking_score']:.2f} "
        f"issues={result['issues']} reindex={result['reindex']}"
    )

    if not should_reindex(result):
        return chunks, parents, meta

    new_size = result["suggested_chunk_size"]
    new_ov = result["suggested_overlap"]
    if (new_size, new_ov) == (chunk_size, overlap):
        print("  → Self-RAG : params inchanges — pas de re-index")
        return chunks, parents, meta

    print(f"  → Self-RAG re-index : chunk_size={new_size}, overlap={new_ov}")
    chunks, parents = extract_and_chunk(pdf_path, chunk_size=new_size, overlap=new_ov)
    meta["chunk_size_used"] = new_size
    meta["overlap_used"] = new_ov
    meta["self_rag_reindexed"] = True
    return chunks, parents, meta
```

- [ ] **Step 4: Hook inside `process_pdf` (non-cache branch)**

Change signature to `def process_pdf(pdf_path, article_id, model, collection_cache=None, self_rag=True):`

Replace the else-branch that builds the index with:

```python
    else:
        chunks, parents = extract_and_chunk(pdf_path)
        print(
            f"  → Parent Document index : {len(parents)} parent(s), "
            f"{len(chunks)} child chunk(s)"
        )
        chunks, parents, rag_meta = maybe_rechunk_with_self_rag(
            pdf_path, chunks, parents, model, enabled=self_rag
        )
        if rag_meta.get("self_rag_reindexed"):
            print(
                f"  → Parent Document re-index : {len(parents)} parent(s), "
                f"{len(chunks)} child chunk(s) "
                f"(size={rag_meta['chunk_size_used']}, "
                f"overlap={rag_meta['overlap_used']})"
            )
        collection = build_vector_store(chunks, article_id, parents=parents)
        print(f"  → ChromaDB : {collection.count()} vecteurs (children)")
        if collection_cache is not None:
            collection_cache[article_id] = {
                "collection": collection,
                "parents": parents,
                "self_rag": rag_meta,
            }
```

Also update `run_single_model` / call sites of `process_pdf` to pass `self_rag=...`.

Find `recs = process_pdf(str(pdf), article_id, model, collection_cache)` and pass the flag from `run_single_model(model, resume=..., self_rag=True)`.

- [ ] **Step 5: CLI flags**

In `if __name__ == "__main__":`:

```python
    parser.add_argument("--self-rag", dest="self_rag", action="store_true", default=True,
                        help="Enable per-PDF Self-RAG chunking critic (default ON).")
    parser.add_argument("--no-self-rag", dest="self_rag", action="store_false",
                        help="Disable Self-RAG chunking critic; use default CHUNK_SIZE/OVERLAP.")
```

Pass `self_rag=args.self_rag` into `run_single_model`.

Update `run_single_model` signature:

```python
def run_single_model(model, resume=True, self_rag=True):
```

and the `process_pdf(..., self_rag=self_rag)` call.

- [ ] **Step 6: Smoke-check imports**

```powershell
cd Biopackaging_table_extractor-main\extraction
..\..\venv\Scripts\python.exe -c "from self_rag import should_reindex; from agentfusion import extract_and_chunk, maybe_rechunk_with_self_rag; print('ok')"
```

Expected: `ok` (may load embedding weights — wait for finish).

- [ ] **Step 7: Re-run unit tests**

```powershell
..\..\venv\Scripts\python.exe -m pytest test_self_rag.py -v
```

Expected: 3 passed.

- [ ] **Step 8: Commit**

```powershell
git add Biopackaging_table_extractor-main/extraction/agentfusion.py Biopackaging_table_extractor-main/extraction/self_rag.py Biopackaging_table_extractor-main/extraction/test_self_rag.py
git commit -m "Wire per-PDF Self-RAG chunking critic into agentfusion."
```

---

### Task 3: Manual verification notes (no code)

**Files:** none

- [ ] **Step 1: Document run command in console when testing**

```powershell
cd Biopackaging_table_extractor-main\extraction
..\..\venv\Scripts\python.exe agentfusion.py --model llama-70b --fresh
```

Look for: `Self-RAG chunking : score=...` and optionally `Self-RAG re-index`.

```powershell
..\..\venv\Scripts\python.exe agentfusion.py --model llama-70b --fresh --no-self-rag
```

Look for: no Self-RAG lines; default index only.

- [ ] **Step 2: Confirm non-goals**

No new relevance/reliability critics; no `rejected_self_rag_*.jsonl`.

---

## Spec coverage check

| Spec requirement | Task |
|---|---|
| Per-PDF chunking critic | Task 2 |
| One re-index if score &lt; 0.6 and reindex | Task 1 `should_reindex` + Task 2 hook |
| Bounds clamp | Task 1 |
| Fail-open on critic error | Task 2 `maybe_rechunk_with_self_rag` |
| `--self-rag` / `--no-self-rag` | Task 2 |
| No relevance/reliability | Global constraint / Task 3 |
| Optional meta score/size/overlap | Task 2 `rag_meta` in cache |

## Placeholder / consistency review

- Fixed: `extract_and_chunk` uses local `chunk_size`/`overlap` consistently.
- Fixed: `should_reindex` threshold default `0.6` matches spec.
- Note: plan snippet had a typo `parents[parent:parent_id]` — implementer must use `parents[parent_id]`.
