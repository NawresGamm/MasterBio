# Self-RAG Design — Chunking Parameters Only

**Date:** 2026-07-26  
**Status:** Approved scope (narrowed)  
**Scope:** Per-PDF Self-RAG critic for chunk size / overlap only.

## Goals

1. For **each PDF**, evaluate whether the current chunking (`CHUNK_SIZE`, `CHUNK_OVERLAP`, and related parent window settings if exposed) is adequate.
2. If the critic score is low, **re-index that PDF once** with suggested parameters.
3. Keep the rest of the fusion pipeline unchanged (Coverage Agent, retrieve, extract, Validation Agent, dataset write).

## Non-goals (explicitly out of scope)

- Relevance critic on retrieved parents
- Reliability / groundedness critic on extracted formulations
- `rejected_self_rag_*.jsonl` reliability gate
- Global calibration across the corpus (params are **not** shared between PDFs)
- Multi-config search loops (no 2–3 config bake-off)

## Decision summary

| Topic | Choice |
|---|---|
| Scope | Chunking Self-RAG only |
| Granularity | **Per PDF** |
| Action on poor score | Diagnose + **one** automatic re-index |
| Other Self-RAG critics | **Removed** from this design |

## Architecture

```
For each PDF:
  extract_and_chunk(default CHUNK_SIZE / OVERLAP)
       ↓
  Chunking Critic (1 short LLM call)
       └─ if chunking_score < 0.6 and reindex=true
          → extract_and_chunk(suggested) + rebuild Chroma ONCE
       ↓
  existing pipeline unchanged:
  adaptive_retrieve → merge → extract → validation → CSV
```

## Component: Chunking Critic

**Function:** `call_chunking_critic(...)` (in `extraction/self_rag.py` or `agentfusion.py`)

**Input:** page count, current `chunk_size` / `overlap`, mean child length, 3–5 short sample chunks from this PDF.

**Output JSON:**
```json
{
  "chunking_score": 0.0,
  "issues": ["too_large", "weak_overlap"],
  "suggested_chunk_size": 600,
  "suggested_overlap": 120,
  "reindex": true
}
```

**Action:** If `reindex` is true and `chunking_score < 0.6`, rebuild children/parents + Chroma **once** for this PDF with suggested params.

**Bounds:**
- `chunk_size` ∈ [400, 1500]
- `overlap` ∈ [50, 400]
- `overlap < chunk_size / 2`

## Metadata (optional, accepted runs)

- `self_rag_chunking_score`
- `chunk_size_used`
- `overlap_used`

(Stored on article progress / logs; not a per-formulation reliability gate.)

## CLI

- `--self-rag` (default **ON**) — enable chunking critic
- `--no-self-rag` — skip critic; always use default `CHUNK_SIZE` / `OVERLAP`

## Error handling

- Critic timeout / invalid JSON → warning + keep default chunking (fail-open).
- Re-index at most **once** per PDF.
- Suggested params always clamped to bounds above.

## Files to change

- `extraction/agentfusion.py` — hook after first `extract_and_chunk` / before retrieve
- Optional: `extraction/self_rag.py` — prompt + `call_chunking_critic` + clamp helpers

## Test plan

1. Run one PDF with `--self-rag`: log score + whether re-index happened.
2. Confirm at most one re-index.
3. `--no-self-rag` uses defaults only.
4. Confirm no relevance/reliability critics and no `rejected_self_rag_*.jsonl`.
