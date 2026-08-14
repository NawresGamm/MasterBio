# Figure OCR Extraction Design — Values Only Present in Figures

**Date:** 2026-07-29  
**Status:** Approved (brainstorming)  
**Approach:** Hybrid figure pipeline — candidate OCR into fusion context, Vision LLM gap-fill (Approach 1)

## Goals

1. Recover measurable property values that appear **only in figures/images** (e.g. DPPH bar labels), not in tables or body text.
2. Reuse the existing **RapidOCR / Docling** stack (`extraction/ocr_config.py`) for V1 text-in-figure OCR.
3. Use a **hybrid** trigger: light OCR on caption/keyword **candidates**, then deeper **gap-fill** (including Vision) when properties remain null after tables + text.
4. Fall back to a **Vision LLM** when OCR is poor or gaps remain.
5. Preserve provenance: `value_source="figure"`, `source_table_or_figure` (e.g. `Fig. 3`), `source_page`.
6. Never overwrite non-null table or text values.

## Non-goals (V1)

- Geometric bar/curve height estimation without readable numeric labels (**deferred to V2**)
- Full table reconstruction from heatmaps or complex multi-panel layouts
- Replacing Docling table extraction
- Always running Vision on every figure (cost control)

## Decisions locked

| Topic | Choice |
|---|---|
| Capability roadmap | V1 = OCR text in figures (+ Vision on visible labels); V2 = intelligent graph reading |
| When to run | Hybrid: candidates by caption/keywords → deeper gap-fill if nulls remain |
| Read engine | OCR first (RapidOCR), Vision LLM as fallback |
| Property scope | All schema properties still null after tables + text |
| Architecture | Approach 1: inject `FIGURE_OCR_CONTEXT` (+ optional `FIGURE_VISION_HINTS`) into existing fusion |
| Priority | `TABLE_DATA` > `TEXT_CONTEXT` > figure OCR > figure Vision |
| Default flags | `BIOPACK_FIGURE_OCR=1`, `BIOPACK_FIGURE_VISION=1`, `BIOPACK_FIGURE_VISION_MAX=3` |

---

## Architecture

```
PDF
 ├─ tables (Docling)     → TABLE_DATA
 ├─ text RAG             → TEXT_CONTEXT
 └─ figures (new)
      ├─ harvest images + captions (PyMuPDF; optional Docling PictureItem)
      ├─ filter candidates (caption / keyword match)
      ├─ RapidOCR → FIGURE_OCR_CONTEXT
      └─ if gaps remain → Vision LLM (≤ N images) → FIGURE_VISION_HINTS
            ↓
      Fusion agent
            ↓
      records with value_source=figure + provenance
            ↓
      data_quality / export
```

### New modules

**`extraction/figure_extractor.py`**
- Harvest embedded images + nearby captions (`Fig.` / `Figure`)
- Metadata: `page`, `fig_id`, `caption`, temp image path
- Candidate filter via configurable keyword list
- RapidOCR pass; discard empty / low-score text
- Build bounded `FIGURE_OCR_CONTEXT` string (char budget, e.g. 4–6k)

**`extraction/figure_vision.py`**
- Select up to `BIOPACK_FIGURE_VISION_MAX` priority images (keyword match × remaining null properties)
- Call multimodal NVIDIA model with figure image(s) + gap property list
- Return partial JSON hints: `{formulation_hint, property, value, unit, fig_id, page}`
- Only fill nulls downstream; prefer `validation_status` of `medium` or `low` for figure-only fills

### Fusion changes (`extraction/agentfusion.py`)

- Extend user prompt template with optional blocks:
  - `FIGURE_OCR_CONTEXT`
  - `FIGURE_VISION_HINTS` (when present)
- System/user rules:
  - Prefer table/text over figure
  - Set `value_source="figure"` and figure provenance when using figure evidence
  - V1: do not invent values from bar heights without a readable number
- Wire figure harvest/OCR before (or as input to) the fusion call; Vision gap-fill after detecting remaining nulls (post first pass or after table+text compaction)

---

## Candidate keywords (initial)

Configurable regex/list covering at least:

`DPPH`, `ABTS`, `FRAP`, `TPC`, `TFC`, `antioxidant`, `antimicrobial`,  
`WVP`, `WVTR`, `OTR`, `OP`, `oxygen`, `water vapor`,  
`tensile`, `EAB`, `elongation`, `Young`,  
`solubility`, `contact angle`, `opacity`, `biodegrad`, `moisture`, `transmittance`

Caption match **or** light OCR snippet match qualifies a figure as a candidate.

---

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `BIOPACK_FIGURE_OCR` | `1` | Enable figure harvest + OCR context |
| `BIOPACK_FIGURE_VISION` | `1` | Enable Vision gap-fill |
| `BIOPACK_FIGURE_VISION_MAX` | `3` | Max images sent to Vision per PDF |
| Existing OCR vars | — | `BIOPACK_OCR_*` from `ocr_config.py` reused |

---

## Data quality / provenance

- Formulation-level and/or per-property: `source_page`, `source_table_or_figure`, `value_source`
- Figure-only fills should typically use `validation_status` ∈ {`medium`, `low`} unless corroborating text exists
- Existing `data_quality.enrich_record` remains the post-fusion enrichment path

---

## Testing

Unit tests (no full PDF required for core logic):

1. Keyword filter keeps DPPH caption, drops unrelated photo
2. Context builder respects char budget and includes `Fig. N` + page
3. Merge policy: non-null table value not overwritten by figure hint
4. Vision disabled → OCR context still injected when flag on
5. Empty OCR → figure skipped (no noise in prompt)

Optional later: one golden PDF fixture with a labeled bar chart.

---

## Success criteria (V1)

- Properties present only as annotated figure text (e.g. DPPH %) are recovered with `value_source=figure`
- Table/text values remain authoritative
- Pipeline remains usable with Vision off (OCR-only mode)
- No bar-height guessing in V1

## V2 (deferred)

- Estimate numeric values from bar/curve geometry when labels are absent
- Stronger multi-panel / axis-scale calibration
- Optional dedicated graph-understanding model
