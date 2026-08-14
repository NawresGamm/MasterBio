# Figure OCR Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recover property values only present in PDF figures via RapidOCR + Vision gap-fill, injected into fusion.

**Architecture:** Hybrid pipeline — harvest figures (PyMuPDF), keyword candidates, RapidOCR → `FIGURE_OCR_CONTEXT`; if gaps remain, Vision LLM ≤ N images → `FIGURE_VISION_HINTS`; fusion prefers TABLE > TEXT > FIGURE.

**Tech Stack:** PyMuPDF (fitz), RapidOCR/onnxruntime (existing), Pillow, NVIDIA multimodal API, pytest

## Global Constraints

- Priority: TABLE_DATA > TEXT_CONTEXT > figure OCR > figure Vision
- Never overwrite non-null table/text values
- V1: no bar-height guessing without readable numbers
- Env defaults: `BIOPACK_FIGURE_OCR=1`, `BIOPACK_FIGURE_VISION=1`, `BIOPACK_FIGURE_VISION_MAX=3`
- Provenance: `value_source=figure`, `source_table_or_figure`, `source_page`

## File map

| File | Role |
|---|---|
| `extraction/figure_extractor.py` | Harvest, filter, OCR, context builder |
| `extraction/figure_vision.py` | Vision gap-fill + merge-nulls helper |
| `extraction/test_figure_extraction.py` | Unit tests |
| `extraction/agentfusion.py` | Wire into `extract_with_fusion` / prompt |

---

### Task 1: Figure extractor (TDD)

- [x] Write failing tests: keyword filter, context budget, empty OCR skip
- [x] Implement `figure_extractor.py` until green

### Task 2: Vision + merge policy (TDD)

- [x] Write failing tests: no overwrite of non-null; vision-off still allows OCR path
- [x] Implement `figure_vision.py` (merge helpers + optional Vision call stub-friendly)

### Task 3: Wire fusion

- [x] Extend `USER_PROMPT_TEMPLATE` with figure blocks + rules
- [x] Call extractor in `extract_with_fusion` / `process_pdf`
- [x] Run unit tests
