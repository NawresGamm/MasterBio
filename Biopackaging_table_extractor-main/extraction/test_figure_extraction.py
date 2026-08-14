"""Unit tests for figure OCR extraction (TDD)."""

from __future__ import annotations

import os

import pytest

from figure_extractor import (
    FIGURE_KEYWORDS_RE,
    build_figure_ocr_context,
    figure_ocr_enabled,
    is_figure_candidate,
)
from figure_vision import apply_figure_hints, figure_vision_enabled, select_priority_figures


def test_keyword_filter_keeps_dpph_caption():
    assert is_figure_candidate("Fig. 3. DPPH radical scavenging of films")
    assert is_figure_candidate("Antioxidant activity ABTS assay")


def test_keyword_filter_drops_unrelated_photo():
    assert not is_figure_candidate("Fig. 1. Schematic of the casting process setup")
    assert not is_figure_candidate("Photograph of laboratory equipment")


def test_keyword_filter_matches_ocr_snippet():
    assert is_figure_candidate("Fig. 2", ocr_text="DPPH 45% F1 62% F2")


def test_build_context_includes_fig_and_page_respects_budget():
    figures = [
        {
            "fig_id": "Fig. 3",
            "page": 7,
            "caption": "DPPH scavenging",
            "ocr_text": "F1 45.2% F2 62.1%",
        },
        {
            "fig_id": "Fig. 4",
            "page": 8,
            "caption": "WVP of films",
            "ocr_text": "x" * 5000,
        },
    ]
    ctx = build_figure_ocr_context(figures, max_chars=800)
    assert "Fig. 3" in ctx
    assert "page 7" in ctx.lower() or "page=7" in ctx.lower() or "p.7" in ctx.lower() or "Page 7" in ctx
    assert len(ctx) <= 800
    # First figure should appear; second may be truncated/skipped by budget
    assert "45.2" in ctx


def test_empty_ocr_skipped_in_context():
    figures = [
        {"fig_id": "Fig. 1", "page": 2, "caption": "DPPH", "ocr_text": ""},
        {"fig_id": "Fig. 2", "page": 3, "caption": "DPPH bars", "ocr_text": "   "},
    ]
    ctx = build_figure_ocr_context(figures, max_chars=2000)
    assert ctx.strip() == "" or "Fig." not in ctx


def test_figure_ocr_enabled_default_on(monkeypatch):
    monkeypatch.delenv("BIOPACK_FIGURE_OCR", raising=False)
    assert figure_ocr_enabled() is True
    monkeypatch.setenv("BIOPACK_FIGURE_OCR", "0")
    assert figure_ocr_enabled() is False


def test_apply_figure_hints_does_not_overwrite_non_null():
    records = [
        {
            "formulation_id": "F1",
            "DPPH": 40.0,
            "ABTS": None,
        }
    ]
    hints = [
        {
            "formulation_hint": "F1",
            "property": "DPPH",
            "value": 99.0,
            "unit": "%",
            "fig_id": "Fig. 3",
            "page": 7,
        },
        {
            "formulation_hint": "F1",
            "property": "ABTS",
            "value": 55.0,
            "unit": "%",
            "fig_id": "Fig. 3",
            "page": 7,
        },
    ]
    out = apply_figure_hints(records, hints)
    assert out[0]["DPPH"] == 40.0
    assert out[0]["ABTS"] == 55.0
    assert out[0].get("value_source") == "figure" or out[0].get("ABTS_value_source") == "figure"
    assert "Fig. 3" in str(out[0].get("source_table_or_figure") or out[0].get("ABTS_source_table_or_figure") or "")


def test_vision_disabled_flag(monkeypatch):
    monkeypatch.setenv("BIOPACK_FIGURE_VISION", "0")
    assert figure_vision_enabled() is False


def test_select_priority_figures_limits_max():
    figs = [
        {"fig_id": f"Fig. {i}", "page": i, "caption": "DPPH", "ocr_text": "x", "score": i}
        for i in range(1, 6)
    ]
    gaps = ["DPPH", "ABTS"]
    selected = select_priority_figures(figs, gaps, max_n=3)
    assert len(selected) <= 3
