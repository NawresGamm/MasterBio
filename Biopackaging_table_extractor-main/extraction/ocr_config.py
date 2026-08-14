"""OCR configuration for Docling (RapidOCR onnxruntime — pre-Paddle default)."""

from __future__ import annotations

import os
from typing import List, Literal

# BIOPACK_OCR_BACKEND: onnxruntime | paddle | openvino | torch
# Default is onnxruntime (what worked before PaddleOCR).

OcrBackend = Literal["paddle", "onnxruntime", "openvino", "torch"]


def ocr_backend() -> OcrBackend:
    value = (os.getenv("BIOPACK_OCR_BACKEND") or "onnxruntime").strip().lower()
    if value not in {"paddle", "onnxruntime", "openvino", "torch"}:
        return "onnxruntime"
    return value  # type: ignore[return-value]


def ocr_languages() -> List[str]:
    raw = (os.getenv("BIOPACK_OCR_LANG") or "english").strip()
    langs = [p.strip().lower() for p in raw.split(",") if p.strip()]
    return langs or ["english"]


def force_full_page_ocr() -> bool:
    return (os.getenv("BIOPACK_OCR_FORCE_FULL_PAGE") or "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def ocr_text_score() -> float:
    try:
        return float(os.getenv("BIOPACK_OCR_TEXT_SCORE") or "0.5")
    except ValueError:
        return 0.5


def build_docling_converter():
    """DocumentConverter with RapidOCR backend=onnxruntime (legacy default)."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    backend = ocr_backend()
    langs = ocr_languages()
    force = force_full_page_ocr()
    score = ocr_text_score()

    try:
        ocr_options = RapidOcrOptions(
            backend=backend,
            lang=langs,
            force_full_page_ocr=force,
            text_score=score,
            bitmap_area_threshold=0.02,
        )
    except Exception as e:
        print(f"  [WARN] RapidOcrOptions(backend={backend}) echoue ({e}) — fallback onnxruntime")
        ocr_options = RapidOcrOptions(
            backend="onnxruntime",
            lang=langs,
            force_full_page_ocr=force,
            text_score=score,
            bitmap_area_threshold=0.02,
        )
        backend = "onnxruntime"

    pipeline = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        ocr_options=ocr_options,
    )

    print(
        f"  [OCR] Docling RapidOCR backend={backend} lang={langs} "
        f"force_full_page={force} text_score={score}"
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline),
        }
    )
