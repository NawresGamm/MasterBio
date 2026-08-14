"""Shared configuration for the LangChain agentic pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent   # shared/ → project root


def _safe_load_dotenv(path: Path, override: bool = False) -> bool:
    if not path.is_file():
        return False
    try:
        return bool(load_dotenv(path, override=override))
    except UnicodeDecodeError:
        pass
    try:
        text = path.read_bytes().decode("cp1252", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and (override or key not in os.environ):
                os.environ[key] = value
        return True
    except Exception:
        return False


_safe_load_dotenv(BASE_DIR / ".env")
_safe_load_dotenv(BASE_DIR.parent / ".env")
_safe_load_dotenv(Path.cwd() / ".env")


def setup_hf_token() -> bool:
    """
    Map common .env names to HF_TOKEN / HUGGING_FACE_HUB_TOKEN
    so huggingface_hub authenticates model downloads.
    """
    if os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"):
        return True

    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "HuggingFace_API_Key",
        "HUGGINGFACE_API_KEY",
        "HF_API_TOKEN",
    ):
        value = os.getenv(key)
        if value and value.strip():
            token = value.strip()
            os.environ["HF_TOKEN"] = token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = token
            return True
    return False


setup_hf_token()

OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
LITERATURE_DIR = OUTPUT_DIR / "literature"

PREDICTION_TARGETS = [
    "tensile_strength_mpa",
    "wvp_normalized",
    "wvtr_normalized",
]

# Legacy column kept during cleaning, not used as ML target after vapor split.
LEGACY_WVP_COLUMN = "water_vapor_permeability"

MECHANICAL_TARGETS = [
    *PREDICTION_TARGETS,
    LEGACY_WVP_COLUMN,
    "young_modulus_mpa",
    "elongation_at_break_percent",
]

# Kept for GroupKFold / GroupShuffleSplit — never used as model features.
GROUP_KEY_COLUMN = "_ml_group"
GROUP_SOURCE_COLUMNS = ("article_id", "doi", "pdf_name")

ADMIN_COLUMNS = [
    "article_id",
    "pdf_name",
    "article_title",
    "doi",
    "formulation_id",
    "extraction_status",
    "unit_system_verified",
]

# Traceability / meta columns removed from features (std_value KEPT — expert request).
TRACEABILITY_SUFFIXES = (
    "_raw_value",
    "_raw_unit",
    "_std_unit",
    "_source_page",
    "_source_table_or_figure",
    "_value_source",
    "_confidence",
)

TRACEABILITY_EXACT = {
    *ADMIN_COLUMNS,
    "source_page",
    "table_id",
    "figure_id",
    "value_source",
    "validation_status",
    "notes",
    "comments",
    "water_vapor_metric",
    "water_vapor_metric_inferred",
    "wvp_normalized_unit",
    "wvtr_normalized_unit",
    "field_confidence",
    "extraction_confidence",
    "dataset_quality_score",
    LEGACY_WVP_COLUMN,
}

HIGH_MISSING_THRESHOLD = 0.70

# Always drop these sparse assay families (few filled rows), even if slightly above threshold.
# Note: *_std_value columns are protected and NOT dropped here (expert request).
SPARSE_ASSAY_STEMS = (
    "FRAP",
    "TPC",
    "TFC",
    "DPPH",
    "ABTS",
    "ORAC",
    "TEAC",
    "TAC",
    "total_phenolic",
    "total_phenolics",
    "antioxidant_activity",
    "lipid_percent",
    "hemicellulose_percent",
    "uv_transmittance",
    "biodegradation",
)

# Collapse categorical levels seen fewer than this many times → "Other"
RARE_CATEGORY_MIN_COUNT = 3

EXCLUDED_FEATURES = {
    *TRACEABILITY_EXACT,
    GROUP_KEY_COLUMN,
    *MECHANICAL_TARGETS,
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    LITERATURE_DIR.mkdir(exist_ok=True)


def latest_dataset_path() -> Optional[Path]:
    """Newest non-empty dataset CSV (extraction agent, then fusion)."""
    candidates: List[Path] = []
    for pattern in ("dataset_extraction_agent_*.csv", "dataset_bioplastic_fusion_*.csv"):
        candidates.extend(OUTPUT_DIR.glob(pattern))
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            with path.open(encoding="utf-8") as fh:
                if sum(1 for _ in fh) > 1:
                    return path
        except OSError:
            continue
    return None


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].replace({"": np.nan, "None": np.nan, "null": np.nan})
    return df


def feature_columns(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if c not in EXCLUDED_FEATURES
        and not c.endswith("_confidence")
        and not df[c].isna().all()
    ]
