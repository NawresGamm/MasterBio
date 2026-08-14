"""Dataset cleaning, feature engineering, and outlier filtering for ML."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from shared.agentic_config import (
    ADMIN_COLUMNS,
    GROUP_KEY_COLUMN,
    GROUP_SOURCE_COLUMNS,
    HIGH_MISSING_THRESHOLD,
    PREDICTION_TARGETS,
    RARE_CATEGORY_MIN_COUNT,
    SPARSE_ASSAY_STEMS,
    TRACEABILITY_EXACT,
    TRACEABILITY_SUFFIXES,
    clean_dataset,
)
from prediction.material_normalization import (
    MATERIAL_TEXT_COLUMNS,
    collapse_rare_categories,
    normalize_material_columns,
)
from prediction.unit_normalization import normalize_units_dataframe
from prediction.vapor_normalization import normalize_vapor_dataframe

ESSENTIAL_OIL_PATTERN = re.compile(
    r"essential\s*oil|huile\s*essentielle|"
    r"thyme|thym|oregano|origan|clove|girofle|peppermint|menthe|"
    r"tea\s*tree|cinnamon|cannelle|rosemar|romarin|lavender|lavande|"
    r"eucalyptus|lemon|citron|garlic|ail|ginger|gingembre|"
    r"nettle|ortie|hyssop|sauge|\bsage\b|black\s+pepper|poivre|"
    r"\btea\b|\bth[eé]\b",
    re.IGNORECASE,
)
CELLULOSE_PATTERN = re.compile(r"cellulose|celulose|mcc|microcrystalline", re.IGNORECASE)


def _as_series_str(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("")


def _additive_count(value: Any) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0
    text = str(value).strip()
    if not text or text.lower() in {"unknown", "none", "nan"}:
        return 0.0
    parts = re.split(r"[,;+/|&]", text)
    return float(len([p for p in parts if p.strip()]))


def assign_group_key(df: pd.DataFrame) -> pd.DataFrame:
    """Build article-level group key for leakage-free CV (article_id > doi > pdf_name)."""
    out = df.copy()
    key = pd.Series(pd.NA, index=out.index, dtype="string")
    for col in GROUP_SOURCE_COLUMNS:
        if col not in out.columns:
            continue
        s = out[col].astype("string").str.strip()
        s = s.mask(s.str.lower().isin({"", "nan", "none", "<na>", "n/a"}))
        key = key.fillna(s)
    # Last resort: stable row-group proxy so GroupKFold still runs
    missing = key.isna()
    if missing.any():
        key = key.fillna(
            pd.Series([f"rowgroup_{i}" for i in out.index], index=out.index, dtype="string")
        )
    out[GROUP_KEY_COLUMN] = key.astype("string")
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "additives" in out.columns:
        out["additive_count"] = out["additives"].map(_additive_count)

    percent_cols = [
        c
        for c in (
            "plasticizer_percent_normalized",
            "feedstock_percent_normalized",
            "polymer_matrix_percent",
            "biopolymer_percent",
            "plasticizer_percent",
            "feedstock_percent",
        )
        if c in out.columns
    ]
    if percent_cols:
        nums = out[percent_cols].apply(pd.to_numeric, errors="coerce")
        out["total_composition_percent"] = nums.sum(axis=1, min_count=1)

    if "plasticizer_type" in out.columns:
        pt = _as_series_str(out["plasticizer_type"]).str.strip().str.lower()
        out["has_plasticizer"] = (
            pt.notna() & (pt != "") & (pt != "unknown") & (pt != "<na>")
        ).astype(int)

    cellulose_hint = pd.Series(False, index=out.index)
    for col in ("feedstock", "polymer_matrix", "additives"):
        if col in out.columns:
            cellulose_hint = cellulose_hint | _as_series_str(out[col]).str.contains(
                CELLULOSE_PATTERN, na=False
            )
    if "cellulose_percent" in out.columns:
        cp = pd.to_numeric(out["cellulose_percent"], errors="coerce")
        cellulose_hint = cellulose_hint | (cp.fillna(0) > 0)
    out["contains_cellulose"] = cellulose_hint.astype(int)

    if "additives" in out.columns:
        out["contains_essential_oil"] = (
            _as_series_str(out["additives"]).str.contains(ESSENTIAL_OIL_PATTERN, na=False)
        ).astype(int)

    return out


def _is_std_value_column(col: str) -> bool:
    return col.endswith("_std_value")


def _is_sparse_assay_column(col: str) -> bool:
    """Assay families to drop — but never drop *_std_value (expert request)."""
    if _is_std_value_column(col):
        return False
    low = col.lower()
    for stem in SPARSE_ASSAY_STEMS:
        s = stem.lower()
        if low == s or low.startswith(s + "_"):
            return True
    return False


def _is_traceability_column(col: str) -> bool:
    if col in TRACEABILITY_EXACT or col == GROUP_KEY_COLUMN:
        return True
    if _is_std_value_column(col):
        return False
    return any(col.endswith(suf) for suf in TRACEABILITY_SUFFIXES)


def _missing_rate(series: pd.Series) -> float:
    if len(series) == 0:
        return 1.0
    if pd.api.types.is_numeric_dtype(series):
        return float(series.isna().mean())
    s = series.astype("string")
    blank = s.isna() | s.str.strip().str.lower().isin(
        {"", "nan", "none", "null", "<na>", "na", "n/a", "-"}
    )
    return float(blank.mean())


def drop_high_missing_columns(
    df: pd.DataFrame,
    threshold: float = HIGH_MISSING_THRESHOLD,
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop sparse columns (>threshold missing) and assay families.

    Protected: prediction targets, group key, and all *_std_value columns.
    """
    protected = set(PREDICTION_TARGETS) | {GROUP_KEY_COLUMN}
    dropped: List[str] = []
    keep_cols: List[str] = []
    for col in df.columns:
        if col in protected or _is_std_value_column(col):
            keep_cols.append(col)
            continue
        if _is_sparse_assay_column(col) or _missing_rate(df[col]) > threshold:
            dropped.append(col)
        else:
            keep_cols.append(col)
    return df[keep_cols].copy(), dropped


def drop_traceability_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    dropped = [c for c in df.columns if _is_traceability_column(c) and c != GROUP_KEY_COLUMN]
    keep = [c for c in df.columns if c not in dropped]
    return df[keep].copy(), dropped


def impute_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            med = pd.to_numeric(out[col], errors="coerce").median()
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(med)
        else:
            s = out[col].astype("string")
            s = s.replace({"": pd.NA, "None": pd.NA, "null": pd.NA, "<NA>": pd.NA})
            mode = s.mode(dropna=True)
            fill = str(mode.iloc[0]) if len(mode) else "Unknown"
            out[col] = s.fillna(fill)
    return out


def flag_outlier_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Flag physically suspicious values — do NOT drop (expert: may be real experiments)."""
    out = df.copy()
    flag_cols: List[str] = []

    def _add(name: str, mask: pd.Series) -> None:
        out[name] = mask.fillna(False)
        flag_cols.append(name)

    if "tensile_strength_mpa" in out.columns:
        ts = pd.to_numeric(out["tensile_strength_mpa"], errors="coerce")
        _add("_flag_ts_negative", ts < 0)
        _add("_flag_ts_gt_1000", ts > 1000)

    if "young_modulus_mpa" in out.columns:
        ym = pd.to_numeric(out["young_modulus_mpa"], errors="coerce")
        _add("_flag_ym_negative", ym < 0)
        _add("_flag_ym_gt_20000", ym > 20000)

    if "wvp_normalized" in out.columns:
        wvp = pd.to_numeric(out["wvp_normalized"], errors="coerce")
        med = wvp.median(skipna=True)
        _add("_flag_wvp_negative", wvp < 0)
        _add("_flag_wvp_zero", wvp == 0)
        if pd.notna(med) and med > 0:
            _add("_flag_wvp_gt_median_x1e6", wvp > med * 1e6)

    if "wvtr_normalized" in out.columns:
        wvtr = pd.to_numeric(out["wvtr_normalized"], errors="coerce")
        med = wvtr.median(skipna=True)
        _add("_flag_wvtr_negative", wvtr < 0)
        _add("_flag_wvtr_zero", wvtr == 0)
        if pd.notna(med) and med > 0:
            _add("_flag_wvtr_gt_median_x1e6", wvtr > med * 1e6)

    if "film_thickness_mm" in out.columns:
        th = pd.to_numeric(out["film_thickness_mm"], errors="coerce")
        _add("_flag_thickness_negative", th < 0)
        _add("_flag_thickness_gt_10mm", th > 10)  # likely µm left as mm

    if "pH" in out.columns:
        ph = pd.to_numeric(out["pH"], errors="coerce")
        _add("_flag_ph_out_of_range", (ph < 0) | (ph > 14))

    if flag_cols:
        out["_flag_any"] = out[flag_cols].any(axis=1)
        n_flagged = int(out["_flag_any"].sum())
        counts = {c: int(out[c].sum()) for c in flag_cols}
    else:
        out["_flag_any"] = False
        n_flagged = 0
        counts = {}

    return out, {"n_flagged": n_flagged, "flag_counts": counts, "auto_removed": 0}


def apply_outlier_rules(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Backward-compatible wrapper: now FLAGS only, never drops rows."""
    out, info = flag_outlier_rows(df)
    return out, int(info["n_flagged"])


def preprocess_for_ml(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Full cleaning pipeline before train/test split (keeps group key + std_value)."""
    report: Dict[str, Any] = {}
    df = clean_dataset(df)
    n0 = len(df)

    df = assign_group_key(df)

    # Normalize materials + units while raw_* companion columns are still present.
    df, norm_stats = normalize_material_columns(df)
    report["material_normalization"] = norm_stats

    df, rare_stats = collapse_rare_categories(
        df, columns=MATERIAL_TEXT_COLUMNS, min_count=RARE_CATEGORY_MIN_COUNT
    )
    report["rare_category_collapse"] = rare_stats

    df, unit_stats = normalize_units_dataframe(df)
    report["unit_normalization"] = unit_stats

    df, vapor_stats = normalize_vapor_dataframe(df)
    report["vapor_normalization"] = vapor_stats

    df, dropped_sparse = drop_high_missing_columns(df)
    report["dropped_high_missing_columns"] = dropped_sparse

    df, dropped_trace = drop_traceability_columns(df)
    report["dropped_traceability_columns"] = dropped_trace
    # ADMIN_COLUMNS already covered by traceability drop
    report["dropped_admin_columns"] = [c for c in ADMIN_COLUMNS if c in dropped_trace]

    before_dup = len(df)
    df = df.drop_duplicates()
    report["duplicate_rows_removed"] = before_dup - len(df)

    df = engineer_features(df)
    df, outlier_info = flag_outlier_rows(df)
    report["outlier_flags"] = outlier_info
    report["outlier_rows_removed"] = 0  # never auto-drop (expert)
    report["outlier_rows_flagged"] = outlier_info.get("n_flagged", 0)
    report["rows_raw"] = n0
    report["rows_after_cleaning"] = len(df)
    report["n_groups"] = int(df[GROUP_KEY_COLUMN].nunique()) if GROUP_KEY_COLUMN in df.columns else 0
    report["target_counts"] = {
        t: int(pd.to_numeric(df[t], errors="coerce").notna().sum())
        for t in PREDICTION_TARGETS
        if t in df.columns
    }
    return df, report


def feature_columns_for_training(
    df: pd.DataFrame,
    target: str | None = None,
) -> List[str]:
    """Feature columns for ML.

    Only the active ``target`` is excluded from features. Other property
    columns (e.g. WVP / WVTR on the TS dataset) are kept — missing values
    are imputed later. Flag columns are never used as features.
    """
    exclude = set(TRACEABILITY_EXACT) | {GROUP_KEY_COLUMN}
    exclude.update(c for c in df.columns if _is_traceability_column(c))
    exclude.update(c for c in df.columns if c.startswith("_flag_"))
    if target:
        exclude.add(target)
        # If training on log-target, also exclude the raw sibling
        if target.endswith("_log10"):
            exclude.add(target[: -len("_log10")])
        else:
            exclude.add(f"{target}_log10")
    else:
        exclude.update(PREDICTION_TARGETS)
        exclude.update(f"{t}_log10" for t in PREDICTION_TARGETS)
    return [
        c
        for c in df.columns
        if c not in exclude
        and not df[c].isna().all()
    ]


def build_target_dataset(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows with a usable numeric target (Dataset_TS / Dataset_WVP / Dataset_WVTR).

    Does NOT drop rows that also have WVP/WVTR/TS in other columns — those
    values are kept as features for the active target.
    """
    if target not in df.columns:
        return df.iloc[0:0].copy()
    work = df.copy()
    work[target] = pd.to_numeric(work[target], errors="coerce")
    # Coerce sibling property columns so they remain usable as features
    for other in PREDICTION_TARGETS:
        if other != target and other in work.columns:
            work[other] = pd.to_numeric(work[other], errors="coerce")
    return work.dropna(subset=[target]).copy()


def _cli() -> None:
    import argparse
    import json

    from prediction.cli_output import print_preprocessing_report
    from shared.agentic_config import latest_dataset_path

    parser = argparse.ArgumentParser(description="Etape 1 seule : nettoyage + features")
    parser.add_argument("--dataset", default=None, help="CSV (defaut: dernier dans output/)")
    parser.add_argument(
        "--export-normalized",
        default=None,
        metavar="PATH",
        help="Enregistrer le CSV apres normalisation (sans entrainement)",
    )
    args = parser.parse_args()
    path = args.dataset or str(latest_dataset_path())
    if not path:
        raise SystemExit("Aucun dataset dans output/.")
    raw = pd.read_csv(path)
    df, report = preprocess_for_ml(raw)
    features = feature_columns_for_training(df)
    print_preprocessing_report(report, features)
    print("\nApercu (5 premieres lignes, features + cibles):")
    cols = features + [c for c in PREDICTION_TARGETS if c in df.columns]
    print(df[[c for c in cols if c in df.columns]].head().to_string())
    print("\nJSON rapport:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.export_normalized:
        out_path = Path(args.export_normalized)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"\nCSV normalise enregistre: {out_path}")


if __name__ == "__main__":
    _cli()
