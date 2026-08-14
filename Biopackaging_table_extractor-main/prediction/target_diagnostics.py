"""Target / unit / WVP-WVTR diagnostics before ML training (expert checklist)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from shared.agentic_config import (  # noqa: E402
    GROUP_KEY_COLUMN,
    OUTPUT_DIR,
    PREDICTION_TARGETS,
    REPORT_DIR,
    ensure_dirs,
)

TARGET_COLS = list(PREDICTION_TARGETS) + [
    "film_thickness_mm",
    "drying_temperature_c",
    "drying_time_h",
]

PERCENTILES = [0.01, 0.05, 0.5, 0.95, 0.99]


def describe_targets(df: pd.DataFrame, cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """min / max / mean / median / std / 1% / 5% / 95% / 99% for target columns."""
    use = [c for c in (cols or TARGET_COLS) if c in df.columns]
    rows = []
    for col in use:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            rows.append({"column": col, "n": 0})
            continue
        q = s.quantile(PERCENTILES)
        rows.append({
            "column": col,
            "n": int(len(s)),
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "p01": float(q.loc[0.01]),
            "p05": float(q.loc[0.05]),
            "p95": float(q.loc[0.95]),
            "p99": float(q.loc[0.99]),
        })
    return pd.DataFrame(rows)


def check_units_per_group(df: pd.DataFrame) -> pd.DataFrame:
    """Per-article unit consistency for TS / thickness / T / time companions if present."""
    group = GROUP_KEY_COLUMN if GROUP_KEY_COLUMN in df.columns else None
    checks = [
        ("tensile_strength", "MPa", "tensile_strength_std_unit", "tensile_strength_raw_unit"),
        ("film_thickness", "mm", "film_thickness_std_unit", "film_thickness_raw_unit"),
        ("drying_temperature", "C", "drying_temperature_std_unit", "drying_temperature_raw_unit"),
        ("drying_time", "h", "drying_time_std_unit", "drying_time_raw_unit"),
        ("wvp", "g.mm/(m2.day.kPa)", "wvp_normalized_unit", None),
        ("wvtr", "g/(m2.day)", "wvtr_normalized_unit", None),
    ]
    rows: List[Dict[str, Any]] = []
    if group is None:
        return pd.DataFrame(rows)

    for label, expected, std_u, raw_u in checks:
        unit_col = std_u if std_u in df.columns else (raw_u if raw_u and raw_u in df.columns else None)
        if unit_col is None:
            # For normalized vapor, check that values exist under canonical assumption
            if label == "wvp" and "wvp_normalized" in df.columns:
                n = int(pd.to_numeric(df["wvp_normalized"], errors="coerce").notna().sum())
                rows.append({
                    "property": label,
                    "expected_unit": expected,
                    "unit_column": "wvp_normalized (canonical)",
                    "n_groups": int(df.loc[df["wvp_normalized"].notna(), group].nunique()),
                    "n_values": n,
                    "n_groups_with_mixed_units": 0,
                    "note": "already normalized to canonical unit",
                })
            elif label == "wvtr" and "wvtr_normalized" in df.columns:
                n = int(pd.to_numeric(df["wvtr_normalized"], errors="coerce").notna().sum())
                rows.append({
                    "property": label,
                    "expected_unit": expected,
                    "unit_column": "wvtr_normalized (canonical)",
                    "n_groups": int(df.loc[df["wvtr_normalized"].notna(), group].nunique()),
                    "n_values": n,
                    "n_groups_with_mixed_units": 0,
                    "note": "already normalized to canonical unit",
                })
            continue

        mixed = 0
        n_groups = 0
        for _, gdf in df.groupby(group):
            units = (
                gdf[unit_col]
                .dropna()
                .astype(str)
                .str.strip()
                .replace({"": pd.NA})
                .dropna()
                .unique()
            )
            if len(units) == 0:
                continue
            n_groups += 1
            if len(set(u.lower() for u in units)) > 1:
                mixed += 1
        rows.append({
            "property": label,
            "expected_unit": expected,
            "unit_column": unit_col,
            "n_groups": n_groups,
            "n_groups_with_mixed_units": mixed,
            "note": "OK" if mixed == 0 else "MIXED units within article",
        })
    return pd.DataFrame(rows)


def audit_vapor_values(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Flag gigantic / zero / negative / identical / sci-factor suspects."""
    s = pd.to_numeric(df[col], errors="coerce")
    valid = s.dropna()
    if valid.empty:
        return {"column": col, "n": 0}

    logv = np.log10(valid.clip(lower=1e-30))
    q01, q99 = valid.quantile([0.01, 0.99])
    iqr = valid.quantile(0.75) - valid.quantile(0.25)
    hi = float(valid.quantile(0.75) + 3 * iqr) if iqr > 0 else float(q99)
    # Gigantic: >99th * 100 or >1e6 absolute (domain-dependent)
    gigantic_mask = (valid > max(hi, float(q99) * 100)) | (valid > 1e6)
    identical = valid.value_counts()
    dup_vals = identical[identical >= 5]

    return {
        "column": col,
        "n": int(len(valid)),
        "n_negative": int((valid < 0).sum()),
        "n_zero": int((valid == 0).sum()),
        "n_gigantic": int(gigantic_mask.sum()),
        "gigantic_threshold": float(max(hi, float(q99) * 100)),
        "min": float(valid.min()),
        "max": float(valid.max()),
        "median": float(valid.median()),
        "log10_min": float(logv.min()),
        "log10_max": float(logv.max()),
        "log10_median": float(logv.median()),
        "n_values_repeated_ge5": int(len(dup_vals)),
        "top_repeated_values": [
            {"value": float(v), "count": int(c)} for v, c in dup_vals.head(10).items()
        ],
        # Suspect decade jumps (possible 10^3 / 10^6 conversion errors vs median)
        "n_above_median_x1e3": int((valid > valid.median() * 1e3).sum()),
        "n_above_median_x1e6": int((valid > valid.median() * 1e6).sum()),
        "n_above_median_x1e9": int((valid > valid.median() * 1e9).sum()),
    }


def flag_suspicious_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with boolean flag columns — does NOT drop rows."""
    out = df.copy()
    flags = []

    if "tensile_strength_mpa" in out.columns:
        ts = pd.to_numeric(out["tensile_strength_mpa"], errors="coerce")
        out["_flag_ts_negative"] = ts < 0
        out["_flag_ts_gt_1000"] = ts > 1000
        out["_flag_ts_lt_0_05"] = ts < 0.05  # possible unconverted kPa residue
        flags.extend(["_flag_ts_negative", "_flag_ts_gt_1000", "_flag_ts_lt_0_05"])

    for col, prefix in (("wvp_normalized", "wvp"), ("wvtr_normalized", "wvtr")):
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        med = s.median(skipna=True)
        out[f"_flag_{prefix}_negative"] = s < 0
        out[f"_flag_{prefix}_zero"] = s == 0
        out[f"_flag_{prefix}_gigantic"] = (s > 1e6) | (
            (med > 0) & (s > med * 1e6)
        )
        flags.extend([
            f"_flag_{prefix}_negative",
            f"_flag_{prefix}_zero",
            f"_flag_{prefix}_gigantic",
        ])

    if "film_thickness_mm" in out.columns:
        th = pd.to_numeric(out["film_thickness_mm"], errors="coerce")
        out["_flag_thickness_negative"] = th < 0
        out["_flag_thickness_gt_10mm"] = th > 10
        flags.extend(["_flag_thickness_negative", "_flag_thickness_gt_10mm"])

    if flags:
        out["_flag_any"] = out[flags].fillna(False).any(axis=1)
    else:
        out["_flag_any"] = False
    return out


def plot_target_distributions(df: pd.DataFrame, out_dir: Path) -> List[str]:
    """Save TS / WVP / WVTR (+ log10) histograms. Returns written paths."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    specs = [
        ("tensile_strength_mpa", "TS (MPa)", False),
        ("wvp_normalized", "WVP", False),
        ("wvp_normalized", "log10(WVP)", True),
        ("wvtr_normalized", "WVTR", False),
        ("wvtr_normalized", "log10(WVTR)", True),
    ]
    for col, title, use_log in specs:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if use_log:
            s = s[s > 0]
            if s.empty:
                continue
            s = np.log10(s)
        if s.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(s, bins=30, color="#2c6e49", edgecolor="white", alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.set_ylabel("count")
        fig.tight_layout()
        safe = title.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "")
        path = out_dir / f"hist_{safe}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(str(path))
    return written


def run_diagnostics(
    df: pd.DataFrame,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full checklist: describe, units, vapor audit, flags, plots."""
    ensure_dirs()
    out_dir = out_dir or (REPORT_DIR / "target_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)

    desc = describe_targets(df)
    units = check_units_per_group(df)
    vapor_audits = {}
    for col in ("wvp_normalized", "wvtr_normalized", "tensile_strength_mpa"):
        if col in df.columns:
            vapor_audits[col] = audit_vapor_values(df, col)

    flagged = flag_suspicious_rows(df)
    n_flagged = int(flagged["_flag_any"].sum()) if "_flag_any" in flagged.columns else 0
    flag_cols = [c for c in flagged.columns if c.startswith("_flag_")]
    flag_export = flagged.loc[flagged.get("_flag_any", False), :].copy() if n_flagged else flagged.iloc[0:0]

    plots = plot_target_distributions(df, out_dir / "plots")

    desc.to_csv(out_dir / "target_describe.csv", index=False)
    units.to_csv(out_dir / "units_per_article.csv", index=False)
    if len(flag_export):
        # Keep identity-ish + targets + flags for manual review
        keep = [c for c in (
            GROUP_KEY_COLUMN, "year", "polymer_matrix", "feedstock",
            "tensile_strength_mpa", "wvp_normalized", "wvtr_normalized",
            "film_thickness_mm",
        ) if c in flag_export.columns] + flag_cols
        flag_export[keep].to_csv(out_dir / "suspicious_rows_for_review.csv", index=False)

    report = {
        "n_rows": int(len(df)),
        "n_flagged_for_review": n_flagged,
        "target_describe": desc.to_dict(orient="records"),
        "units_per_article": units.to_dict(orient="records"),
        "vapor_audits": vapor_audits,
        "plots": plots,
        "out_dir": str(out_dir),
        "note": "Outliers are FLAGGED only — not auto-deleted (scientific review required).",
    }
    (out_dir / "diagnostics_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return report


def _cli() -> None:
    import argparse

    from prediction.ml_preprocessing import preprocess_for_ml
    from shared.agentic_config import latest_dataset_path

    parser = argparse.ArgumentParser(description="Diagnostic cibles / unites / WVP-WVTR")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--skip-preprocess", action="store_true")
    args = parser.parse_args()
    path = args.dataset or str(latest_dataset_path())
    if not path:
        raise SystemExit("Aucun dataset.")
    raw = pd.read_csv(path, low_memory=False)
    if args.skip_preprocess:
        df = raw
    else:
        df, _ = preprocess_for_ml(raw)
    report = run_diagnostics(df)
    print(json.dumps({
        "out_dir": report["out_dir"],
        "n_rows": report["n_rows"],
        "n_flagged_for_review": report["n_flagged_for_review"],
        "target_describe": report["target_describe"],
        "vapor_audits": report["vapor_audits"],
        "plots": report["plots"],
    }, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    _cli()
