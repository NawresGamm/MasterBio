"""Prediction Agent: ML pipeline for TS, WVP and WVTR from extracted formulations."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sklearn.model_selection import GroupShuffleSplit

from prediction.ml_preprocessing import (
    build_target_dataset,
    feature_columns_for_training,
    impute_features,
    preprocess_for_ml,
)
from prediction.ml_training import (
    benchmark_target,
    holdout_metrics,
    inverse_log_target,
    prepare_log_target,
)
from shared.agentic_config import (
    GROUP_KEY_COLUMN,
    MODEL_DIR,
    OUTPUT_DIR,
    PREDICTION_TARGETS,
    REPORT_DIR,
    ensure_dirs,
)


def _available_targets(df: pd.DataFrame) -> List[str]:
    found: List[str] = []
    for target in PREDICTION_TARGETS:
        if target not in df.columns:
            continue
        y = pd.to_numeric(df[target], errors="coerce")
        if y.notna().sum() >= 8:
            found.append(target)
    return found


def run_prediction_pipeline(
    dataset_path: str,
    *,
    tune: bool = True,
    full_grid: bool = True,
    models: List[str] | None = None,
) -> Dict[str, Any]:
    """Train per-target regressors (GroupKFold + optional GridSearchCV).

    Default model: CatBoost only. Pass ``models=["all"]`` to compare all.
    """
    model_list = models or ["catboost"]
    ensure_dirs()
    raw = pd.read_csv(dataset_path)
    df, preprocess_report = preprocess_for_ml(raw)
    targets = _available_targets(df)
    if not targets:
        raise ValueError(
            "Aucune cible exploitable (tensile_strength_mpa / wvp_normalized / wvtr_normalized). "
            "Il faut au moins 8 valeurs par cible."
        )

    features = feature_columns_for_training(df)
    # Impute using union of features needed by any target (includes sibling properties).
    all_feat_cols = sorted(
        set(features).union(
            *(
                feature_columns_for_training(df, target=t)
                for t in targets
            )
        )
    )
    # Keep a non-imputed copy for Dataset_* exports (WVP/WVTR NaN remain visible).
    clean_for_export = df.copy()
    work = impute_features(df, all_feat_cols)

    models: Dict[str, Any] = {}
    summaries: Dict[str, Any] = {}
    holdout: Dict[str, Any] = {}
    dataset_sizes: Dict[str, Any] = {}
    features_by_target: Dict[str, List[str]] = {}

    for target in targets:
        sub = build_target_dataset(work, target)
        if len(sub) < 8:
            continue
        feats_t = feature_columns_for_training(sub, target=target)
        features_by_target[target] = feats_t
        X = sub[feats_t]
        y = sub[target].astype(float)
        groups = (
            sub[GROUP_KEY_COLUMN]
            if GROUP_KEY_COLUMN in sub.columns
            else pd.Series(sub.index.astype(str), index=sub.index)
        )
        n_groups = int(groups.nunique())
        test_size = 0.2 if len(sub) >= 25 else 0.25
        if n_groups < 2:
            from sklearn.model_selection import train_test_split

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            train_df = sub.loc[X_train.index]
            split_info = {"strategy": "train_test_split", "n_groups": n_groups}
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
            train_idx, test_idx = next(gss.split(X, y, groups=groups))
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            train_df = sub.iloc[train_idx]
            split_info = {
                "strategy": "GroupShuffleSplit",
                "n_groups": n_groups,
                "n_train_groups": int(groups.iloc[train_idx].nunique()),
                "n_test_groups": int(groups.iloc[test_idx].nunique()),
            }

        dataset_sizes[target] = {
            "n_rows": int(len(sub)),
            "n_groups": n_groups,
            "n_with_wvp": int(pd.to_numeric(sub.get("wvp_normalized"), errors="coerce").notna().sum())
            if "wvp_normalized" in sub.columns
            else 0,
            "n_with_wvtr": int(pd.to_numeric(sub.get("wvtr_normalized"), errors="coerce").notna().sum())
            if "wvtr_normalized" in sub.columns
            else 0,
            "n_with_ts": int(pd.to_numeric(sub.get("tensile_strength_mpa"), errors="coerce").notna().sum())
            if "tensile_strength_mpa" in sub.columns
            else 0,
            **split_info,
        }
        _, model, summary = benchmark_target(
            train_df,
            target,
            n_splits=5,
            tune=tune,
            full_grid=full_grid,
            models=model_list,
        )
        models[target] = model
        summaries[target] = summary
        use_log = bool(summary.get("log_transform"))
        if use_log:
            y_te_m = prepare_log_target(y_test)
            y_tr_m = prepare_log_target(y_train)
            ok = y_te_m.notna()
            holdout[target] = holdout_metrics(
                model,
                X_test.loc[ok],
                y_te_m.loc[ok],
                y_train_for_bins=y_tr_m.dropna(),
                log_space=True,
            )
        else:
            holdout[target] = holdout_metrics(
                model, X_test, y_test, y_train_for_bins=y_train
            )
        holdout[target]["log_transform"] = use_log

    if not models:
        raise ValueError("Aucun modele n'a pu etre entraine (cibles trop sparses).")

    pred_df = work.copy()
    for target, model in models.items():
        feats_t = features_by_target[target]
        raw_pred = np.asarray(model.predict(work[feats_t]), dtype=float)
        if summaries[target].get("log_transform"):
            raw_pred = inverse_log_target(raw_pred)
        pred_df[f"predicted_{target}"] = raw_pred

    cleaned_dir = OUTPUT_DIR / "cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    clean_for_export.to_csv(cleaned_dir / "dataset_cleaned_all.csv", index=False, encoding="utf-8")
    for target, label in (
        ("tensile_strength_mpa", "Dataset_TS"),
        ("wvp_normalized", "Dataset_WVP"),
        ("wvtr_normalized", "Dataset_WVTR"),
    ):
        if target not in clean_for_export.columns:
            continue
        sub = build_target_dataset(clean_for_export, target)
        if len(sub) == 0:
            continue
        sub.to_csv(OUTPUT_DIR / f"{label}.csv", index=False, encoding="utf-8")
        sub.to_csv(cleaned_dir / f"{label}.csv", index=False, encoding="utf-8")

    metrics: Dict[str, Any] = {
        "n_rows_raw": preprocess_report.get("rows_raw"),
        "n_rows_after_cleaning": preprocess_report.get("rows_after_cleaning"),
        "preprocessing": preprocess_report,
        "targets": list(models.keys()),
        "features": features,
        "features_by_target": features_by_target,
        "dataset_sizes": dataset_sizes,
        "best_model_by_target": {t: summaries[t]["best_model"] for t in models},
        "cv_best": {t: summaries[t]["cv_best"] for t in models},
        "cv_all_models": {t: summaries[t]["cv_metrics_all_models"] for t in models},
        "holdout_test": holdout,
        "cv_strategy": "GroupKFold",
        "holdout_strategy": "GroupShuffleSplit",
        "grid_search": bool(tune),
        "full_grid": bool(full_grid) if tune else False,
        "models_requested": model_list,
        "best_params_by_target": {
            t: summaries[t].get("best_params") for t in models
        },
    }

    model_path = MODEL_DIR / "bioplastic_regression_bundle.joblib"
    predictions_path = OUTPUT_DIR / "mechanical_predictions.csv"
    report_path = REPORT_DIR / "ml_training_report.json"

    joblib.dump({
        "models": models,
        "features": features,
        "features_by_target": features_by_target,
        "targets": list(models.keys()),
        "metrics": metrics,
        "preprocessing": preprocess_report,
    }, model_path)
    pred_df.to_csv(predictions_path, index=False, encoding="utf-8")
    report_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    legacy = models[list(models.keys())[0]]
    joblib.dump({
        "model": legacy,
        "models": models,
        "features": features_by_target.get(list(models.keys())[0], features),
        "features_by_target": features_by_target,
        "targets": list(models.keys()),
        "metrics": metrics,
    }, MODEL_DIR / "mechanical_properties_model.joblib")

    return {
        "agent": "prediction",
        "model_path": str(model_path),
        "predictions_path": str(predictions_path),
        "training_report_path": str(report_path),
        "metrics": metrics,
    }


@tool
def prediction_agent_tool(dataset_path: str) -> str:
    """Train per-target CatBoost regressors (GroupKFold + GridSearchCV) for TS / WVP / WVTR."""
    return json.dumps(
        run_prediction_pipeline(
            dataset_path, tune=True, full_grid=True, models=["catboost"]
        ),
        ensure_ascii=False,
        default=str,
    )


def _cli() -> None:
    import argparse

    from prediction.cli_output import print_preprocessing_report, print_training_metrics
    from shared.agentic_config import latest_dataset_path

    parser = argparse.ArgumentParser(description="Pipeline complet TS / WVP / WVTR (CatBoost)")
    parser.add_argument("--dataset", default=None, help="CSV (defaut: dernier dans output/)")
    parser.add_argument("--json-only", action="store_true", help="Sans affichage etape par etape")
    parser.add_argument(
        "--no-grid-search",
        action="store_true",
        help="Desactiver GridSearchCV",
    )
    parser.add_argument(
        "--fast-grid",
        action="store_true",
        help="Grille d'hyperparametres reduite",
    )
    parser.add_argument(
        "--models",
        default="catboost",
        help="Modele(s) a entrainer: catboost (defaut), ou all, ou liste separee par des virgules",
    )
    args = parser.parse_args()
    path = args.dataset or str(latest_dataset_path())
    if not path:
        raise SystemExit("Aucun dataset dans output/.")

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    payload = run_prediction_pipeline(
        path,
        tune=not args.no_grid_search,
        full_grid=not args.fast_grid,
        models=model_list,
    )
    metrics = payload["metrics"]
    if not args.json_only:
        print_preprocessing_report(
            metrics["preprocessing"],
            metrics["features"],
        )
        print_training_metrics(metrics)
        print("\n" + "=" * 60)
        print("FICHIERS")
        print("=" * 60)
        print(f"Modele   : {payload['model_path']}")
        print(f"Predictions : {payload['predictions_path']}")
        print(f"Rapport  : {payload['training_report_path']}")
        print("Datasets : output/Dataset_TS.csv, Dataset_WVP.csv, Dataset_WVTR.csv")
    print("\nJSON:")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    _cli()
