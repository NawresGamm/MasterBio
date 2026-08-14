"""XAI SHAP Agent: explain per-target regressors and generate recommendations."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from shared.agentic_config import REPORT_DIR, clean_dataset, ensure_dirs


def _safe_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    try:
        return preprocessor.get_feature_names_out().tolist()
    except Exception:
        return [f"feature_{i}" for i in range(1)]


def _tree_estimator(model: Pipeline):
    reg = model.named_steps.get("regressor") if hasattr(model, "named_steps") else model
    if hasattr(reg, "model_"):
        return reg.model_
    if hasattr(reg, "estimators_"):
        return reg.estimators_[0]
    return reg


def _transformed_matrix(model: Pipeline, X: pd.DataFrame):
    if "preprocessor" in model.named_steps:
        preprocessor: ColumnTransformer = model.named_steps["preprocessor"]
        return preprocessor.transform(X), _safe_feature_names(preprocessor)
    if "impute" in model.named_steps:
        return model.named_steps["impute"].transform(X), list(X.columns)
    return X, list(X.columns)


def _recommendations_from_importance(importance: pd.DataFrame) -> List[str]:
    recs = []
    for _, row in importance.head(8).iterrows():
        feature = str(row["feature"]).replace("num__", "").replace("cat__", "")
        recs.append(
            f"- `{feature}` est un facteur influent a optimiser ou controler experimentalement."
        )
    if not recs:
        recs.append("- Aucune importance SHAP robuste n'a pu etre calculee.")
    return recs


@tool
def xai_shap_agent_tool(model_path: str, predictions_path: str) -> str:
    """Generate SHAP explainability report and scientific recommendations."""
    ensure_dirs()
    try:
        import shap
    except ImportError as exc:
        raise ImportError("Le package shap manque. Installe-le avec: pip install shap") from exc

    bundle = joblib.load(model_path)
    models: Dict[str, Pipeline] = bundle.get("models") or {}
    if not models and "model" in bundle:
        targets: List[str] = bundle["targets"]
        models = {targets[0]: bundle["model"]}
    features: List[str] = bundle["features"]
    targets = list(models.keys())
    metrics: Dict[str, Any] = bundle.get("metrics", {})

    df = clean_dataset(pd.read_csv(predictions_path))
    X = df[features]

    importance_frames = []
    for target, model in models.items():
        estimator = _tree_estimator(model)
        X_mat, feature_names = _transformed_matrix(model, X)
        background = X_mat[: min(100, X_mat.shape[0])]
        try:
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(background)
        except Exception:
            continue
        values = np.abs(shap_values).mean(axis=0)
        if len(values) != len(feature_names):
            feature_names = [f"f{i}" for i in range(len(values))]
        importance_frames.append(pd.DataFrame({
            "target": target,
            "feature": feature_names[: len(values)],
            "mean_abs_shap": values,
        }))

    importance = pd.concat(importance_frames, ignore_index=True) if importance_frames else pd.DataFrame()
    if not importance.empty:
        global_importance = (
            importance.groupby("feature", as_index=False)["mean_abs_shap"]
            .mean()
            .sort_values("mean_abs_shap", ascending=False)
        )
    else:
        global_importance = pd.DataFrame(columns=["feature", "mean_abs_shap"])

    shap_csv = REPORT_DIR / "shap_feature_importance.csv"
    report_path = REPORT_DIR / "mechanical_prediction_xai_report.md"
    importance.to_csv(shap_csv, index=False, encoding="utf-8")

    sort_col = f"predicted_{targets[0]}" if targets else None
    best_rows = (
        df.sort_values(sort_col, ascending=False).head(5)
        if sort_col and sort_col in df.columns
        else df.head(5)
    )

    cv_best = metrics.get("cv_best", {})
    holdout = metrics.get("holdout_test", {})

    report = [
        "# Rapport Agent XAI SHAP - Bioplastiques (TS / WVP)",
        "",
        "## Objectif",
        "Expliquer les predictions de resistance a la traction et de permeabilite a la vapeur d'eau.",
        "",
        "## Qualite des modeles",
        f"- Lignes brutes: {metrics.get('n_rows_raw', metrics.get('n_rows_total'))}",
        f"- Lignes apres nettoyage: {metrics.get('n_rows_after_cleaning', metrics.get('n_rows_training'))}",
        f"- Cibles: {', '.join(targets)}",
        f"- Meilleurs modeles (CV): `{json.dumps(metrics.get('best_model_by_target', {}), ensure_ascii=False)}`",
        f"- Metriques CV (meilleur modele): `{json.dumps(cv_best, ensure_ascii=False)}`",
        f"- Hold-out test: `{json.dumps(holdout, ensure_ascii=False)}`",
        "",
        "## Variables les plus influentes selon SHAP",
    ]
    for _, row in global_importance.head(12).iterrows():
        report.append(f"- `{row['feature']}`: {row['mean_abs_shap']:.4f}")

    report.extend([
        "",
        "## Recommandations",
        *_recommendations_from_importance(global_importance),
        "",
        "## Formulations candidates a prioriser",
    ])
    for _, row in best_rows.iterrows():
        matrix = row.get("polymer_matrix", row.get("feedstock", "unknown"))
        preds = {
            target: row.get(f"predicted_{target}")
            for target in targets
            if f"predicted_{target}" in row
        }
        report.append(f"- `{matrix}`: {json.dumps(preds, ensure_ascii=False)}")

    report.extend([
        "",
        "## Fichiers generes",
        f"- Importance SHAP: `{shap_csv}`",
        f"- Predictions: `{predictions_path}`",
    ])
    report_path.write_text("\n".join(report), encoding="utf-8")

    return json.dumps({
        "agent": "xai_shap",
        "report_path": str(report_path),
        "shap_importance_path": str(shap_csv),
    }, ensure_ascii=False)
