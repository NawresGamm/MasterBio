"""Model benchmarking, cross-validation, and per-target training."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from prediction.ml_preprocessing import feature_columns_for_training, impute_features
from shared.agentic_config import GROUP_KEY_COLUMN


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """Primary regression metrics: R2, MAE, RMSE, MAPE, NRMSE, NMAE."""
    y_true = pd.to_numeric(pd.Series(y_true), errors="coerce")
    y_pred = pd.to_numeric(pd.Series(y_pred), errors="coerce")
    valid = y_true.notna() & y_pred.notna()
    yt = y_true.loc[valid].to_numpy(dtype=float)
    yp = y_pred.loc[valid].to_numpy(dtype=float)
    if len(yt) == 0:
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "mape": float("nan"),
            "nrmse": float("nan"),
            "nmae": float("nan"),
            "n": 0,
        }
    mae = float(mean_absolute_error(yt, yp))
    rmse = _rmse(yt, yp)
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 else float("nan")
    try:
        mape = float(mean_absolute_percentage_error(yt, yp))
    except Exception:
        mape = float("nan")
    y_range = float(np.nanmax(yt) - np.nanmin(yt))
    y_std = float(np.nanstd(yt, ddof=1)) if len(yt) > 1 else float("nan")
    nrmse = rmse / y_range if y_range > 0 else float("nan")
    nmae = mae / y_range if y_range > 0 else float("nan")
    nrmse_std = rmse / y_std if y_std and y_std > 0 else float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "nrmse": nrmse,
        "nmae": nmae,
        "nrmse_std": nrmse_std,
        "n": int(len(yt)),
    }


LOG_TRANSFORM_TARGETS = {"wvp_normalized", "wvtr_normalized"}


def prepare_log_target(y: pd.Series, eps: float = 1e-12) -> pd.Series:
    """log10(y) for positive vapor targets."""
    y = pd.to_numeric(y, errors="coerce")
    out = y.copy()
    pos = y.notna() & (y > 0)
    out.loc[pos] = np.log10(y.loc[pos].astype(float) + eps)
    out.loc[~pos] = np.nan
    return out


def inverse_log_target(y_log: np.ndarray | pd.Series) -> np.ndarray:
    return np.power(10.0, np.asarray(y_log, dtype=float))


def _tertile_bins(y: pd.Series) -> np.ndarray:
    """Bin edges for low/mid/high classes from training target distribution."""
    y = pd.to_numeric(y, errors="coerce").dropna()
    if len(y) < 3:
        return np.array([-np.inf, np.inf])
    q1, q2 = np.quantile(y, [1 / 3, 2 / 3])
    # Guarantee strictly increasing edges
    edges = [-np.inf, float(q1), float(q2), np.inf]
    for i in range(1, len(edges) - 1):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-9
    return np.asarray(edges, dtype=float)


def _to_classes(y: np.ndarray | pd.Series, bins: np.ndarray) -> np.ndarray:
    y = np.asarray(pd.to_numeric(y, errors="coerce"), dtype=float)
    return np.digitize(y, bins[1:-1], right=True)


def classification_metrics_from_regression(
    y_true,
    y_pred,
    bins: np.ndarray | None = None,
    rel_tol: float = 0.20,
) -> Dict[str, float]:
    """
    Precision / Recall / F1 for regression via:
      1) tertile classes (low/mid/high) — macro averages
      2) binary 'acceptable' if relative error <= rel_tol
    """
    y_true = pd.to_numeric(pd.Series(y_true), errors="coerce")
    y_pred = pd.to_numeric(pd.Series(y_pred), errors="coerce")
    valid = y_true.notna() & y_pred.notna()
    yt = y_true.loc[valid].to_numpy(dtype=float)
    yp = y_pred.loc[valid].to_numpy(dtype=float)
    if len(yt) == 0:
        return {
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "precision_within_tol": float("nan"),
            "recall_within_tol": float("nan"),
            "f1_within_tol": float("nan"),
            "rel_tol": rel_tol,
            "n_classes": 0,
        }

    if bins is None:
        bins = _tertile_bins(pd.Series(yt))
    yt_c = _to_classes(yt, bins)
    yp_c = _to_classes(yp, bins)
    labels = sorted(set(yt_c.tolist()) | set(yp_c.tolist()))

    # Binary acceptability: prediction close enough to truth
    denom = np.maximum(np.abs(yt), 1e-9)
    ok = (np.abs(yp - yt) / denom) <= rel_tol
    within = float(ok.mean()) if len(ok) else float("nan")

    return {
        "precision": float(
            precision_score(yt_c, yp_c, labels=labels, average="macro", zero_division=0)
        ),
        "recall": float(
            recall_score(yt_c, yp_c, labels=labels, average="macro", zero_division=0)
        ),
        "f1": float(f1_score(yt_c, yp_c, labels=labels, average="macro", zero_division=0)),
        "precision_within_tol": within,
        "recall_within_tol": within,
        "f1_within_tol": within,
        "rel_tol": rel_tol,
        "n_classes": int(len(labels)),
        "bin_edges": [None if np.isinf(b) else float(b) for b in bins.tolist()],
    }


def build_sklearn_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def _model_candidates() -> Dict[str, Callable[[], Any]]:
    candidates: Dict[str, Callable[[], Any]] = {
        "linear_regression": lambda: LinearRegression(),
        "ridge": lambda: Ridge(alpha=1.0),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=1
        ),
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=300, random_state=42, n_jobs=1
        ),
        "gradient_boosting": lambda: GradientBoostingRegressor(random_state=42),
        "svr": lambda: SVR(kernel="rbf", C=10.0, epsilon=0.1),
    }
    try:
        from xgboost import XGBRegressor

        candidates["xgboost"] = lambda: XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor

        candidates["lightgbm"] = lambda: LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
    except ImportError:
        pass
    return candidates


def _param_grids(full: bool = True) -> Dict[str, Dict[str, List[Any]]]:
    """Hyperparameter grids for GridSearchCV (keys = Pipeline step `regressor__*`)."""
    if full:
        return {
            "ridge": {
                "regressor__alpha": [0.1, 1.0, 10.0, 100.0],
            },
            "random_forest": {
                "regressor__n_estimators": [100, 300, 500],
                "regressor__max_depth": [None, 10, 20],
                "regressor__min_samples_leaf": [1, 2],
            },
            "extra_trees": {
                "regressor__n_estimators": [100, 300, 500],
                "regressor__max_depth": [None, 10, 20],
                "regressor__min_samples_leaf": [1, 2],
            },
            "gradient_boosting": {
                "regressor__n_estimators": [100, 300],
                "regressor__max_depth": [3, 5],
                "regressor__learning_rate": [0.01, 0.05, 0.1],
            },
            "svr": {
                "regressor__C": [1.0, 10.0, 100.0],
                "regressor__epsilon": [0.05, 0.1, 0.2],
                "regressor__gamma": ["scale", "auto"],
            },
            "xgboost": {
                "regressor__n_estimators": [100, 300, 500],
                "regressor__max_depth": [3, 5, 7],
                "regressor__learning_rate": [0.01, 0.05, 0.1],
                "regressor__subsample": [0.7, 0.9, 1.0],
            },
            "lightgbm": {
                "regressor__n_estimators": [100, 300, 500],
                "regressor__max_depth": [3, 5, 7],
                "regressor__learning_rate": [0.01, 0.05, 0.1],
                "regressor__subsample": [0.7, 0.9, 1.0],
            },
            "catboost": {
                "regressor__iterations": [200, 500],
                "regressor__depth": [4, 6, 8],
                "regressor__learning_rate": [0.01, 0.05, 0.1],
            },
        }
    # Fast grids for quick iteration
    return {
        "ridge": {"regressor__alpha": [1.0, 10.0]},
        "random_forest": {
            "regressor__n_estimators": [200, 400],
            "regressor__max_depth": [None, 12],
        },
        "extra_trees": {
            "regressor__n_estimators": [200, 400],
            "regressor__max_depth": [None, 12],
        },
        "gradient_boosting": {
            "regressor__n_estimators": [100, 300],
            "regressor__learning_rate": [0.05, 0.1],
        },
        "svr": {"regressor__C": [1.0, 10.0], "regressor__epsilon": [0.1]},
        "xgboost": {
            "regressor__n_estimators": [100, 300],
            "regressor__max_depth": [3, 5],
            "regressor__learning_rate": [0.05, 0.1],
            "regressor__subsample": [0.9, 1.0],
        },
        "lightgbm": {
            "regressor__n_estimators": [100, 300],
            "regressor__max_depth": [3, 5],
            "regressor__learning_rate": [0.05, 0.1],
        },
        "catboost": {
            "regressor__iterations": [200, 400],
            "regressor__depth": [4, 6],
            "regressor__learning_rate": [0.05, 0.1],
        },
    }


class _FeatureImputer(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y=None):
        self.numeric_cols_ = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        self.cat_cols_ = [c for c in X.columns if c not in self.numeric_cols_]
        if self.numeric_cols_:
            self.num_imputer_ = SimpleImputer(strategy="median").fit(X[self.numeric_cols_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        if self.numeric_cols_:
            out[self.numeric_cols_] = self.num_imputer_.transform(out[self.numeric_cols_])
        for col in self.cat_cols_:
            s = out[col].astype("string")
            mode = s.mode(dropna=True)
            fill = str(mode.iloc[0]) if len(mode) else "Unknown"
            out[col] = s.fillna(fill)
        return out


class _CatBoostRegressorStep(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate

    def fit(self, X: pd.DataFrame, y):
        from catboost import CatBoostRegressor

        numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        cat_features = [c for c in X.columns if c not in numeric_cols]
        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            cat_features=cat_features or None,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(X)


def _catboost_pipeline() -> Optional[Pipeline]:
    try:
        from catboost import CatBoostRegressor  # noqa: F401
    except ImportError:
        return None
    return Pipeline([
        ("impute", _FeatureImputer()),
        ("regressor", _CatBoostRegressorStep()),
    ])


def _group_cv(groups: pd.Series, n_splits: int = 5) -> Tuple[GroupKFold, int]:
    n_groups = int(groups.nunique())
    n_splits = max(2, min(n_splits, n_groups, len(groups)))
    if n_groups < 2:
        raise ValueError(f"Pas assez de groupes pour GroupKFold (groups={n_groups})")
    return GroupKFold(n_splits=n_splits), n_splits


def tune_model_grid_search(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    param_grid: Dict[str, List[Any]],
    n_splits: int = 5,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """GridSearchCV with GroupKFold; returns best pipeline + search summary."""
    cv, n_splits = _group_cv(groups, n_splits=n_splits)
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    gs.fit(X, y, groups=groups)
    best_rmse = float(-gs.best_score_)
    return gs.best_estimator_, {
        "best_params": {k: (None if v is None else v) for k, v in gs.best_params_.items()},
        "best_cv_rmse": best_rmse,
        "n_candidates": int(len(gs.cv_results_["params"])),
        "n_folds": int(n_splits),
        "tuned": True,
    }


def evaluate_model_cv(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None = None,
    n_splits: int = 5,
    *,
    log_space: bool = False,
    secondary_class_metrics: bool = False,
) -> Dict[str, float]:
    """GroupKFold CV with primary regression metrics (R2/MAE/RMSE/MAPE/NRMSE/NMAE)."""
    y = pd.to_numeric(y, errors="coerce")
    valid = y.notna()
    Xv, yv = X.loc[valid], y.loc[valid]
    if groups is None:
        g = pd.Series(Xv.index.astype(str), index=Xv.index)
    else:
        g = groups.loc[valid].astype("string").fillna("unknown_group")

    n_groups = int(g.nunique())
    n_splits = min(n_splits, n_groups, len(yv))
    n_splits = max(2, n_splits)
    if n_groups < 2 or len(yv) < n_splits:
        raise ValueError(
            f"Pas assez de groupes/échantillons pour GroupKFold "
            f"(n={len(yv)}, groups={n_groups})"
        )

    cv = GroupKFold(n_splits=n_splits)
    fold_metrics: List[Dict[str, float]] = []
    secondary: Dict[str, List[float]] = {
        "precision": [], "recall": [], "f1": [], "f1_within_tol": []
    }

    for train_idx, test_idx in cv.split(Xv, yv, groups=g):
        pipe = clone(model)
        X_tr, X_te = Xv.iloc[train_idx], Xv.iloc[test_idx]
        y_tr, y_te = yv.iloc[train_idx], yv.iloc[test_idx]
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)

        if log_space:
            # Metrics on original scale after inverse log10
            yt_orig = inverse_log_target(y_te)
            yp_orig = inverse_log_target(pred)
            m = regression_metrics(yt_orig, yp_orig)
            m_log = regression_metrics(y_te, pred)
            m["r2_log"] = m_log["r2"]
            m["rmse_log"] = m_log["rmse"]
            m["mae_log"] = m_log["mae"]
        else:
            m = regression_metrics(y_te, pred)

        fold_metrics.append(m)

        if secondary_class_metrics:
            bins = _tertile_bins(y_tr if not log_space else pd.Series(inverse_log_target(y_tr)))
            y_te_eval = y_te if not log_space else pd.Series(yt_orig, index=y_te.index)
            pred_eval = pred if not log_space else yp_orig
            clf = classification_metrics_from_regression(y_te_eval, pred_eval, bins=bins)
            secondary["precision"].append(clf["precision"])
            secondary["recall"].append(clf["recall"])
            secondary["f1"].append(clf["f1"])
            secondary["f1_within_tol"].append(clf["f1_within_tol"])

    def _mean_key(key: str) -> float:
        vals = [m[key] for m in fold_metrics if key in m and m[key] == m[key]]
        return float(np.nanmean(vals)) if vals else float("nan")

    def _std_key(key: str) -> float:
        vals = [m[key] for m in fold_metrics if key in m and m[key] == m[key]]
        return float(np.nanstd(vals)) if len(vals) > 1 else 0.0

    out: Dict[str, Any] = {
        "mae": _mean_key("mae"),
        "rmse": _mean_key("rmse"),
        "r2": _mean_key("r2"),
        "mape": _mean_key("mape"),
        "nrmse": _mean_key("nrmse"),
        "nmae": _mean_key("nmae"),
        "nrmse_std": _mean_key("nrmse_std"),
        "mae_std": _std_key("mae"),
        "rmse_std": _std_key("rmse"),
        "r2_std": _std_key("r2"),
        "n_samples": int(len(yv)),
        "n_groups": n_groups,
        "n_folds": int(n_splits),
        "cv_strategy": "GroupKFold",
        "log_space": bool(log_space),
    }
    if log_space:
        out["r2_log"] = _mean_key("r2_log")
        out["rmse_log"] = _mean_key("rmse_log")
        out["mae_log"] = _mean_key("mae_log")
    if secondary_class_metrics:
        out["secondary_class_metrics"] = {
            k: float(np.nanmean(v)) if v else float("nan") for k, v in secondary.items()
        }
    return out


def holdout_metrics(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_train_for_bins: pd.Series | None = None,
    rel_tol: float = 0.20,
    *,
    log_space: bool = False,
    secondary_class_metrics: bool = False,
) -> Dict[str, float]:
    y_test = pd.to_numeric(y_test, errors="coerce")
    valid = y_test.notna()
    X_test = X_test.loc[valid]
    y_test = y_test.loc[valid]
    if len(y_test) == 0:
        return regression_metrics([], [])
    pred = model.predict(X_test)
    if log_space:
        yt = inverse_log_target(y_test)
        yp = inverse_log_target(pred)
        out = regression_metrics(yt, yp)
        out_log = regression_metrics(y_test, pred)
        out["r2_log"] = out_log["r2"]
        out["rmse_log"] = out_log["rmse"]
        out["mae_log"] = out_log["mae"]
        out["log_space"] = True
    else:
        out = regression_metrics(y_test, pred)
        out["log_space"] = False
        yt, yp = y_test, pred

    if secondary_class_metrics:
        bins = _tertile_bins(
            y_train_for_bins if y_train_for_bins is not None else pd.Series(yt)
        )
        clf = classification_metrics_from_regression(yt, yp, bins=bins, rel_tol=rel_tol)
        out["secondary_class_metrics"] = {
            "precision": clf["precision"],
            "recall": clf["recall"],
            "f1": clf["f1"],
            "f1_within_tol": clf["f1_within_tol"],
            "rel_tol": rel_tol,
        }
    return out


def benchmark_target(
    df: pd.DataFrame,
    target: str,
    n_splits: int = 5,
    tune: bool = True,
    full_grid: bool = True,
    models: Optional[List[str]] = None,
    log_transform: bool | None = None,
) -> Tuple[str, Pipeline, Dict[str, Any]]:
    """Benchmark / train models for one target.

    ``models`` defaults to ``["catboost"]``. Pass ``["all"]`` or a list of
    names (e.g. ``["xgboost","random_forest"]``) to compare others.

    For WVP/WVTR, ``log_transform`` defaults to True (train on log10(y),
    report metrics on original scale after inverse).
    """
    features = feature_columns_for_training(df, target=target)
    work = impute_features(df, features).copy()
    # Coerce BEFORE dropna — expert CSV often has "12.5 ± 0.3" / mixed types.
    work[target] = pd.to_numeric(work[target], errors="coerce")
    train_df = work.dropna(subset=[target]).copy()
    if len(train_df) < 8:
        raise ValueError(f"Pas assez de lignes avec `{target}`: {len(train_df)}")

    use_log = (
        log_transform
        if log_transform is not None
        else (target in LOG_TRANSFORM_TARGETS)
    )
    X = train_df[features]
    y_raw = train_df[target].astype(float)
    if use_log:
        y = prepare_log_target(y_raw)
        train_df = train_df.loc[y.notna()].copy()
        X = train_df[features]
        y = y.loc[train_df.index]
        if len(train_df) < 8:
            raise ValueError(
                f"Pas assez de lignes positives pour log10(`{target}`): {len(train_df)}"
            )
    else:
        y = y_raw

    if GROUP_KEY_COLUMN in train_df.columns:
        groups = train_df[GROUP_KEY_COLUMN]
    else:
        groups = pd.Series(train_df.index.astype(str), index=train_df.index)

    wanted = models or ["catboost"]
    if "all" in wanted:
        wanted_set = None  # all available
    else:
        wanted_set = {m.lower() for m in wanted}

    results: Dict[str, Dict[str, Any]] = {}
    best_name = ""
    best_rmse = float("inf")
    best_model: Optional[Pipeline] = None
    grids = _param_grids(full=full_grid) if tune else {}

    def _want(name: str) -> bool:
        return wanted_set is None or name in wanted_set

    def _run_one(name: str, pipe: Pipeline) -> None:
        nonlocal best_name, best_rmse, best_model
        tune_info: Dict[str, Any] = {"tuned": False}
        model_pipe = pipe
        if tune and name in grids:
            model_pipe, tune_info = tune_model_grid_search(
                pipe, X, y, groups=groups, param_grid=grids[name], n_splits=n_splits
            )
        metrics = evaluate_model_cv(
            model_pipe, X, y, groups=groups, n_splits=n_splits, log_space=use_log
        )
        metrics.update(tune_info)
        results[name] = metrics
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_name = name
            best_model = model_pipe

    for name, factory in _model_candidates().items():
        if not _want(name):
            continue
        reg = factory()
        pipe = Pipeline([
            ("preprocessor", build_sklearn_preprocessor(X)),
            ("regressor", reg),
        ])
        try:
            _run_one(name, pipe)
        except Exception as exc:
            results[name] = {"error": str(exc)}

    if _want("catboost"):
        cat_pipe = _catboost_pipeline()
        if cat_pipe is None:
            results["catboost"] = {
                "error": "catboost non installe (pip install catboost)"
            }
        else:
            try:
                _run_one("catboost", cat_pipe)
            except Exception as exc:
                results["catboost"] = {"error": str(exc)}

    if best_model is None:
        raise RuntimeError(
            f"Aucun modele n'a pu etre entraine pour `{target}`. "
            f"Demandes={wanted}; resultats={ {k: v.get('error', 'ok') for k, v in results.items()} }"
        )

    fitted = clone(best_model)
    fitted.fit(X, y)
    summary = {
        "target": target,
        "best_model": best_name,
        "best_params": results[best_name].get("best_params"),
        "cv_metrics_all_models": results,
        "cv_best": results[best_name],
        "n_training_rows": int(len(train_df)),
        "n_training_groups": int(groups.nunique()),
        "features": features,
        "cv_strategy": "GroupKFold",
        "grid_search": bool(tune),
        "full_grid": bool(full_grid) if tune else False,
        "models_requested": wanted,
        "log_transform": bool(use_log),
    }
    return best_name, fitted, summary


def _cli() -> None:
    import argparse

    from prediction.cli_output import print_training_metrics
    from prediction.ml_preprocessing import feature_columns_for_training, impute_features, preprocess_for_ml
    from shared.agentic_config import PREDICTION_TARGETS, latest_dataset_path

    parser = argparse.ArgumentParser(description="Etape 2 seule : benchmark CV sur une cible")
    parser.add_argument("--dataset", default=None)
    parser.add_argument(
        "--target",
        default="tensile_strength_mpa",
        choices=list(PREDICTION_TARGETS),
    )
    parser.add_argument(
        "--no-grid-search",
        action="store_true",
        help="Desactiver GridSearchCV (hyperparams par defaut)",
    )
    parser.add_argument(
        "--fast-grid",
        action="store_true",
        help="Grille reduite (plus rapide)",
    )
    parser.add_argument(
        "--models",
        default="catboost",
        help="catboost (defaut), all, ou liste: ridge,xgboost,...",
    )
    args = parser.parse_args()
    path = args.dataset or str(latest_dataset_path())
    if not path:
        raise SystemExit("Aucun dataset dans output/.")
    df, _ = preprocess_for_ml(pd.read_csv(path))
    features = feature_columns_for_training(df, target=args.target)
    work = impute_features(df, features).copy()
    work[args.target] = pd.to_numeric(work[args.target], errors="coerce")
    sub = work.dropna(subset=[args.target])
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    best_name, _, summary = benchmark_target(
        sub,
        args.target,
        n_splits=5,
        tune=not args.no_grid_search,
        full_grid=not args.fast_grid,
        models=model_list,
    )
    metrics = {
        "targets": [args.target],
        "best_model_by_target": {args.target: best_name},
        "cv_best": {args.target: summary["cv_best"]},
        "cv_all_models": {args.target: summary["cv_metrics_all_models"]},
        "holdout_test": {},
        "cv_strategy": "GroupKFold",
        "grid_search": not args.no_grid_search,
        "best_params_by_target": {args.target: summary.get("best_params")},
    }
    print_training_metrics(metrics)


if __name__ == "__main__":
    _cli()
