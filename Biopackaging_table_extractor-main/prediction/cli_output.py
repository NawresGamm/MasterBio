"""Human-readable console output for the ML pipeline."""

from __future__ import annotations

from typing import Any, Dict

from shared.agentic_config import HIGH_MISSING_THRESHOLD


def _section(title: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def print_preprocessing_report(report: Dict[str, Any], features: list[str]) -> None:
    _section("1. NETTOYAGE & FEATURE ENGINEERING")
    print(f"Lignes brutes              : {report.get('rows_raw')}")
    print(f"Lignes apres nettoyage     : {report.get('rows_after_cleaning')}")
    print(f"Doublons supprimes         : {report.get('duplicate_rows_removed')}")
    print(f"Outliers auto-supprimes    : {report.get('outlier_rows_removed', 0)} (desactive)")
    print(f"Outliers flagges (review)  : {report.get('outlier_rows_flagged', 0)}")
    admin = report.get("dropped_admin_columns") or []
    sparse = report.get("dropped_high_missing_columns") or []
    print(f"\nColonnes admin supprimees ({len(admin)}):")
    for col in admin:
        print(f"  - {col}")
    print(f"\nColonnes sparses / dosages peu renseignes supprimees ({len(sparse)}):")
    print(f"(seuil missing >{int(HIGH_MISSING_THRESHOLD * 100)}% + FRAP/TPC/DPPH/ABTS/...)")
    assays = [c for c in sparse if any(s.lower() in c.lower() for s in ("frap", "tpc", "dpph", "abts", "orac", "teac"))]
    if assays:
        print(f"  dont dosages antioxydants: {', '.join(assays)}")
    for col in sparse:
        print(f"  - {col}")

    norm = report.get("material_normalization") or {}
    if norm.get("columns"):
        _section("1b. NORMALISATION MATIERES / ADDITIFS")
        for col, info in norm["columns"].items():
            print(
                f"{col}: {info['values_changed']} valeurs modifiees, "
                f"uniques {info['unique_before']} -> {info['unique_after']}"
            )
        for ex in norm.get("examples") or []:
            print(f"  ex. [{ex['column']}] {ex['before']!r} -> {ex['after']!r}")
        if norm.get("alias_file"):
            print(f"\nAlias personnalises: {norm['alias_file']}")

    units = report.get("unit_normalization") or {}
    if units:
        _section("1c. NORMALISATION UNITES (MPa, mm, C, h, ...)")
        print(f"Lignes avec conversion : {units.get('rows_with_unit_conversion')}")
        by_field = units.get("conversions_by_field") or {}
        for field, n in sorted(by_field.items(), key=lambda kv: -kv[1]):
            print(f"  {field}: {n} conversion(s)")

    vapor = report.get("vapor_normalization") or {}
    if vapor:
        _section("1d. WVP / WVTR (datasets separes)")
        print(f"WVP normalise  : {vapor.get('wvp_normalized_n')}  [{vapor.get('wvp_canonical_unit')}]")
        print(f"WVTR normalise : {vapor.get('wvtr_normalized_n')}  [{vapor.get('wvtr_canonical_unit')}]")

    rare = report.get("rare_category_collapse") or {}
    if rare.get("columns"):
        _section("1e. CATEGORIES RARES -> Other")
        for col, info in rare["columns"].items():
            print(
                f"  {col}: {info.get('rare_levels', 0)} niveaux rares, "
                f"uniques -> {info.get('unique_after')}"
            )

    if report.get("target_counts"):
        print("\nComptes cibles apres cleaning:")
        for t, n in report["target_counts"].items():
            print(f"  {t}: {n}")
    if report.get("n_groups") is not None:
        print(f"Groupes article (_ml_group): {report.get('n_groups')}")

    std_kept = [c for c in features if c.endswith("_std_value")]
    if std_kept:
        print(f"\nColonnes *_std_value conservees ({len(std_kept)}): {', '.join(std_kept)}")

    print(f"\nFeatures retenues ({len(features)}):")
    for col in features:
        print(f"  - {col}")


def _fmt_reg(m: Dict[str, Any]) -> str:
    return (
        f"R2={m.get('r2', float('nan')):.3f}  "
        f"MAE={m.get('mae', float('nan')):.3f}  "
        f"RMSE={m.get('rmse', float('nan')):.3f}  "
        f"MAPE={m.get('mape', float('nan')):.3f}  "
        f"NRMSE={m.get('nrmse', float('nan')):.3f}  "
        f"NMAE={m.get('nmae', float('nan')):.3f}"
    )


def print_training_metrics(metrics: Dict[str, Any]) -> None:
    _section("2. BENCHMARK REGRESSION (GroupKFold) — R2 / MAE / RMSE / MAPE / NRMSE / NMAE")
    print(f"Strategie CV      : {metrics.get('cv_strategy', 'GroupKFold')}")
    print(f"Strategie holdout : {metrics.get('holdout_strategy', 'GroupShuffleSplit')}")
    print(f"Grid search       : {metrics.get('grid_search', False)}")
    print(f"Modeles           : {metrics.get('models_requested', ['catboost'])}")
    print("(Precision/Recall/F1 = analyse secondaire optionnelle, pas pour juger la regression)")
    for target in metrics.get("targets", []):
        print(f"\n--- Cible: {target} ---")
        sizes = (metrics.get("dataset_sizes") or {}).get(target) or {}
        if sizes:
            print(
                f"Dataset: n={sizes.get('n_rows')}  groups={sizes.get('n_groups')}  "
                f"split={sizes.get('strategy')}"
            )
        best = metrics.get("best_model_by_target", {}).get(target, "?")
        cv = metrics.get("cv_best", {}).get(target, {})
        print(f"Meilleur modele : {best}")
        if cv.get("log_space") or (metrics.get("cv_best") or {}).get(target, {}).get("log_transform"):
            print("  Transform     : log10(target) a l'entrainement (metriques en echelle d'origine)")
        best_params = (metrics.get("best_params_by_target") or {}).get(target) or cv.get("best_params")
        if best_params:
            print(f"  Best params   : {best_params}")
        if cv and "error" not in cv:
            print(f"  CV  : {_fmt_reg(cv)}")
            if "r2_log" in cv:
                print(
                    f"  CV(log space): R2={cv.get('r2_log', float('nan')):.3f}  "
                    f"RMSE={cv.get('rmse_log', float('nan')):.3f}"
                )
            print(f"  n={cv.get('n_samples')}, groups={cv.get('n_groups')}")
        all_models = metrics.get("cv_all_models", {}).get(target, {})
        print("  Tous les modeles :")
        for name, m in sorted(all_models.items()):
            if "error" in m:
                print(f"    {name:20s} ERREUR: {m['error']}")
            else:
                tuned = " [tuned]" if m.get("tuned") else ""
                print(f"    {name:20s} {_fmt_reg(m)}{tuned}")

    _section("3. HOLD-OUT TEST (GroupShuffleSplit ~20%)")
    for target, h in (metrics.get("holdout_test") or {}).items():
        print(f"{target}: {_fmt_reg(h)}")

    _section("4. FICHIERS GENERES")
    print("(voir le JSON final pour les chemins complets)")
