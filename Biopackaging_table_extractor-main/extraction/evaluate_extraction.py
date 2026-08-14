"""
Evaluate extraction-agent output against an expert-verified gold dataset.

Metrics:
  - Precision            = TP / (TP + FP)
  - Recall               = TP / (TP + FN)
  - F1-score             = 2 * P * R / (P + R)
  - Value Accuracy       = correctly_extracted / total_evaluated
                           (evaluated = gold non-null content fields)
  - Completeness         = (gold non-null AND pred non-null) / gold non-null
                           (presence coverage, regardless of exact match)
  - Hallucination Rate   = unsupported_extracted / total_extracted
                           (unsupported = gold-null pred OR incorrect pred)
  - Unit Accuracy        = correct unit fields / gold non-null unit fields
                           (*_raw_unit / *_std_unit)
  - Association Accuracy = correct formulation links / attempted associations
                           (pred value matches gold on same DOI: right vs wrong formulation)

Usage:
  ..\\..\\venv\\Scripts\\python.exe evaluate_extraction.py ^
      --gold "..\\output\\Finaldataset.xlsx" ^
      --pred "..\\output\\dataset_luna_merged_399_formulations.csv" ^
      --out-dir "..\\output\\reports"
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Always ignored (debug / admin — never scored as content quality).
ALWAYS_SKIP_COLUMNS = {
    "row_id",
    "_source_batch",
    "article_id",
    "article_id_original",
    "extraction_status",
    "field_confidence",
    "extraction_confidence",
    "dataset_quality_score",
    "unit_system_verified",
    "validation_status",
    "value_source",
    "is_control",
}

# Optional identity / provenance columns (toggled by --ignore-identity / --score-identity).
IDENTITY_COLUMNS = {
    "doi",
    "article_title",
    "year",
    "pdf_name",
    "source_page",
    "source_table_or_figure",
}

SKIP_SUFFIXES_ALWAYS = (
    "_confidence",
    "_value_source",
    "_n",
    "_std",
)

# Applied only when --ignore-identity is on.
IDENTITY_SKIP_SUFFIXES = (
    "_source_page",
    "_source_table_or_figure",
)

# Absolute / relative tolerance for numeric equality
ABS_TOL = 1e-6
REL_TOL = 0.01  # 1%


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0  # wrong + hallucinated
    fn: int = 0  # missing + wrong
    correct: int = 0
    evaluated: int = 0  # gold non-null
    extracted: int = 0  # pred non-null
    unsupported: int = 0  # hallucinated or wrong
    present_both: int = 0  # gold non-null AND pred non-null (completeness num)
    unit_correct: int = 0
    unit_evaluated: int = 0
    assoc_correct: int = 0
    assoc_attempted: int = 0  # pred value found somewhere on same DOI+field
    matched_rows: int = 0
    gold_only_rows: int = 0
    pred_only_rows: int = 0


@dataclass
class Metrics:
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]
    value_accuracy: Optional[float]
    completeness: Optional[float]
    hallucination_rate: Optional[float]
    unit_accuracy: Optional[float]
    association_accuracy: Optional[float]
    # aliases / counts
    field_accuracy: Optional[float]  # == value_accuracy
    tp: int
    fp: int
    fn: int
    correct: int
    evaluated: int
    extracted: int
    unsupported: int
    present_both: int
    unit_correct: int
    unit_evaluated: int
    assoc_correct: int
    assoc_attempted: int
    matched_rows: int
    gold_only_rows: int
    pred_only_rows: int
    n_gold_rows: int
    n_pred_rows: int
    n_fields: int


def is_unit_field(name: str) -> bool:
    return name.endswith("_raw_unit") or name.endswith("_std_unit") or name in {
        "water_vapor_metric",
        "oxygen_metric",
    }


def _safe_div(num: float, den: float) -> Optional[float]:
    if den == 0:
        return None
    return num / den


def _f1(p: Optional[float], r: Optional[float]) -> Optional[float]:
    if p is None or r is None:
        return None
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def load_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        df = pd.json_normalize(raw) if isinstance(raw, list) else pd.DataFrame([raw])
    else:
        raise ValueError(f"Unsupported format: {suffix} (use .xlsx/.csv/.json)")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_doi(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    s = str(value).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
    return s.strip().rstrip(".,;")


def normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    s = str(value).strip().lower()
    if s in {"", "none", "null", "nan", "n/a", "na", "-"}:
        return ""
    s = re.sub(r"\s+", " ", s)
    s = s.replace("–", "-").replace("—", "-")
    return s


def is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and normalize_text(value) == "":
        return True
    return False


def try_float(value: Any) -> Optional[float]:
    if is_empty(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    s = str(value).strip().replace(",", ".")
    s = re.sub(r"\s+", "", s)
    # strip trailing units sometimes left in cells
    m = re.match(r"^([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", s)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def values_equal(gold: Any, pred: Any) -> bool:
    if is_empty(gold) and is_empty(pred):
        return True
    if is_empty(gold) or is_empty(pred):
        return False

    g_num = try_float(gold)
    p_num = try_float(pred)
    if g_num is not None and p_num is not None:
        return math.isclose(g_num, p_num, rel_tol=REL_TOL, abs_tol=ABS_TOL)

    return normalize_text(gold) == normalize_text(pred)


def row_key(row: pd.Series) -> Tuple[str, str]:
    doi = normalize_doi(row.get("doi"))
    fid = normalize_text(row.get("formulation_id"))
    return doi, fid


def fallback_key(row: pd.Series) -> Tuple[str, str, str, str]:
    return (
        normalize_doi(row.get("doi")),
        normalize_text(row.get("polymer_matrix")),
        normalize_text(row.get("plasticizer_type")),
        normalize_text(row.get("feedstock")),
    )


def selectable_fields(
    gold: pd.DataFrame,
    pred: pd.DataFrame,
    ignore_identity: bool = True,
    extra_ignore: Optional[Iterable[str]] = None,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Score ONLY columns present in BOTH gold and pred.

    Expert-added columns that exist only in Finaldataset are excluded.
    Identity columns (doi, title, year, pdf, pages) are excluded when
    ignore_identity=True (default).
    """
    skip = set(ALWAYS_SKIP_COLUMNS)
    skipped_identity: List[str] = []
    if ignore_identity:
        skip |= set(IDENTITY_COLUMNS)
        skipped_identity = sorted(IDENTITY_COLUMNS)
    if extra_ignore:
        skip |= {c.strip() for c in extra_ignore if c and str(c).strip()}

    suffix_skip = list(SKIP_SUFFIXES_ALWAYS)
    if ignore_identity:
        suffix_skip.extend(IDENTITY_SKIP_SUFFIXES)

    gold_cols = [str(c) for c in gold.columns]
    pred_cols = set(str(c) for c in pred.columns)
    expert_only = sorted(c for c in gold_cols if c not in pred_cols)
    pred_only = sorted(c for c in pred.columns if str(c) not in set(gold_cols))

    fields: List[str] = []
    for c in gold_cols:
        if c not in pred_cols:
            continue
        if c in skip:
            continue
        if any(c.endswith(suf) for suf in suffix_skip):
            continue
        if ignore_identity and (c == "page" or c.endswith("_page") or "page_number" in c):
            continue
        fields.append(c)
    return fields, expert_only, pred_only, skipped_identity


def index_rows(df: pd.DataFrame) -> Dict[Tuple[str, str], int]:
    """Map (doi, formulation_id) -> first row index. Empty doi keys are skipped."""
    out: Dict[Tuple[str, str], int] = {}
    for i, row in df.iterrows():
        key = row_key(row)
        if not key[0] or not key[1]:
            continue
        if key not in out:
            out[key] = i
    return out


def index_fallback(df: pd.DataFrame) -> Dict[Tuple[str, str, str, str], int]:
    out: Dict[Tuple[str, str, str, str], int] = {}
    for i, row in df.iterrows():
        key = fallback_key(row)
        if not key[0]:
            continue
        if key not in out:
            out[key] = i
    return out


def align_rows(
    gold: pd.DataFrame, pred: pd.DataFrame
) -> Tuple[List[Tuple[Any, Any]], List[Any], List[Any]]:
    """Return (pairs of indices), gold_only indices, pred_only indices."""
    g_primary = index_rows(gold)
    p_primary = index_rows(pred)
    paired_g: set = set()
    paired_p: set = set()
    pairs: List[Tuple[Any, Any]] = []

    for key, gi in g_primary.items():
        if key in p_primary:
            pi = p_primary[key]
            pairs.append((gi, pi))
            paired_g.add(gi)
            paired_p.add(pi)

    # Fallback for remaining rows with DOI but weak formulation_id match
    g_fb = index_fallback(gold)
    p_fb = index_fallback(pred)
    for key, gi in g_fb.items():
        if gi in paired_g:
            continue
        if key in p_fb and p_fb[key] not in paired_p:
            pi = p_fb[key]
            pairs.append((gi, pi))
            paired_g.add(gi)
            paired_p.add(pi)

    gold_only = [i for i in gold.index if i not in paired_g]
    pred_only = [i for i in pred.index if i not in paired_p]
    return pairs, gold_only, pred_only


def score_field_pair(
    g_val: Any,
    p_val: Any,
    counts: Counts,
    per_field: Dict[str, Counts],
    field_name: str,
) -> None:
    fc = per_field.setdefault(field_name, Counts())
    g_empty = is_empty(g_val)
    p_empty = is_empty(p_val)
    unit = is_unit_field(field_name)

    if g_empty and p_empty:
        return

    if not p_empty:
        counts.extracted += 1
        fc.extracted += 1

    if not g_empty:
        counts.evaluated += 1
        fc.evaluated += 1
        if unit:
            counts.unit_evaluated += 1
            fc.unit_evaluated += 1

    if not g_empty and not p_empty:
        counts.present_both += 1
        fc.present_both += 1

    if not g_empty and not p_empty and values_equal(g_val, p_val):
        counts.tp += 1
        counts.correct += 1
        fc.tp += 1
        fc.correct += 1
        if unit:
            counts.unit_correct += 1
            fc.unit_correct += 1
        return

    if not g_empty and p_empty:
        counts.fn += 1
        fc.fn += 1
        return

    if g_empty and not p_empty:
        counts.fp += 1
        counts.unsupported += 1
        fc.fp += 1
        fc.unsupported += 1
        return

    # both present but wrong
    counts.fp += 1
    counts.fn += 1
    counts.unsupported += 1
    fc.fp += 1
    fc.fn += 1
    fc.unsupported += 1


def _gold_values_by_doi_field(
    gold: pd.DataFrame, fields: Sequence[str]
) -> Dict[Tuple[str, str], List[Tuple[Any, Any]]]:
    """(doi, field) -> list of (formulation_id, value) for non-empty gold cells."""
    out: Dict[Tuple[str, str], List[Tuple[Any, Any]]] = {}
    for _, row in gold.iterrows():
        doi = normalize_doi(row.get("doi"))
        if not doi:
            continue
        fid = normalize_text(row.get("formulation_id"))
        for f in fields:
            if is_unit_field(f):
                continue
            val = row.get(f)
            if is_empty(val):
                continue
            out.setdefault((doi, f), []).append((fid, val))
    return out


def score_association(
    doi: str,
    formulation_id: Any,
    field_name: str,
    p_val: Any,
    gold_index: Dict[Tuple[str, str], List[Tuple[Any, Any]]],
    counts: Counts,
    per_field: Dict[str, Counts],
) -> None:
    """
    If pred value appears on any gold formulation of the same DOI+field,
    count as an association attempt:
      - correct if it matches the linked formulation_id
      - wrong if it only matches another formulation on the same paper
    """
    if is_empty(p_val) or is_unit_field(field_name) or not doi:
        return
    candidates = gold_index.get((doi, field_name)) or []
    if not candidates:
        return

    fid = normalize_text(formulation_id)
    matched_any = False
    matched_correct = False
    for g_fid, g_val in candidates:
        if values_equal(g_val, p_val):
            matched_any = True
            if g_fid == fid:
                matched_correct = True
                break

    if not matched_any:
        return

    fc = per_field.setdefault(field_name, Counts())
    counts.assoc_attempted += 1
    fc.assoc_attempted += 1
    if matched_correct:
        counts.assoc_correct += 1
        fc.assoc_correct += 1


def evaluate(
    gold: pd.DataFrame,
    pred: pd.DataFrame,
    fields: Sequence[str],
) -> Tuple[Metrics, Dict[str, Metrics], pd.DataFrame]:
    pairs, gold_only, pred_only = align_rows(gold, pred)
    counts = Counts(
        matched_rows=len(pairs),
        gold_only_rows=len(gold_only),
        pred_only_rows=len(pred_only),
    )
    per_field_counts: Dict[str, Counts] = {f: Counts() for f in fields}
    mismatch_rows: List[Dict[str, Any]] = []
    gold_by_doi_field = _gold_values_by_doi_field(gold, fields)

    def record_mismatch(gi, pi, field_name, g_val, p_val, kind: str, doi: str = "", fid: Any = ""):
        mismatch_rows.append(
            {
                "gold_index": gi,
                "pred_index": pi,
                "doi": doi,
                "formulation_id": fid,
                "field": field_name,
                "kind": kind,
                "gold_value": None if is_empty(g_val) else g_val,
                "pred_value": None if is_empty(p_val) else p_val,
            }
        )

    for gi, pi in pairs:
        grow = gold.loc[gi]
        prow = pred.loc[pi]
        doi = normalize_doi(grow.get("doi") if "doi" in gold.columns else prow.get("doi"))
        fid = grow.get("formulation_id") if "formulation_id" in gold.columns else prow.get("formulation_id")
        for f in fields:
            g_val = grow.get(f)
            p_val = prow.get(f)
            score_field_pair(g_val, p_val, counts, per_field_counts, f)
            score_association(doi, fid, f, p_val, gold_by_doi_field, counts, per_field_counts)

            g_empty = is_empty(g_val)
            p_empty = is_empty(p_val)
            if g_empty and p_empty:
                continue
            if not g_empty and not p_empty and values_equal(g_val, p_val):
                continue
            if not g_empty and p_empty:
                record_mismatch(gi, pi, f, g_val, p_val, "missing", doi, fid)
            elif g_empty and not p_empty:
                record_mismatch(gi, pi, f, g_val, p_val, "hallucination", doi, fid)
            else:
                record_mismatch(gi, pi, f, g_val, p_val, "wrong", doi, fid)

    # Gold-only rows: all gold non-null fields are FN
    for gi in gold_only:
        grow = gold.loc[gi]
        doi = normalize_doi(grow.get("doi"))
        fid = grow.get("formulation_id")
        for f in fields:
            g_val = grow.get(f)
            if is_empty(g_val):
                continue
            counts.evaluated += 1
            counts.fn += 1
            per_field_counts[f].evaluated += 1
            per_field_counts[f].fn += 1
            if is_unit_field(f):
                counts.unit_evaluated += 1
                per_field_counts[f].unit_evaluated += 1
            record_mismatch(gi, None, f, g_val, None, "unmatched_gold", doi, fid)

    # Pred-only rows: hallucinations + association attempts
    for pi in pred_only:
        prow = pred.loc[pi]
        doi = normalize_doi(prow.get("doi"))
        fid = prow.get("formulation_id")
        for f in fields:
            p_val = prow.get(f)
            if is_empty(p_val):
                continue
            counts.extracted += 1
            counts.unsupported += 1
            counts.fp += 1
            per_field_counts[f].extracted += 1
            per_field_counts[f].unsupported += 1
            per_field_counts[f].fp += 1
            score_association(doi, fid, f, p_val, gold_by_doi_field, counts, per_field_counts)
            record_mismatch(None, pi, f, None, p_val, "unmatched_pred", doi, fid)

    def to_metrics(c: Counts) -> Metrics:
        p = _safe_div(c.tp, c.tp + c.fp)
        r = _safe_div(c.tp, c.tp + c.fn)
        value_acc = _safe_div(c.correct, c.evaluated)
        return Metrics(
            precision=p,
            recall=r,
            f1=_f1(p, r),
            value_accuracy=value_acc,
            completeness=_safe_div(c.present_both, c.evaluated),
            hallucination_rate=_safe_div(c.unsupported, c.extracted),
            unit_accuracy=_safe_div(c.unit_correct, c.unit_evaluated),
            association_accuracy=_safe_div(c.assoc_correct, c.assoc_attempted),
            field_accuracy=value_acc,
            tp=c.tp,
            fp=c.fp,
            fn=c.fn,
            correct=c.correct,
            evaluated=c.evaluated,
            extracted=c.extracted,
            unsupported=c.unsupported,
            present_both=c.present_both,
            unit_correct=c.unit_correct,
            unit_evaluated=c.unit_evaluated,
            assoc_correct=c.assoc_correct,
            assoc_attempted=c.assoc_attempted,
            matched_rows=c.matched_rows,
            gold_only_rows=c.gold_only_rows,
            pred_only_rows=c.pred_only_rows,
            n_gold_rows=len(gold),
            n_pred_rows=len(pred),
            n_fields=len(fields),
        )

    overall = to_metrics(counts)
    per_field_metrics = {f: to_metrics(per_field_counts[f]) for f in fields}
    mismatches = pd.DataFrame(mismatch_rows)
    return overall, per_field_metrics, mismatches


def metrics_to_dict(m: Metrics) -> Dict[str, Any]:
    d = asdict(m)
    for k in (
        "precision",
        "recall",
        "f1",
        "value_accuracy",
        "completeness",
        "hallucination_rate",
        "unit_accuracy",
        "association_accuracy",
        "field_accuracy",
    ):
        if d.get(k) is not None:
            d[k] = round(float(d[k]), 6)
    return d


def print_report(overall: Metrics, per_field: Dict[str, Metrics], top_n: int = 15) -> None:
    def pct(x: Optional[float]) -> str:
        return "n/a" if x is None else f"{100.0 * x:.2f}%"

    print("\n========== EXTRACTION EVALUATION ==========")
    print(f"Gold rows          : {overall.n_gold_rows}")
    print(f"Pred rows          : {overall.n_pred_rows}")
    print(f"Matched rows       : {overall.matched_rows}")
    print(f"Gold-only rows     : {overall.gold_only_rows}")
    print(f"Pred-only rows     : {overall.pred_only_rows}")
    print(f"Fields scored      : {overall.n_fields}")
    print("-------------------------------------------")
    print(f"Precision            : {pct(overall.precision)}  (TP={overall.tp}, FP={overall.fp})")
    print(f"Recall               : {pct(overall.recall)}  (TP={overall.tp}, FN={overall.fn})")
    print(f"F1-score             : {pct(overall.f1)}")
    print(
        f"Value Accuracy       : {pct(overall.value_accuracy)}  "
        f"(correct={overall.correct} / evaluated={overall.evaluated})"
    )
    print(
        f"Completeness         : {pct(overall.completeness)}  "
        f"(present_both={overall.present_both} / evaluated={overall.evaluated})"
    )
    print(
        f"Hallucination Rate   : {pct(overall.hallucination_rate)}  "
        f"(unsupported={overall.unsupported} / extracted={overall.extracted})"
    )
    print(
        f"Unit Accuracy        : {pct(overall.unit_accuracy)}  "
        f"(unit_correct={overall.unit_correct} / unit_evaluated={overall.unit_evaluated})"
    )
    print(
        f"Association Accuracy : {pct(overall.association_accuracy)}  "
        f"(assoc_correct={overall.assoc_correct} / assoc_attempted={overall.assoc_attempted})"
    )
    print("===========================================\n")

    ranked = sorted(
        ((f, m) for f, m in per_field.items() if (m.evaluated or 0) >= 5),
        key=lambda kv: (kv[1].f1 is None, kv[1].f1 if kv[1].f1 is not None else 1.0),
    )
    print(f"Lowest-F1 fields (min 5 gold values), top {top_n}:")
    for f, m in ranked[:top_n]:
        print(
            f"  {f:40s}  F1={pct(m.f1):>7s}  P={pct(m.precision):>7s}  "
            f"R={pct(m.recall):>7s}  ValAcc={pct(m.value_accuracy):>7s}  "
            f"Comp={pct(m.completeness):>7s}  Hall={pct(m.hallucination_rate):>7s}  "
            f"n_gold={m.evaluated}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare agent extraction vs expert-verified gold dataset"
    )
    parser.add_argument("--gold", required=True, help="Expert dataset (.xlsx/.csv/.json)")
    parser.add_argument("--pred", required=True, help="Agent extraction (.csv/.json/.xlsx)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory for metrics JSON + mismatch CSV (default: beside --pred)",
    )
    parser.add_argument(
        "--fields",
        default=None,
        help="Comma-separated field whitelist (default: all common scorable fields)",
    )
    parser.add_argument(
        "--ignore-identity",
        dest="ignore_identity",
        action="store_true",
        default=True,
        help="Ignore doi, article_title, year, pdf_name, page columns (DEFAULT)",
    )
    parser.add_argument(
        "--score-identity",
        dest="ignore_identity",
        action="store_false",
        help="Score doi, article_title, year, pdf_name, page columns",
    )
    parser.add_argument(
        "--ignore-cols",
        default=None,
        help="Extra comma-separated columns to ignore (in addition to defaults)",
    )
    parser.add_argument("--abs-tol", type=float, default=1e-6)
    parser.add_argument("--rel-tol", type=float, default=0.01)
    args = parser.parse_args()

    global ABS_TOL, REL_TOL
    ABS_TOL = float(args.abs_tol)
    REL_TOL = float(args.rel_tol)

    gold_path = Path(args.gold)
    pred_path = Path(args.pred)
    out_dir = Path(args.out_dir) if args.out_dir else pred_path.parent / "eval_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    gold = load_table(gold_path)
    pred = load_table(pred_path)

    extra_ignore = (
        [c.strip() for c in args.ignore_cols.split(",") if c.strip()]
        if args.ignore_cols
        else []
    )

    if args.fields:
        fields = [f.strip() for f in args.fields.split(",") if f.strip()]
        missing = [f for f in fields if f not in gold.columns or f not in pred.columns]
        if missing:
            raise SystemExit(f"Fields missing in gold/pred: {missing}")
        expert_only = sorted(c for c in gold.columns if c not in pred.columns)
        pred_only = sorted(c for c in pred.columns if c not in gold.columns)
        skipped_identity = sorted(IDENTITY_COLUMNS) if args.ignore_identity else []
        if args.ignore_identity:
            fields = [f for f in fields if f not in IDENTITY_COLUMNS and f not in ALWAYS_SKIP_COLUMNS]
        if extra_ignore:
            fields = [f for f in fields if f not in set(extra_ignore)]
    else:
        fields, expert_only, pred_only, skipped_identity = selectable_fields(
            gold,
            pred,
            ignore_identity=args.ignore_identity,
            extra_ignore=extra_ignore,
        )

    if not fields:
        raise SystemExit("No comparable fields found between gold and pred.")

    print(
        f"Scoring {len(fields)} shared content fields | "
        f"excluded expert-only={len(expert_only)} | "
        f"excluded pred-only={len(pred_only)}"
    )
    if args.ignore_identity:
        print(
            "  Identity ignored (--ignore-identity):",
            ", ".join(skipped_identity) or "(none)",
        )
    else:
        print("  Identity SCORED (--score-identity)")
    if extra_ignore:
        print("  Extra ignored (--ignore-cols):", ", ".join(extra_ignore))
    if expert_only:
        print("  Expert-only (NOT scored):", ", ".join(expert_only))

    overall, per_field, mismatches = evaluate(gold, pred, fields)
    print_report(overall, per_field)

    summary = {
        "gold": str(gold_path),
        "pred": str(pred_path),
        "column_policy": {
            "rule": "Only shared columns are scored. Expert-only columns never score. "
            "Identity/provenance columns are optional via --ignore-identity/--score-identity.",
            "ignore_identity": bool(args.ignore_identity),
            "always_ignored": sorted(ALWAYS_SKIP_COLUMNS),
            "identity_ignored": skipped_identity if args.ignore_identity else [],
            "extra_ignored": extra_ignore,
            "expert_only_excluded": expert_only,
            "pred_only_excluded": pred_only,
            "n_scored_fields": len(fields),
        },
        "definitions": {
            "precision": "TP / (TP + FP)",
            "recall": "TP / (TP + FN)",
            "f1": "2PR/(P+R)",
            "value_accuracy": "correctly_extracted / total_evaluated (gold non-null)",
            "completeness": "(gold non-null AND pred non-null) / gold non-null",
            "hallucination_rate": "unsupported_extracted / total_extracted "
            "(unsupported = gold-null pred OR incorrect pred)",
            "unit_accuracy": "correct unit fields / gold non-null unit fields "
            "(*_raw_unit, *_std_unit, water_vapor_metric, oxygen_metric)",
            "association_accuracy": "correct formulation links / association attempts "
            "(pred value found on same DOI: right vs wrong formulation_id)",
        },
        "overall": metrics_to_dict(overall),
        "per_field": {f: metrics_to_dict(m) for f, m in per_field.items()},
    }

    metrics_path = out_dir / "extraction_eval_metrics.json"
    mismatches_path = out_dir / "extraction_eval_mismatches.csv"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    mismatches.to_csv(mismatches_path, index=False, encoding="utf-8")

    # Compact per-field CSV
    rows = []
    for f, m in per_field.items():
        d = metrics_to_dict(m)
        d["field"] = f
        rows.append(d)
    pd.DataFrame(rows).sort_values(
        by=["f1", "evaluated"], ascending=[True, False], na_position="last"
    ).to_csv(out_dir / "extraction_eval_per_field.csv", index=False, encoding="utf-8")

    print(f"Wrote {metrics_path}")
    print(f"Wrote {mismatches_path}")
    print(f"Wrote {out_dir / 'extraction_eval_per_field.csv'}")


if __name__ == "__main__":
    main()
