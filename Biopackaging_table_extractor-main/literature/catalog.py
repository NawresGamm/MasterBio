from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

CATALOG_FIELDS = [
    "title",
    "authors",
    "year",
    "doi",
    "venue",
    "abstract",
    "source",
    "oa_status",
    "pdf_path",
    "preset_id",
    "doc_type",
]


def write_catalog(records: List[Dict[str, Any]], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "catalog.csv"
    jsonl_path = out_dir / "catalog.jsonl"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CATALOG_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow({k: record.get(k) for k in CATALOG_FIELDS})

    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in records:
            line = {k: record.get(k) for k in CATALOG_FIELDS}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    return csv_path, jsonl_path


def append_paywalled(record: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {k: record.get(k) for k in CATALOG_FIELDS}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
