from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

_DEFAULT = Path(__file__).with_name("query_presets.yaml")

def load_preset(preset_id: Optional[str] = "default", path: Optional[Path] = None) -> Dict[str, Any]:
    pid = (preset_id or "default").strip()
    data = yaml.safe_load((path or _DEFAULT).read_text(encoding="utf-8")) or []
    for row in data:
        if str(row.get("id")) == pid:
            return {
                "id": row["id"],
                "query": row["query"],
                "scholar_query": row.get("scholar_query") or row["query"],
                "year_from": row.get("year_from"),
                "year_to": row.get("year_to"),
                "max_results": int(row.get("max_results") or 100),
            }
    raise KeyError(f"Unknown preset_id: {pid}")
