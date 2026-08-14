from __future__ import annotations
from typing import Any, Dict, List, Optional

def normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi or not str(doi).strip():
        return None
    d = str(doi).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix):]
    return d.strip() or None

def dedupe_by_doi(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for r in records:
        nd = normalize_doi(r.get("doi"))
        if nd is None:
            out.append(r)
            continue
        if nd in seen:
            continue
        seen.add(nd)
        rr = dict(r)
        rr["doi"] = nd
        out.append(rr)
    return out
