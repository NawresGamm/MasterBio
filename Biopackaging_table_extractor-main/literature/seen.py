from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Set

from literature.dedupe import normalize_doi

SEEN_FILENAME = "seen_dois.json"


def seen_path(out_dir: Path) -> Path:
    return Path(out_dir) / SEEN_FILENAME


def _as_seen_key(value: object) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.startswith("title:"):
        return s.lower()
    return normalize_doi(s)


def load_seen_dois(out_dir: Path) -> Set[str]:
    path = seen_path(out_dir)
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    if isinstance(data, dict):
        dois = data.get("dois", [])
    elif isinstance(data, list):
        dois = data
    else:
        return set()
    out: Set[str] = set()
    for d in dois:
        key = _as_seen_key(d)
        if key:
            out.add(key)
    return out


def save_seen_dois(out_dir: Path, dois: Iterable[str]) -> Path:
    path = seen_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = sorted({k for d in dois if (k := _as_seen_key(d))})
    path.write_text(
        json.dumps({"dois": normalized}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def reset_seen_dois(out_dir: Path) -> None:
    path = seen_path(out_dir)
    if path.exists():
        path.unlink()


def merge_seen(existing: Set[str], new_dois: Iterable[str]) -> Set[str]:
    out = set(existing)
    for d in new_dois:
        key = _as_seen_key(d)
        if key:
            out.add(key)
    return out
