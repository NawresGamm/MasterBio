"""Send a tiny LangSmith trace to verify UI connectivity.

Usage (from project root Biopackaging_table_extractor-main/):
  ..\\venv\\Scripts\\python.exe scripts/smoke_langsmith.py
  ..\\venv\\Scripts\\python.exe scripts/smoke_langsmith.py --project biopackaging-deepseek
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.agentic_config import ensure_dirs  # loads .env
from shared.langsmith_setup import configure_langsmith, langsmith_api_key
from langsmith import traceable


@traceable(name="biopackaging_langsmith_smoke", run_type="chain")
def _smoke(msg: str) -> dict:
    return {"ok": True, "message": msg}


def main() -> int:
    parser = argparse.ArgumentParser(description="LangSmith connectivity smoke test")
    parser.add_argument(
        "--project",
        default=None,
        help="LangSmith project (default: LANGCHAIN_PROJECT or biopackaging-agentic)",
    )
    args = parser.parse_args()

    ensure_dirs()
    if not langsmith_api_key():
        print(
            "Missing LANGSMITH_API_KEY in .env\n"
            "1) Open https://smith.langchain.com/\n"
            "2) Settings > API Keys > Create\n"
            "3) Paste into .env as LANGSMITH_API_KEY=lsv2_pt_...\n"
            "4) Re-run this script"
        )
        return 1
    ok = configure_langsmith(project=args.project)
    if not ok:
        return 1
    import os

    proj = os.environ.get("LANGCHAIN_PROJECT", "biopackaging-agentic")
    out = _smoke(f"hello from biopackaging pipeline ({proj})")
    print("Smoke trace sent:", out)
    print(f"Open: https://smith.langchain.com/ -> project {proj}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
