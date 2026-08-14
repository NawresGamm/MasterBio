"""LangSmith / LangChain tracing bootstrap for the biopackaging pipeline."""

from __future__ import annotations

import os
from typing import Optional


def _truthy(name: str, default: str = "0") -> bool:
    return (os.getenv(name) or default).strip().lower() in {"1", "true", "yes", "on"}


def langsmith_api_key() -> Optional[str]:
    for key in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        val = (os.getenv(key) or "").strip()
        if val:
            return val
    return None


def configure_langsmith(*, project: Optional[str] = None, force: bool = False) -> bool:
    """
    Enable LangSmith tracing if an API key is present (or LANGCHAIN_TRACING_V2=true).

    Env vars (standard LangSmith):
      LANGSMITH_API_KEY / LANGCHAIN_API_KEY
      LANGCHAIN_TRACING_V2=true
      LANGCHAIN_PROJECT / LANGSMITH_PROJECT  (default: biopackaging-agentic)
      LANGSMITH_ENDPOINT (optional, default https://api.smith.langchain.com)
    """
    key = langsmith_api_key()
    if not key and not force and not _truthy("LANGCHAIN_TRACING_V2", "0"):
        return False

    if key:
        os.environ.setdefault("LANGSMITH_API_KEY", key)
        os.environ.setdefault("LANGCHAIN_API_KEY", key)

    proj = (
        project
        or (os.getenv("LANGCHAIN_PROJECT") or "").strip()
        or (os.getenv("LANGSMITH_PROJECT") or "").strip()
        or "biopackaging-agentic"
    )
    os.environ["LANGCHAIN_PROJECT"] = proj
    os.environ["LANGSMITH_PROJECT"] = proj
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ.setdefault("LANGSMITH_TRACING", "true")

    endpoint = (os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT") or "").strip()
    if endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint

    if not key:
        print(
            "  [LangSmith] LANGCHAIN_TRACING_V2=true but no LANGSMITH_API_KEY — "
            "traces will not upload. Get a key at https://smith.langchain.com/"
        )
        return False

    print(f"  [LangSmith] tracing ON | project={proj}")
    return True


def tracing_enabled() -> bool:
    return _truthy("LANGCHAIN_TRACING_V2", "0") and bool(langsmith_api_key())
