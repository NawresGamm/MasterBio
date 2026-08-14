"""Optional LLM review classifier for ambiguous Scholar rows (no doc_type).

Enabled when ``USE_LLM_REVIEW_FILTER=1`` and a NVIDIA/Groq key is available.
Returns True (is review), False (research article), or None (unknown / skip).
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

_PROMPT = (
    "You classify scientific papers. Reply with JSON only: "
    '{{"is_review": true|false}}. '
    "is_review=true for reviews, overviews, meta-analyses, systematic reviews. "
    "is_review=false for original research articles.\n"
    "Title: {title}\nAbstract: {abstract}\n"
)


def _first_api_key() -> Optional[str]:
    for name in (
        "NVIDIA_API_KEY_1",
        "NVIDIA_API_KEY",
        "GROQ_API_KEY",
    ):
        val = (os.getenv(name) or "").strip()
        if val:
            return val
    # numbered NVIDIA keys
    for i in range(1, 13):
        val = (os.getenv(f"NVIDIA_API_KEY_{i}") or "").strip()
        if val:
            return val
    return None


def is_review_by_abstract(title: Optional[str], abstract: Optional[str]) -> Optional[bool]:
    if os.getenv("USE_LLM_REVIEW_FILTER", "0").strip() != "1":
        return None
    title_s = (title or "").strip()
    if not title_s:
        return None
    abstract_s = (abstract or "").strip()[:1500]
    api_key = _first_api_key()
    if not api_key:
        logger.debug("LLM review filter enabled but no API key found")
        return None

    prompt = _PROMPT.format(title=title_s, abstract=abstract_s or "(none)")
    try:
        import requests

        # Prefer NVIDIA NIM OpenAI-compatible endpoint when NVIDIA key.
        if api_key.startswith("nvapi-") or os.getenv("NVIDIA_API_KEY_1"):
            url = os.getenv(
                "NVIDIA_NIM_URL",
                "https://integrate.api.nvidia.com/v1/chat/completions",
            )
            model = os.getenv("NVIDIA_REVIEW_MODEL", "meta/llama-3.1-8b-instruct")
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 40,
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
        else:
            # Groq OpenAI-compatible
            url = "https://api.groq.com/openai/v1/chat/completions"
            model = os.getenv("GROQ_REVIEW_MODEL", "llama-3.1-8b-instant")
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 40,
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        logger.warning("LLM review classifier failed: %s", exc)
        return None

    m = re.search(r"\{.*?\}", text or "", flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        val = data.get("is_review")
        if isinstance(val, bool):
            return val
    except json.JSONDecodeError:
        return None
    return None
