"""
AGENT_FUSION - Adaptive Agentic RAG : PDF -> (RAG adaptatif + Tables Docling) -> LLM -> CSV/JSON

Architecture Adaptive Agentic RAG :
  Branche A (texte)  : Parent Document Retriever
                       - Parents  = fenetres larges (contexte scientifique)
                       - Children = petits chunks indexes dans ChromaDB
                       extract_and_chunk -> BGE-M3 -> ChromaDB -> Initial Retrieval
                       -> Coverage Evaluation (+ Coverage Agent si besoin)
                       -> Query Expansion -> BGE Reranker -> expansion child->parent
  Branche B (tables)  : TableExtractor (Docling) -> parse_tables
  Fusion 3 etapes     : 1) Retrieve  2) Merge parents  3) Extract JSON structure
  Validation          : Validation Agent avant integration

Contributions :
  - Parent Document Retriever : le LLM recoit le document parent, pas seulement le petit chunk
  - Extraction en 3 etapes : retrieve -> merge -> extract (evite la perte d'info multi-chunks)
  - Adaptive Retrieval + Coverage Agent + Scientific Validation Agent

.env requis :
  NVIDIA_API_KEY_1=nvapi-xxxxxxxx   # Llama / Qwen (NVIDIA NIM)
  OPENROUTER_API_KEY=sk-or-...      # GPT Luna / DeepSeek via OpenRouter
  ...

Usage :
  python agent_fusion.py                     # modele par defaut (NVIDIA Llama)
  python agent_fusion.py --model llama-70b
  python agent_fusion.py --model luna        # OpenRouter GPT-5.6 Luna Pro + LangSmith biopackaging-luna
  python agent_fusion.py --model deepseek    # OpenRouter DeepSeek V4 Flash + LangSmith biopackaging-deepseek
  python agent_fusion.py --fresh              # repart de zero
  python agent_fusion.py --export-progress    # regenere CSV/JSON depuis la progression
"""

import json, csv, os, re, sys, time, random, argparse, pprint
from pathlib import Path

# La console Windows (cp1252) plante sur les caractères Unicode (→, δ, △...) présents
# dans les tableaux scientifiques et les logs. On force UTF-8 avec remplacement.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from dotenv import load_dotenv

_PROJECT = Path(__file__).resolve().parent.parent
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))


def _safe_load_dotenv(path: Path, override: bool = False) -> bool:
    """Load a .env file even if saved as Windows-1252 / mixed encoding."""
    if not path.is_file():
        return False
    try:
        return bool(load_dotenv(path, override=override))
    except UnicodeDecodeError:
        pass
    # Fallback: decode as cp1252 then inject into os.environ
    try:
        text = path.read_bytes().decode("cp1252", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key:
                continue
            if override or key not in os.environ:
                os.environ[key] = value
        print(f"  [WARN] .env charge en cp1252 (encodage non UTF-8) : {path}")
        return True
    except Exception as e:
        print(f"  [WARN] Impossible de charger {path}: {e}")
        return False


_safe_load_dotenv(Path(__file__).resolve().parent / ".env")
_safe_load_dotenv(_PROJECT / ".env")
_safe_load_dotenv(_PROJECT.parent / ".env")  # repo root
_safe_load_dotenv(Path.cwd() / ".env")

from shared.agentic_config import setup_hf_token

setup_hf_token()

import fitz
import numpy as np
import chromadb
from chromadb.utils import embedding_functions

# Branche tables (NE PAS MODIFIER ces modules)
from table_extractor import TableExtractor
from table_parser import parse_tables
from value_units import enrich_record_units_and_names
from data_quality import enrich_record
from self_rag import (
    CHUNKING_CRITIC_SYSTEM,
    build_chunking_critic_prompt,
    bump_overlap_for_weak,
    clamp_chunk_params,
    parse_chunking_critic_result,
    should_reindex,
)

# =========================
# CONFIG
# =========================
def _load_nvidia_keys():
    """Load NVIDIA_API_KEY_1, _2, ... in numeric order (any count)."""
    numbered = []
    for key, val in os.environ.items():
        m = re.fullmatch(r"NVIDIA_API_KEY_(\d+)", key)
        if m and val and str(val).strip():
            numbered.append((int(m.group(1)), str(val).strip()))
    numbered.sort(key=lambda x: x[0])
    return [v for _, v in numbered]


NVIDIA_KEYS = _load_nvidia_keys()

DEFAULT_MODEL = "meta/llama-3.1-70b-instruct"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LANGSMITH_PROJECT_NVIDIA = "biopackaging-agentic"
LANGSMITH_PROJECT_DEEPSEEK = "biopackaging-deepseek"
LANGSMITH_PROJECT_LUNA = "biopackaging-luna"

AVAILABLE_MODELS = {
    "llama-70b": "meta/llama-3.1-70b-instruct",
    "dracarys-70b": "abacusai/dracarys-llama-3.1-70b-instruct",
    # qwen3-next-80b-a3b-instruct EOL on NVIDIA (2026-07-27) — alias vers 122b
    "qwen-32b": "qwen/qwen3.5-122b-a10b",
    "qwen-80b": "qwen/qwen3.5-122b-a10b",
    "qwen-122b": "qwen/qwen3.5-122b-a10b",
    "qwen-397b": "qwen/qwen3.5-397b-a17b",
    # OpenRouter GPT-5.6 Luna Pro (reasoning.mode=pro)
    # Docs: https://openrouter.ai/openai/gpt-5.6-luna-pro
    "luna": "openai/gpt-5.6-luna-pro",
    "luna-pro": "openai/gpt-5.6-luna-pro",
    "gpt-luna": "openai/gpt-5.6-luna-pro",
    "gpt-5.6-luna-pro": "openai/gpt-5.6-luna-pro",
    # OpenRouter DeepSeek V4 Flash
    # Docs: https://openrouter.ai/deepseek/deepseek-v4-flash
    "deepseek": "deepseek/deepseek-v4-flash",
    "deepseek-v4-flash": "deepseek/deepseek-v4-flash",
    "deepseek-v4-flash-latest": "~deepseek/deepseek-v4-flash-latest",
    "deepseek-chat": "deepseek/deepseek-chat",
    "deepseek-r1": "deepseek/deepseek-r1",
}

_OPENROUTER_ALIASES = {
    "luna",
    "luna-pro",
    "gpt-luna",
    "gpt-5.6-luna-pro",
    "deepseek",
    "deepseek-chat",
    "deepseek-r1",
    "deepseek-v4-flash",
    "deepseek-v4-flash-latest",
}


def resolve_model(model: str | None) -> str:
    """Resolve CLI alias (llama-70b, luna, deepseek, ...) to provider model id."""
    name = (model or DEFAULT_MODEL).strip()
    return AVAILABLE_MODELS.get(name, name)


def is_openrouter_model(model: str | None) -> bool:
    """True when the resolved (or alias) model should use OpenRouter."""
    raw = (model or "").strip().lower()
    if raw in _OPENROUTER_ALIASES:
        return True
    if raw.startswith(("deepseek/", "~deepseek/", "openai/")):
        return True
    resolved = resolve_model(model).lower()
    return resolved.startswith(("deepseek/", "~deepseek/", "openai/"))


def _is_luna_model(model: str | None) -> bool:
    raw = (model or "").strip().lower()
    if raw in {"luna", "luna-pro", "gpt-luna", "gpt-5.6-luna-pro"}:
        return True
    resolved = resolve_model(model).lower()
    return "gpt-5.6-luna" in resolved or resolved.endswith("/luna-pro")


def langsmith_project_for_model(model: str | None) -> str:
    """Separate LangSmith projects so OpenRouter vs NVIDIA runs stay comparable."""
    if _is_luna_model(model):
        return (
            (os.getenv("LANGCHAIN_PROJECT_LUNA") or "").strip()
            or LANGSMITH_PROJECT_LUNA
        )
    if is_openrouter_model(model):
        return (
            (os.getenv("LANGCHAIN_PROJECT_DEEPSEEK") or "").strip()
            or LANGSMITH_PROJECT_DEEPSEEK
        )
    return (
        (os.getenv("LANGCHAIN_PROJECT") or "").strip()
        or (os.getenv("LANGSMITH_PROJECT") or "").strip()
        or LANGSMITH_PROJECT_NVIDIA
    )

SYNTHETIC = {
    "PVA", "PE", "PP", "PET", "PS", "PCL", "PBAT", "PBS", "EVA", "PVC",
    "PLA", "PHB", "PHA", "PHAS", "PHBV", "PGA",
    "polyvinyl alcohol", "polyethylene", "polypropylene",
    "polylactic acid", "poly(lactic acid)", "poly lactic acid",
    "polycaprolactone", "polyhydroxybutyrate", "polyhydroxyalkanoate",
}

# Synthetic / chemically synthesized matrices to exclude when they are the PRIMARY matrix
# (alone or without a natural biopolymer co-matrix).
_SYNTHETIC_TOKEN_RE = re.compile(
    r"(?:"
    r"\bpva\b|polyvinyl\s*alcohol|"
    r"\bpe\b|\bhdpe\b|\bldpe\b|polyethylene|"
    r"\bpp\b|polypropylene|"
    r"\bpet\b|polyethylene\s*terephthalate|"
    r"\bps\b|polystyrene|"
    r"\bpcl\b|polycaprolactone|"
    r"\bpbat\b|\bpbs\b|\beva\b|\bpvc\b|"
    r"\bpla\b|polylactic|poly\s*\(?\s*lactic|"
    r"\bphb\b|\bpha\b|\bphas\b|\bphbv\b|\bpga\b|"
    r"polyhydroxybutyrate|polyhydroxyalkanoate"
    r")",
    re.IGNORECASE,
)

_NATURAL_BIOPOLYMER_RE = re.compile(
    r"(?:"
    r"starch|cellulose|nanocellulose|\bcmc\b|carboxymethyl|"
    r"methyl\s*cellulose|chitosan|chitin|gelatin|gelatine|"
    r"alginate|agar|agarose|carrageenan|pectin|pullulan|"
    r"protein|gluten|zein|casein|whey|soy|mucilage|gum|"
    r"lignin|lignocellulose|collagen|keratin|fibroin|silk|"
    r"xanthan|gellan|konjac|glucomannan"
    r")",
    re.IGNORECASE,
)


class NvidiaKeyManager:

    def __init__(self):
        self.keys = list(NVIDIA_KEYS) if NVIDIA_KEYS else _load_nvidia_keys()

        if not self.keys:
            raise RuntimeError("Aucune clé NVIDIA trouvée.")

        self.current = 0
        self.dead = set()
        print(f"  → NVIDIA keys en rotation : {len(self.keys)}")

    def api_key(self):
        return self.keys[self.current]

    def switch(self):

        self.dead.add(self.current)

        for i in range(len(self.keys)):

            if i not in self.dead:

                self.current = i

                print(f"\n==========")
                print(f"KEY {i+1}/{len(self.keys)}")
                print("==========\n")

                return

        raise RuntimeError("Toutes les clés NVIDIA sont épuisées.")

key_manager = None  # lazy: only needed for NVIDIA models


def _get_key_manager() -> NvidiaKeyManager:
    global key_manager
    if key_manager is None:
        key_manager = NvidiaKeyManager()
    return key_manager


from openai import OpenAI, APITimeoutError, APIConnectionError, APIStatusError

try:
    from langsmith.wrappers import wrap_openai as _wrap_openai
except Exception:  # pragma: no cover
    _wrap_openai = None

try:
    from shared.langsmith_setup import configure_langsmith as _configure_langsmith
except Exception:  # pragma: no cover
    _configure_langsmith = None

# NVIDIA llama-70b often needs long reads on large fusion prompts
_LLM_TIMEOUT_S = 600.0
# DeepSeek V4 reasoning tokens count against max_tokens; keep headroom for JSON.
_OPENROUTER_MAX_TOKENS = 16384
_NVIDIA_MAX_TOKENS = 4096


def _is_deepseek_v4(model: str | None) -> bool:
    m = (model or "").lower()
    return "deepseek-v4" in m or m in {
        "deepseek",
        "deepseek-v4-flash",
        "deepseek-v4-flash-latest",
    }


def _llm_create_kwargs(model: str | None) -> dict:
    """Provider-specific chat.completions kwargs (OpenRouter reasoning, etc.)."""
    if is_openrouter_model(model):
        kwargs = {"max_tokens": _OPENROUTER_MAX_TOKENS}
        if _is_deepseek_v4(model):
            # Official OpenRouter pattern; effort=low leaves room for final JSON.
            # https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
            kwargs["extra_body"] = {
                "reasoning": {
                    "enabled": True,
                    "effort": (os.getenv("BIOPACK_DEEPSEEK_REASONING_EFFORT") or "low").strip()
                    or "low",
                }
            }
        return kwargs
    return {"max_tokens": _NVIDIA_MAX_TOKENS}


def _message_text(message) -> str:
    """Extract assistant text; DeepSeek V4 may return content=None if reasoning ate the budget."""
    if message is None:
        return ""
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    # OpenAI SDK may expose reasoning separately (not a substitute for JSON answer)
    reasoning = getattr(message, "reasoning", None)
    if content is None and reasoning:
        print(
            "  [WARN] LLM content vide (reasoning present) — "
            "souvent max_tokens trop bas pour DeepSeek V4 thinking."
        )
    return content if isinstance(content, str) else ""


def _openrouter_api_key() -> str:
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY manquante dans .env "
            "(https://openrouter.ai/keys)."
        )
    return key


def create_client(model: str | None = None):
    """OpenAI-compatible client: NVIDIA NIM or OpenRouter (Luna / DeepSeek)."""
    if is_openrouter_model(model):
        client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=_openrouter_api_key(),
            timeout=_LLM_TIMEOUT_S,
            default_headers={
                "HTTP-Referer": "https://github.com/biopackaging-table-extractor",
                "X-Title": "Biopackaging Table Extractor",
            },
        )
        provider = "OpenRouter"
    else:
        client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=_get_key_manager().api_key(),
            timeout=_LLM_TIMEOUT_S,
        )
        provider = "NVIDIA"
    # LangSmith: wrap OpenAI client so chat.completions appear as LLM runs in the UI
    if _wrap_openai is not None:
        try:
            wrapped = _wrap_openai(client)
            wrapped._biopack_provider = provider  # type: ignore[attr-defined]
            return wrapped
        except Exception:
            pass
    client._biopack_provider = provider  # type: ignore[attr-defined]
    return client


def configure_langsmith_for_model(model: str | None = None, project: str | None = None) -> bool:
    """Enable LangSmith tracing on the project matching the active provider/model."""
    if _configure_langsmith is None:
        return False
    proj = (project or "").strip() or langsmith_project_for_model(model)
    try:
        return bool(_configure_langsmith(project=proj))
    except Exception:
        return False

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_FOLDER  = str(_PROJECT_ROOT / "pdfs")
OUTPUT_DIR  = str(_PROJECT_ROOT / "output")
CHROMA_DIR  = str(_PROJECT_ROOT / "chroma_db")

CHUNK_SIZE =2000          # child chunk size (retrieval granularity)
CHUNK_OVERLAP = 800
PARENT_SIZE = 3500        # parent document window (returned to LLM)
PARENT_OVERLAP = 400
INITIAL_TOP_K = 20
RERANK_TOP_K = 8          # fewer children → smaller parent merge
MAX_PARENT_DOCS = 4       # keep fusion prompt under NVIDIA timeout
# Always keep at least this many chunks from property-critical themes after rerank.
PRIORITY_THEME_SLOTS = {
    "mechanical": 2,
    "barrier": 1,
    "functional": 1,
    "processing": 1,
    "composition": 1,
}
LOW_CHUNK = 2
MAX_DISTANCE = 0.45
MAX_CONTEXT   = 9000      # text context budget (chars)
MAX_TABLE_CONTEXT = 9000  # table JSON budget (chars)
PAUSE_BETWEEN = 2
BATCH_SIZE    = 10

# article_id -> {parent_id: {"text": str, "page": int}}
PARENT_STORES: dict = {}

COVERAGE_THEMES = [
    "metadata", "composition", "processing",
    "mechanical", "barrier", "functional",
]

# Fields the LLM must try to fill from TEXT_CONTEXT when TABLE_DATA left them null.
# Shown explicitly (even as null) in TABLE_DATA so gaps are visible in the prompt.
CRITICAL_PROPERTY_FIELDS = [
    # mechanical
    "tensile_strength_mpa",
    "young_modulus_mpa",
    "elongation_at_break_percent",
    # barrier / physical surface
    "water_vapor_permeability",
    "oxygen_permeability",
    "uv_transmittance_percent",
    "contact_angle_deg",
    # functional
    "water_solubility_percent",
    "antimicrobian_activity",
    "moisture_content_percent",
    "biodegradation_percent",
    "DPPH",
    "ABTS",
    "FRAP",
    "TPC",
    "TFC",
    "opacity",
    # processing / film physical
    "film_thickness_mm",
    "film_formation_method",
    "drying_temperature_c",
    "drying_time_h",
    "pH",
    "conditioning_relative_humidity_percent",
    "measurement_temperature_c",
    "measurement_humidity_percent",
    # additives / active agents
    "additives",
    "active_agent",
    "active_agent_raw_value",
    "active_agent_inclusion_time_h",
    # composition chemistry (often in text/methods)
    "cellulose_percent",
    "hemicellulose_percent",
    "lignin_percent",
    "protein_percent",
    "lipid_percent",
]


INCREMENTAL_DIR = os.path.join(OUTPUT_DIR, "_incremental")


# =========================
# SCHEMA (identique à agent1.py)
# =========================

SCHEMA_FIELDS = {
    "article_metadata": ["article_title", "year", "doi"],
    "formulation": [
        "formulation_id", "is_control",
        "feedstock", "feedstock_variation", "feedstock_raw_value",
        "feedstock_raw_unit", "feedstock_percent_normalized",
        "polymer_matrix","polymer_matrix_percent",
        "plasticizer_type", "plasticizer_variation", "plasticizer_raw_value",
        "plasticizer_raw_unit", "plasticizer_percent_normalized",
        "additives",
        "constituent_role", "constituent_roles_present",
        "active_agent", "active_agent_variation",
        "active_agent_raw_value", "active_agent_raw_unit",
        "active_agent_percent_normalized",
        "active_agent_inclusion_time_h",
        "active_agent_inclusion_time_raw_value",
        "active_agent_inclusion_time_raw_unit",
        "active_agent_inclusion_time_std_unit",
        "biopolymer_percent",
    ],
    "chemical_composition": [
        "cellulose_percent", "hemicellulose_percent", "lignin_percent",
        "protein_percent", "lipid_percent",
    ],
    "processing_conditions": [
        "film_formation_method",
        "drying_temperature_c", "drying_temperature_raw_value", "drying_temperature_raw_unit", "drying_temperature_std_unit",
        "drying_time_h", "drying_time_raw_value", "drying_time_raw_unit", "drying_time_std_unit",
        "pH", "pH_raw_value", "pH_raw_unit", "pH_std_unit",
        "conditioning_relative_humidity_percent",
        "conditioning_relative_humidity_raw_value", "conditioning_relative_humidity_raw_unit",
        "conditioning_relative_humidity_std_unit",
        "measurement_temperature_c", "measurement_temperature_raw_value",
        "measurement_temperature_raw_unit", "measurement_temperature_std_unit",
        "measurement_humidity_percent", "measurement_humidity_raw_value",
        "measurement_humidity_raw_unit", "measurement_humidity_std_unit",
        "film_thickness_mm", "film_thickness_raw_value", "film_thickness_raw_unit", "film_thickness_std_unit",
        "film_thickness_mm_std", "film_thickness_mm_n",
        "film_thickness_mm_source_page", "film_thickness_mm_source_table_or_figure", "film_thickness_mm_value_source",
    ],
    "mechanical_properties": [
        "tensile_strength_mpa", "tensile_strength_raw_value", "tensile_strength_raw_unit", "tensile_strength_std_unit",
        "tensile_strength_mpa_std", "tensile_strength_mpa_n",
        "tensile_strength_mpa_source_page", "tensile_strength_mpa_source_table_or_figure", "tensile_strength_mpa_value_source",
        "young_modulus_mpa", "young_modulus_raw_value", "young_modulus_raw_unit", "young_modulus_std_unit",
        "young_modulus_mpa_std", "young_modulus_mpa_n",
        "young_modulus_mpa_source_page", "young_modulus_mpa_source_table_or_figure", "young_modulus_mpa_value_source",
        "elongation_at_break_percent", "elongation_at_break_raw_value",
        "elongation_at_break_raw_unit", "elongation_at_break_std_unit",
        "elongation_at_break_percent_std", "elongation_at_break_percent_n",
        "elongation_at_break_percent_source_page", "elongation_at_break_percent_source_table_or_figure", "elongation_at_break_percent_value_source",
    ],
    "barrier_properties": [
        "water_vapor_permeability", "water_vapor_permeability_raw_value",
        "water_vapor_permeability_raw_unit", "water_vapor_permeability_std_unit",
        "water_vapor_permeability_std", "water_vapor_permeability_n",
        "water_vapor_metric",
        "water_vapor_permeability_source_page", "water_vapor_permeability_source_table_or_figure", "water_vapor_permeability_value_source",
        "oxygen_permeability", "oxygen_permeability_raw_value",
        "oxygen_permeability_raw_unit", "oxygen_permeability_std_unit",
        "oxygen_metric",
        "uv_transmittance_percent", "uv_transmittance_raw_value",
        "uv_transmittance_raw_unit", "uv_transmittance_std_unit",
        "contact_angle_deg", "contact_angle_raw_value", "contact_angle_raw_unit", "contact_angle_std_unit",
    ],
    "functional_properties": [
        "water_solubility_percent", "water_solubility_raw_value",
        "water_solubility_raw_unit", "water_solubility_std_unit",
        "antimicrobian_activity",
        "moisture_content_percent", "moisture_content_raw_value",
        "moisture_content_raw_unit", "moisture_content_std_unit",
        "moisture_content_reference",
        "biodegradation_percent", "biodegradation_raw_value",
        "biodegradation_raw_unit", "biodegradation_std_unit",
        "DPPH", "DPPH_raw_value", "DPPH_raw_unit", "DPPH_std_unit",
        "ABTS", "ABTS_raw_value", "ABTS_raw_unit", "ABTS_std_unit",
        "FRAP", "FRAP_raw_value", "FRAP_raw_unit", "FRAP_std_unit",
        "TPC", "TPC_raw_value", "TPC_raw_unit", "TPC_std_unit",
        "TFC", "TFC_raw_value", "TFC_raw_unit", "TFC_std_unit",
        "opacity", "opacity_raw_value", "opacity_raw_unit", "opacity_std_unit",
    ],
    "simulation": ["binding_energy_kcal_mol"],
    "data_quality": [
        "source_page", "source_table_or_figure", "value_source",
        "unit_system_verified",
        "validation_status",
    ],
}

STR_FIELDS = {
    "article_title", "doi",
    "feedstock", "polymer_matrix",
    "plasticizer_type",
    "film_formation_method",
    "casting_method",
    "additives",
    "constituent_role", "constituent_roles_present",
    "water_vapor_metric", "oxygen_metric",
    "source_table_or_figure", "value_source",
    "validation_status",
    "active_agent",
    "active_agent_variation",
    "moisture_content_reference",
    # raw/std unit strings
    "feedstock_raw_unit", "plasticizer_raw_unit",
    "active_agent_raw_unit",
    "active_agent_inclusion_time_raw_unit", "active_agent_inclusion_time_std_unit",
    "tensile_strength_raw_unit", "tensile_strength_std_unit",
    "young_modulus_raw_unit", "young_modulus_std_unit",
    "elongation_at_break_raw_unit", "elongation_at_break_std_unit",
    "water_vapor_permeability_raw_unit", "water_vapor_permeability_std_unit",
    "oxygen_permeability_raw_unit", "oxygen_permeability_std_unit",
    "uv_transmittance_raw_unit", "uv_transmittance_std_unit",
    "contact_angle_raw_unit", "contact_angle_std_unit",
    "film_thickness_raw_unit", "film_thickness_std_unit",
    "drying_temperature_raw_unit", "drying_temperature_std_unit",
    "drying_time_raw_unit", "drying_time_std_unit",
    "pH_raw_unit", "pH_std_unit",
    "conditioning_relative_humidity_raw_unit", "conditioning_relative_humidity_std_unit",
    "measurement_temperature_raw_unit", "measurement_temperature_std_unit",
    "measurement_humidity_raw_unit", "measurement_humidity_std_unit",
    "water_solubility_raw_unit", "water_solubility_std_unit",
    "moisture_content_raw_unit", "moisture_content_std_unit",
    "biodegradation_raw_unit", "biodegradation_std_unit",
    "DPPH_raw_unit", "DPPH_std_unit",
    "ABTS_raw_unit", "ABTS_std_unit",
    "FRAP_raw_unit", "FRAP_std_unit",
    "TPC_raw_unit", "TPC_std_unit",
    "TFC_raw_unit", "TFC_std_unit",
    "opacity_raw_unit", "opacity_std_unit",
    "tensile_strength_mpa_source_table_or_figure", "tensile_strength_mpa_value_source",
    "young_modulus_mpa_source_table_or_figure", "young_modulus_mpa_value_source",
    "elongation_at_break_percent_source_table_or_figure", "elongation_at_break_percent_value_source",
    "water_vapor_permeability_source_table_or_figure", "water_vapor_permeability_value_source",
    "film_thickness_mm_source_table_or_figure", "film_thickness_mm_value_source",
}


def flatten_schema(schema_dict):
    fields = []
    for group in schema_dict.values():
        fields.extend(group)
    return fields


FLAT_FIELDS = flatten_schema(SCHEMA_FIELDS)


# =========================
# PROMPTS
# =========================

SYSTEM_PROMPT = """
You are a scientific data extraction agent specialized in biodegradable packaging and biopolymer materials.

You receive TWO kinds of evidence for the same article:

1. TABLE_DATA: structured records already parsed from the article's tables by a deterministic
   parser (Docling-based). These values are HIGH CONFIDENCE and numeric fields here are
   already cleaned.
2. TEXT_CONTEXT: merged parent documents retrieved from the article body (methods, results,
   discussion). Built via Parent Document Retriever: small child chunks are retrieved, then
   expanded to their larger parent windows and concatenated so facts split across chunks
   remain available together.

YOUR JOB: produce the FINAL fused dataset, one JSON object per formulation, by:
- Using TABLE_DATA as the PRIMARY source of truth for any field it already contains.
- Using TEXT_CONTEXT aggressively to FILL EVERY null/missing measurable property in
  TABLE_DATA. Do not limit fill-in to processing or antioxidants. For each formulation,
  scan Results/Methods text for ALL of these families when TABLE_DATA left them null:
  * Mechanical: tensile_strength_mpa, elongation_at_break_percent, young_modulus_mpa
  * Barrier/surface: water_vapor_permeability, oxygen_permeability,
    uv_transmittance_percent, contact_angle_deg
  * Functional: water_solubility_percent, moisture_content_percent, biodegradation_percent,
    antimicrobian_activity, DPPH, ABTS, FRAP, TPC, TFC, opacity
  * Processing/physical: film_thickness_mm, film_formation_method, drying_temperature_c,
    drying_time_h, pH, conditioning_relative_humidity_percent,
    measurement_temperature_c, measurement_humidity_percent
    (fabrication conditions ≠ measurement conditions — keep them separate)
  * Chemical composition: cellulose_percent, hemicellulose_percent, lignin_percent,
    protein_percent, lipid_percent
  * Metadata / identity: article_title, year, doi, feedstock, polymer_matrix,
    plasticizer_type, additives, active_agent, active_agent_inclusion_time_h
    (only when null)
  * Data quality: source_page, source_table_or_figure, value_source,
    validation_status (high|medium|low|validated), water_vapor_metric, oxygen_metric
- Using FIGURE_OCR_CONTEXT / FIGURE_VISION_HINTS only to fill remaining nulls
  (never overwrite table/text). Set value_source="figure" when the only evidence is a figure.
  Do not invent values from unlabeled bar heights (V1).
- Most bioplastic papers report several of these properties in Results even when the
  table parser missed the columns. You MUST fill them from TEXT_CONTEXT when evidence
  exists for that formulation.
- NEVER overwrite a non-null TABLE_DATA value with a different value found in TEXT_CONTEXT.
  If TEXT_CONTEXT contradicts TABLE_DATA for the same field of the same formulation, keep
  the TABLE_DATA value.
- NEVER create a duplicate formulation that already exists in TABLE_DATA. Match formulations
  across the two sources using formulation_id, or composition (feedstock/polymer_matrix/
  plasticizer_type) + property values when no id is available.
- You MAY create NEW formulations found only in TEXT_CONTEXT (not present in any table),
  e.g. when results are reported only in running text.

RULES:
- Return ONLY valid JSON (array of objects)
- No markdown, no explanation, no preamble
- If missing value -> null
- Numbers only (no units in values)
- One JSON object per formulation
- Do NOT invent values
- Ignore review/literature data
- Never collapse multiple plasticizer levels into one row using ";"
- Never collapse multiple feedstock levels into one row
- One variable level = one row, always

A formulation is valid if:
- feedstock OR polymer_matrix exists
AND
- at least ONE measurable property exists from: mechanical OR barrier OR functional OR physical
  (mechanical is NOT required — keep barrier-only / functional-only / physical-only rows)

Normalize synonyms:
TS -> tensile_strength_mpa | tensile stress -> tensile_strength_mpa | breaking strength -> tensile_strength_mpa | UTS -> tensile_strength_mpa
YM -> young_modulus_mpa | E modulus -> young_modulus_mpa | elastic modulus -> young_modulus_mpa | stiffness -> young_modulus_mpa
EAB -> elongation_at_break_percent | EB -> elongation_at_break_percent | strain at break -> elongation_at_break_percent | % elongation -> elongation_at_break_percent
WVP / water vapor permeability -> water_vapor_permeability + water_vapor_metric=wvp
WVTR / water vapor transmission rate -> water_vapor_permeability + water_vapor_metric=wvtr
Never treat g/m²/day (or g m-2 d-1) WVTR as WVP (g·mm·m⁻²·day⁻¹·kPa⁻¹).
OP / oxygen permeability -> oxygen_permeability + oxygen_metric=op
OTR / oxygen transmission rate -> oxygen_permeability + oxygen_metric=otr
Never treat OTR (often cm³/m²/day or similar) as OP (permeability coefficient).
DPPH radical scavenging -> DPPH | % DPPH inhibition -> DPPH | DPPH IC50 -> DPPH
ABTS radical scavenging -> ABTS | TEAC -> ABTS
ferric reducing -> FRAP | FRAP assay -> FRAP
TPC -> TPC | total phenolic -> TPC | Folin-Ciocalteu -> TPC
TFC -> TFC | total flavonoid -> TFC
T% -> uv_transmittance_percent | light transmittance -> uv_transmittance_percent | transparency -> uv_transmittance_percent
CA -> contact_angle_deg | water contact angle -> contact_angle_deg | wettability angle -> contact_angle_deg
WS -> water_solubility_percent | film solubility -> water_solubility_percent
MC -> moisture_content_percent | water content -> moisture_content_percent | equilibrium moisture -> moisture_content_percent
weight loss -> biodegradation_percent | soil burial degradation -> biodegradation_percent | disintegration -> biodegradation_percent
feedstock concentration -> feedstock_variation | extract level -> feedstock_variation | incorporation rate -> feedstock_variation
plasticizer content -> plasticizer_variation | glycerol content -> plasticizer_variation | PEG concentration -> plasticizer_variation
"""

USER_PROMPT_TEMPLATE = """
Fuse the TABLE_DATA, TEXT_CONTEXT, and optional FIGURE evidence below into the final
structured bioplastic formulation dataset for this article. Follow the fusion rules
strictly. Priority: TABLE_DATA > TEXT_CONTEXT > FIGURE_OCR_CONTEXT > FIGURE_VISION_HINTS.
Never overwrite a non-null TABLE_DATA / TEXT value with a figure value.
Never invent numbers from bar heights when no digit is readable (V1).

ARTICLE_METADATA (deterministic from PDF filename / PDF info / first pages — HIGH CONFIDENCE).
Copy these into EVERY formulation when article_title / doi / year are null:
{article_metadata}

TABLE_DATA (already parsed from the article's tables, HIGH CONFIDENCE, priority source):
{table_data}

TEXT_CONTEXT (merged parent documents from Parent Document Retriever — full local context,
not isolated mini-chunks):
{context}

FIGURE_OCR_CONTEXT (OCR text from candidate figures; may be empty):
{figure_ocr_context}

FIGURE_VISION_HINTS (structured hints from vision gap-fill; may be empty — fill nulls only):
{figure_vision_hints}

GENERAL RULES:

* Extract only experimental data from article text, tables, and figures (when provided)
* When a value comes only from a figure, set value_source="figure",
  source_table_or_figure (e.g. "Fig. 3"), and source_page
* Ignore literature review values
* Ignore predicted/simulated values except binding_energy_kcal_mol
* Use null when information is missing
* Return JSON array ONLY
* No markdown
* No explanation
* Extract only experimental bioplastic formulations based on NATURAL biopolymers.
* The primary polymer matrix MUST contain at least one natural biopolymer.
* Do NOT extract formulations whose primary matrix is a synthetic polymer or a
  synthetic biopolymer (chemically synthesized), even if biodegradable.
* Synthetic / synthetic-biopolymer matrices to EXCLUDE when they are alone or primary:
  PVA, PE, PP, PET, PS, PCL, PBAT, PBS, EVA, PVC, PLA, PHB, PHA, PHBV, PGA,
  polyvinyl alcohol, polycaprolactone, polylactic acid, polyhydroxyalkanoates.

Examples to EXCLUDE as primary/sole matrix: PVA, PE, PP, PET, PS, PCL, PBAT, PBS, EVA,
PVC, PLA, PHB, PHA, PHBV, PGA
Examples to INCLUDE: starch, cellulose, nanocellulose, chitosan, gelatin, alginate, agar,
carrageenan, pectin, pullulan, whey protein, soy protein, zein, gluten

FORMULATION RULES:

* A control sample (pure polymer, 0% additive) counts as a formulation
* Preserve formulation order exactly as reported (control first)
* Do not merge formulations
* Each concentration level = separate formulation
* If the same formulation is tested under multiple conditions (temperature, pH, humidity,
  storage time), create one row per condition
* Do not duplicate a formulation that already exists in TABLE_DATA

FORMULATION ID RULES:

* Use F1, F2, F3... for distinct formulations (reuse TABLE_DATA's formulation_id when present)
* If one formulation expands into multiple rows due to variable levels, use F1a, F1b, F1c...

ROW EXPANSION RULES:
One variable level = one row, always. Never collapse multiple values into one row using ";".

NUMERIC EXTRACTION RULES:
ALWAYS preserve the original reported number AND unit before conversion.
For every measurable property, fill FOUR fields when possible:
  {{property}}_raw_value, {{property}}_raw_unit, {{standardized_field}}, {{property}}_std_unit
Examples:
  "12.5 MPa" -> tensile_strength_raw_value=12.5, tensile_strength_raw_unit="MPa",
                tensile_strength_mpa=12.5, tensile_strength_std_unit="MPa"
  "850 kPa"  -> tensile_strength_raw_value=850, tensile_strength_raw_unit="kPa",
                tensile_strength_mpa=0.85, tensile_strength_std_unit="MPa"
  "80 µm"    -> film_thickness_raw_value=80, film_thickness_raw_unit="um",
                film_thickness_mm=0.08, film_thickness_std_unit="mm"
  "1.2 GPa"  -> young_modulus_raw_value=1.2, young_modulus_raw_unit="GPa",
                young_modulus_mpa=1200, young_modulus_std_unit="MPa"
Never put units inside numeric value fields. Range: 10-15 -> mean 12.5.
Mean +/- std: keep mean in the numeric field; put full text in {{prop}}_raw_value;
also fill {{prop}}_std and {{prop}}_n when available (e.g. 12.5 +/- 0.3 (n=5)).
Never invent raw units. Leave {{prop}}_std_unit empty unless a real unit conversion was applied.

PERCENTAGE RULES:
* True percentages must be between 0 and 100.
* Do NOT automatically convert a fraction to a percentage.
  A value like 0.85 may mean 0.85%, a mass fraction, absorbance, or another quantity.
  Convert 0–1 → 0–100 ONLY when the text/table EXPLICITLY states it is a fraction
  (or "fraction of 1", "as a proportion", "0–1 scale") representing a percentage.
* If uncertain, keep the reported number in raw_value and leave the standardized
  percent field null (or equal to raw only if the unit is already "%").

CONSTITUENT NAME RULES (CRITICAL):
* plasticizer_type and feedstock must contain ONLY the material name.
* NEVER leave concentration or unit inside the name column.
  Bad:  "glycerol %v/v", "sorbitol w/v", "glycerol 5%", "5% chitosan"
  Good: plasticizer_type="Glycerol", plasticizer_raw_value=5, plasticizer_raw_unit="%v/v"
        feedstock="Chitosan", feedstock_raw_value=5, feedstock_raw_unit="%"
* Harmonize text labels (Title Case canonical forms):
  chitosan/Chitosan -> Chitosan | glycerol/Glycerin/glycerine -> Glycerol
  casting / Casting / solution casting -> Solution casting

PLASTICIZER / FEEDSTOCK NORMALIZATION:
Preserve both raw and normalized values where possible:
plasticizer_raw_value, plasticizer_raw_unit, plasticizer_percent_normalized
feedstock_raw_value, feedstock_raw_unit, feedstock_percent_normalized
If conversion is impossible, set normalized = null.

COMPOSITION VARIATION RULE (IMPORTANT):
Most articles report a "film formulation" / composition table where each formulation
has different ingredient amounts. You MUST capture these variations into the existing
schema fields (do NOT drop them, do NOT merge them into a single row):
* Plasticizer amount/level (e.g. "Glycerol (%)", "glycerol content", "sorbitol g"):
  -> plasticizer_raw_value (number) + plasticizer_raw_unit (%, g, ...) + plasticizer_variation
     (the raw level as written). If the header/text names the plasticizer, set plasticizer_type.
     When the unit is %, also set plasticizer_percent_normalized.
* Feedstock / active-compound amount or level (e.g. "extract (%)", "SPI 20/30/40",
  "incorporation rate"): -> feedstock_variation + feedstock_raw_value + feedstock_raw_unit,
  and feedstock_percent_normalized when the unit is %.
* Any other ingredient amount (ZnO, TiO2, nanoparticles, essential oil, CNC/CNF, extract,
  filler, surfactant, crosslinker...): -> append to additives as "name amount unit"
  (e.g. "ZnO 2 %; cinnamon EO 1 %"). ALSO set active_agent to the primary bioactive /
  functional additive name (essential oil, plant extract, antimicrobial, nanoparticle...)
  with active_agent_raw_value / active_agent_raw_unit / active_agent_percent_normalized.
* Active-agent inclusion / incorporation time (stirring/mixing time AFTER adding the
  active compound, homogenization time, EO incorporation time):
  -> active_agent_inclusion_time_raw_value + active_agent_inclusion_time_raw_unit
     then convert to active_agent_inclusion_time_h (minutes -> /60).
  Examples: "stirred for 30 min after EO addition" -> raw=30, unit=min, std_h=0.5
            "incorporated for 2 h" -> raw=2, unit=h, std_h=2
* Each distinct ingredient level = one separate formulation row.
The deterministic TABLE_DATA already fills these fields from the composition table; keep its
values and only complete missing ones from TEXT_CONTEXT.

ADDITIVES / ACTIVE AGENT RULES (CRITICAL):
* Always extract ALL non-matrix, non-plasticizer ingredients into additives.
  Include: essential oils (thyme, oregano, cinnamon, clove, TEO, CEO...), plant extracts,
  nanoparticles (ZnO, TiO2, AgNPs, CNC, CNF, MMT), surfactants, crosslinking agents,
  acids used as additives (citric acid when not the plasticizer), pigments, vitamins.
* Format additives as a semicolon-separated list: "name amount unit; name2 amount2 unit2"
* Do NOT put glycerol/sorbitol/PEG in additives when they are the plasticizer
  (use plasticizer_type instead).
* Identify the main bioactive/active agent in active_agent (name only, no %/w/v in the name).
* If several active agents exist, put the primary one in active_agent and list all in additives.
* Search Methods/Results for inclusion time phrases:
  "stirred for X min", "homogenized for X h", "after incorporation", "mixing time",
  "dispersed for", "sonicated for" when related to the active agent.

PROPERTY FILL RULES (CRITICAL — apply to ALL properties, not only TS/WVP):
* For EVERY formulation, if TABLE_DATA has null for ANY measurable property listed in
  FIELDS TO EXTRACT, you MUST scan TEXT_CONTEXT and fill it when the article reports it
  (Results sentences, methods conditions, or table values transcribed into text).
* Match values to the correct formulation via F1/F2, sample names, plasticizer %,
  additive level, feedstock level, or "control" wording.
* Prefer per-formulation values. Do NOT automatically copy a global value into every
  formulation. A drying temperature / RH / thickness may apply to all films OR only to
  some series. Copy a shared condition to multiple rows ONLY when the article CLEARLY
  states that the same condition applies to all formulations / all films / the entire study.
  If ambiguous, leave the field null on rows without an explicit per-formulation value.
* SEPARATE fabrication conditions from measurement conditions — never mix them:
  - Fabrication / film-forming: film_formation_method, drying_temperature_*, drying_time_*,
    pH (film-forming solution), conditioning_relative_humidity_*
  - Measurement / testing: measurement_temperature_*, measurement_humidity_*
  Do not put drying T into measurement_temperature_c, or measurement RH into conditioning RH.
* STATS: when the article reports mean ± std (and n):
  - mean -> standardized numeric field AND {{prop}}_raw_value (full text e.g. "12.5 ± 0.3")
  - standard deviation -> {{prop}}_std (separate field; do NOT encode ± only in the mean)
  - number of replicates -> {{prop}}_n
  Never collapse mean/std/n into a single undifferentiated number.
* PROVENANCE: for each filled critical property (and formulation-level meta when known),
  set source_page, source_table_or_figure (e.g. "Table 2", "Fig. 3", or a short quote),
  and value_source in {{"text","table","figure"}}. Use property overrides
  ({{prop}}_source_page, {{prop}}_source_table_or_figure, {{prop}}_value_source) when a property
  comes from a different location than the formulation meta.
* VALIDATION STATUS: set formulation-level validation_status to one of:
  "high" | "medium" | "low" | "validated"
  - high: clear table/text values with units, matched to the correct formulation
  - medium: partial units or inferred mapping but still experimental
  - low: incomplete provenance, ambiguous unit, or weak formulation match
  - validated: human- or agent-confirmed (use only if the context already marks it)
* WATER VAPOR / OXYGEN METRICS (not interchangeable):
  - WVP -> water_vapor_permeability + water_vapor_metric="wvp"
  - WVTR -> water_vapor_permeability + water_vapor_metric="wvtr"
    (typical units: g/m²/day, g m-2 d-1 — NEVER put these into WVP unit family)
  - If unclear -> water_vapor_metric="unknown"
  - OP -> oxygen_permeability + oxygen_metric="op"
  - OTR -> oxygen_permeability + oxygen_metric="otr"
  - If unclear -> oxygen_metric="unknown"
* Examples of text patterns to capture:
  - "TS of F1 was 12.5 MPa", "EAB = 45%", "Young's modulus 1.2 GPa"
  - "WVP ...", "WVTR = 12 g/m2/day", "OTR / OP = ..."
  - "contact angle 78°", "transmittance 85%", "opacity 2.1"
  - "solubility 28%", "moisture content 11%", "weight loss 62% after soil burial"
  - "DPPH 45%", "ABTS", "FRAP", "TPC 12 mg GAE/g", "TFC ..."
  - "films prepared by solution casting", "dried at 40 °C for 24 h", "pH 5.5"
  - "thickness 0.08 mm / 80 µm", "cellulose 42%", "protein 18%"

UNIT CONVERSION RULES (ALWAYS keep raw first, then convert):
* First write raw_value + raw_unit exactly as reported.
* Then convert into the standardized field + std_unit ONLY when the unit is explicit
  AND the conversion is reliable:
  kPa -> MPa (/1000), GPa -> MPa (*1000), N/mm2 -> MPa (same number)
  µm/um -> mm (/1000), nm -> mm (/1e6), cm -> mm (*10)
  °F -> °C, minutes -> hours (/60) for drying_time_h
  Contact angle: degrees; strip ° into raw_unit="deg"
* NEVER set {{prop}}_std_unit = "as_reported". If no reliable conversion exists, leave
  {{prop}}_std_unit empty/null (standardized numeric may stay null or keep raw number only
  when raw_unit already matches the standard).
* Do NOT auto-convert 0.85 -> 85% unless the article explicitly says the value is a
  0–1 fraction of a percentage (see PERCENTAGE RULES).
* Antioxidants / WVP / WVTR / OP / OTR: keep raw_value + raw_unit; set the metric tag;
  leave std_unit empty when units are heterogeneous or not convertible.
* If unit unknown: fill raw_value if possible, leave std fields null (do not invent).
* After conversion, null only extreme outliers:
  tensile_strength_mpa > 1000, elongation_at_break_percent > 5000,
  film_thickness_mm < 0 or > 50, pH < 0 or > 14.
  Values 100-500 MPa can be valid — do NOT null them automatically.

QUALITY RULES:
Set clearly impossible values to null. Examples: film_thickness_mm < 0 -> null,
pH < 0 or pH > 14 -> null, percentages outside 0-100 when they are true percentages.
Set unit_system_verified=false when any kept numeric property lacks a reliable raw_unit.

MOISTURE CONTENT RULE:
* moisture_content_percent MUST refer only to the final dried bioplastic film.
* If the article does not explicitly specify that moisture content is measured on the film,
  set to null. Set moisture_content_reference when the article names the reference method.

FIELDS TO EXTRACT (use exactly these keys):
{fields}

Return JSON array ONLY.
"""

RAG_QUERIES = {
    "metadata"   : "title year DOI journal authors",
    "composition": (
        "materials composition formulation feedstock polymer matrix seaweed starch "
        "gelatin chitosan PLA additive glycerol CMC cellulose lignin protein lipid "
        "hemicellulose biopolymer percent essential oil extract nanoparticle ZnO "
        "TiO2 CNC CNF filler active agent incorporation"
    ),
    "mechanical" : (
        "tensile strength elongation at break Young modulus elastic modulus "
        "TS EAB EB YM UTS breaking strength strain at break MPa kPa "
        "mechanical properties stress strain"
    ),
    "barrier"    : (
        "WVP WVTR water vapor permeability water vapour permeability "
        "oxygen permeability OTR OP contact angle transmittance opacity "
        "barrier properties UV light"
    ),
    "functional" : (
        "TPC TFC DPPH ABTS FRAP biodegradation antioxidant antimicrobial "
        "water solubility moisture content weight loss soil burial opacity"
    ),
    "processing" : (
        "casting extrusion drying temperature drying time pH thickness "
        "film preparation method conditioning relative humidity measurement "
        "stirring mixing homogenization incorporation time inclusion time "
        "sonication dispersion active agent addition"
    ),
}

COVERAGE_AGENT_SYSTEM = """
You are an expert scientific retrieval evaluator for bioplastic and biodegradable packaging literature.

You receive retrieved chunks grouped by topic with quality metrics (chunk count, mean distance).
Lower distance = better semantic match. Few chunks or high distance = insufficient coverage.

Topics: metadata, composition, processing, mechanical, barrier, functional

Determine whether each topic contains enough information for extracting all experimental formulations.
If something important is missing, generate 1-3 targeted retrieval queries to find the missing info.

Return ONLY valid JSON with this exact structure:
{
  "coverage_score": 0.0-1.0,
  "missing": ["topic1", "topic2"],
  "new_queries": ["query1", "query2"]
}
No markdown, no explanation.
"""

VALIDATION_AGENT_SYSTEM = """
You are a scientific validation agent for bioplastic formulation datasets extracted from research articles.

Review each formulation and check:
- Valid formulation: feedstock OR polymer_matrix present AND at least one measurable property
  from ANY of: mechanical (TS/EAB/YM), barrier (WVP/OP/contact angle/transmittance),
  functional (solubility, moisture, biodegradation, DPPH/ABTS/FRAP/TPC/TFC, antimicrobial,
  opacity), or physical (film thickness).
- IMPORTANT: Do NOT reject a formulation only because mechanical properties are missing.
  Barrier-only, functional-only, or physical-only rows are VALID and must be kept.
- Natural biopolymer REQUIRED as primary matrix (starch, cellulose, chitosan, gelatin,
  alginate, etc.). Do NOT keep pure synthetic biopolymers.
- REJECT primary/sole matrix that is synthetic OR synthetic-biopolymer:
  PVA, PE, PP, PET, PS, PCL, PBAT, PBS, EVA, PVC, PLA, PHB, PHA, PHBV, PGA.
- Plausible property values when present (tensile_strength_mpa < 1000 after unit conversion,
  elongation_at_break_percent < 5000, percentages 0-100). Missing mechanical fields are OK.
- No duplicate formulations (same composition + same key properties)
- Internal consistency (units stripped, values numeric)

Return ONLY valid JSON:
{
  "valid_indices": [0, 1, 3],
  "rejections": [
    {"index": 2, "reason": "Synthetic polymer as primary matrix"},
    {"index": 4, "reason": "Duplicate of formulation 0"}
  ]
}
No markdown, no explanation.
"""


# =========================
# NVIDIA LLM
# =========================

_SERVER_RETRY_DELAYS = [15, 30, 60, 90, 120]  # seconds between retries on 5xx/timeout


def _is_transient_llm_error(exc: Exception) -> bool:
    """True for gateway/timeouts — note: 'timed out' does NOT contain 'timeout'."""
    if isinstance(exc, (APITimeoutError, APIConnectionError, TimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and getattr(exc, "status_code", 0) in {
        500, 502, 503, 504,
    }:
        return True
    txt = str(exc).lower()
    needles = (
        "timed out", "timeout", "504", "502", "503", "500",
        "gateway", "temporarily unavailable", "connection reset",
        "remote end closed", "read timeout",
    )
    return any(n in txt for n in needles)


def _call_llm_raw(system_prompt, user_prompt, model):
    server_retries = 0
    empty_retries = 0
    prompt_chars = len(system_prompt) + len(user_prompt)
    use_openrouter = is_openrouter_model(model)
    provider = "OpenRouter" if use_openrouter else "NVIDIA"
    create_kwargs = _llm_create_kwargs(model)
    while True:
        client = create_client(model)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                **create_kwargs,
            )
            choice = response.choices[0]
            text = _message_text(choice.message)
            finish = getattr(choice, "finish_reason", None)
            if not text.strip():
                # Reasoning ate the completion budget → empty content=None → parse crash
                if empty_retries < 2:
                    empty_retries += 1
                    bumped = int(create_kwargs.get("max_tokens", 4096) * 1.5)
                    create_kwargs = dict(create_kwargs)
                    create_kwargs["max_tokens"] = min(bumped, 32768)
                    # On retry, cut reasoning effort further so JSON can fit
                    if use_openrouter and _is_deepseek_v4(model):
                        extra = dict(create_kwargs.get("extra_body") or {})
                        extra["reasoning"] = {"enabled": True, "effort": "minimal"}
                        create_kwargs["extra_body"] = extra
                    print(
                        f"  [WARN] Reponse LLM vide (finish={finish}) — "
                        f"retry max_tokens={create_kwargs['max_tokens']} "
                        f"({empty_retries}/2)..."
                    )
                    continue
                raise ValueError(
                    f"Reponse LLM vide (content=None, finish_reason={finish}). "
                    f"DeepSeek V4 reasoning a probablement epuise max_tokens."
                )
            return text
        except KeyboardInterrupt:
            print("\nInterrompu par l'utilisateur.")
            raise
        except Exception as e:
            txt = str(e).lower()
            if (
                "429" in txt
                or "rate limit" in txt
                or "quota" in txt
                or "resource exhausted" in txt
            ):
                if use_openrouter:
                    if server_retries < len(_SERVER_RETRY_DELAYS):
                        delay = _SERVER_RETRY_DELAYS[server_retries]
                        print(
                            f"\nLimite OpenRouter — nouvelle tentative dans {delay}s "
                            f"({server_retries + 1}/{len(_SERVER_RETRY_DELAYS)})..."
                        )
                        time.sleep(delay)
                        server_retries += 1
                        continue
                    print(f"\nLimite OpenRouter persistante : {e}")
                    raise
                print("\nLimite atteinte — rotation de cle.")
                _get_key_manager().switch()
                server_retries = 0
                continue
            if _is_transient_llm_error(e):
                if server_retries < len(_SERVER_RETRY_DELAYS):
                    delay = _SERVER_RETRY_DELAYS[server_retries]
                    print(
                        f"\nTimeout/serveur ({e}) — prompt ~{prompt_chars} car. "
                        f"— nouvelle tentative dans {delay}s "
                        f"({server_retries + 1}/{len(_SERVER_RETRY_DELAYS)})..."
                    )
                    time.sleep(delay)
                    server_retries += 1
                    if (not use_openrouter) and server_retries % 2 == 0:
                        try:
                            _get_key_manager().switch()
                            print("  → Rotation de cle NVIDIA apres timeout/504.")
                        except Exception:
                            pass
                    continue
                print(
                    f"\nErreur serveur persistante apres {server_retries} tentatives "
                    f"(prompt ~{prompt_chars} car.) : {e}"
                )
            if "404" in txt or "not found" in txt:
                print(
                    f"\nModele introuvable sur {provider} : {model}\n"
                    f"Alias valides : {list(AVAILABLE_MODELS.keys())}\n"
                    f"Ou utilise --model llama-70b / --model luna / --model deepseek"
                )
            print(f"Erreur {provider} inattendue ({model}) : {e}")
            raise
        finally:
            client.close()


def call_llm(prompt, model):
    return _call_llm_raw(SYSTEM_PROMPT, prompt, model)


def call_llm_agent(system_prompt, user_prompt, model):
    return _call_llm_raw(system_prompt, user_prompt, model)


def call_vision_llm(system_prompt, content_parts, model=None):
    """Multimodal chat: content_parts is OpenAI-style user content list (text + image_url)."""
    vision_model = (
        model
        or os.getenv("BIOPACK_VISION_MODEL")
        or "meta/llama-3.2-11b-vision-instruct"
    )
    server_retries = 0
    prompt_chars = sum(len(str(p.get("text", ""))) for p in content_parts if isinstance(p, dict))
    use_openrouter = is_openrouter_model(vision_model)
    while True:
        client = create_client(vision_model)
        try:
            response = client.chat.completions.create(
                model=vision_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content_parts},
                ],
                temperature=0.1,
                max_tokens=2048,
            )
            return _message_text(response.choices[0].message) or None
        except KeyboardInterrupt:
            print("\nInterrompu par l'utilisateur.")
            raise
        except Exception as e:
            txt = str(e).lower()
            if "429" in txt or "rate limit" in txt or "quota" in txt:
                if use_openrouter:
                    if server_retries < len(_SERVER_RETRY_DELAYS):
                        delay = _SERVER_RETRY_DELAYS[server_retries]
                        print(f"\nLimite vision OpenRouter — retry dans {delay}s...")
                        time.sleep(delay)
                        server_retries += 1
                        continue
                    print(f"  [WARN] Vision LLM ({vision_model}) : {e}")
                    raise
                print("\nLimite vision — rotation de cle.")
                _get_key_manager().switch()
                continue
            if _is_transient_llm_error(e) and server_retries < len(_SERVER_RETRY_DELAYS):
                delay = _SERVER_RETRY_DELAYS[server_retries]
                print(f"\nVision timeout — retry dans {delay}s...")
                time.sleep(delay)
                server_retries += 1
                continue
            print(f"  [WARN] Vision LLM ({vision_model}) : {e}")
            raise
        finally:
            client.close()

# =========================
# ARTICLE METADATA (title / DOI / year) — deterministic
# =========================

_DOI_RE = re.compile(
    r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b",
    re.IGNORECASE,
)
_DOI_FILENAME_RE = re.compile(
    r"^(10\.\d{4,9})[_\-](.+)$",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")


def _normalize_doi_value(doi: str | None) -> str | None:
    if not doi or not str(doi).strip():
        return None
    d = str(doi).strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.lower().startswith(prefix):
            d = d[len(prefix):]
    d = d.strip().rstrip(".,;")
    return d or None


def doi_from_filename(pdf_path: str | Path) -> str | None:
    """Recover DOI from literature download filenames (slashes → underscores)."""
    stem = Path(pdf_path).stem.strip()
    m = _DOI_RE.search(stem.replace("_", "/"))
    if m:
        return _normalize_doi_value(m.group(1))
    m = _DOI_FILENAME_RE.match(stem)
    if not m:
        return None
    # 10.1016_j.asej... → 10.1016/j.asej... ; 10.1155_2023_4717905 → 10.1155/2023/4717905
    return _normalize_doi_value(f"{m.group(1)}/{m.group(2).replace('_', '/')}")


def _doi_from_text(text: str | None) -> str | None:
    if not text:
        return None
    m = _DOI_RE.search(text)
    return _normalize_doi_value(m.group(1)) if m else None


def _title_from_first_page_text(text: str | None) -> str | None:
    if not text:
        return None
    skip = re.compile(
        r"^(doi|https?://|www\.|volume|vol\.|pp\.|©|copyright|open access|"
        r"article|research article|original article|received|accepted|"
        r"available online|journal|issn|e-?issn|mdpi|elsevier|springer)",
        re.IGNORECASE,
    )
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    candidates: list[str] = []
    for ln in lines[:50]:
        low = ln.lower()
        if low.startswith("abstract") or low.startswith("keywords"):
            break
        if skip.match(ln):
            continue
        if len(ln) < 20 or len(ln) > 300:
            continue
        if re.fullmatch(r"[\d\s\.\-–—/]+", ln):
            continue
        if ln.isupper() and len(ln) < 40:
            continue
        candidates.append(re.sub(r"\s+", " ", ln))
        if len(candidates) >= 3:
            break
    if not candidates:
        return None
    title = candidates[0]
    if (
        len(candidates) > 1
        and len(candidates[0]) < 90
        and not candidates[0].endswith((".", "?", "!"))
    ):
        title = f"{candidates[0]} {candidates[1]}"
    return title.strip()[:400] or None


def extract_article_metadata(pdf_path: str | Path) -> dict:
    """Deterministic article_title / doi / year from filename, PDF info, first pages."""
    meta = {"article_title": None, "doi": None, "year": None}
    path = Path(pdf_path)
    meta["doi"] = doi_from_filename(path)

    try:
        doc = fitz.open(str(path))
    except Exception as e:
        print(f"  [WARN] Métadonnées article (open) : {e}")
        return meta

    try:
        info = doc.metadata or {}
        pdf_title = (info.get("title") or "").strip()
        if pdf_title and len(pdf_title) >= 15 and not pdf_title.lower().endswith(".pdf"):
            # Skip junk like the filename echoed into /Title
            if pdf_title.lower() != path.stem.lower():
                meta["article_title"] = re.sub(r"\s+", " ", pdf_title)[:400]

        if not meta["doi"]:
            meta["doi"] = _doi_from_text(pdf_title) or _doi_from_text(info.get("subject") or "")

        head_text = ""
        for i in range(min(2, doc.page_count)):
            head_text += (doc[i].get_text("text") or "") + "\n"

        if not meta["doi"]:
            meta["doi"] = _doi_from_text(head_text)

        if not meta["article_title"]:
            meta["article_title"] = _title_from_first_page_text(head_text)

        years = _YEAR_RE.findall(head_text[:2500])
        if years:
            # Prefer a year near the head (publication), last match in copyright block is ok
            meta["year"] = int(years[0])
        if meta["year"] is None:
            y = _YEAR_RE.search(path.stem)
            if y:
                meta["year"] = int(y.group(1))
    finally:
        doc.close()

    return meta


def apply_article_metadata(records: list, article_meta: dict | None) -> list:
    """Fill null article_title / doi / year on every formulation (never overwrite)."""
    if not article_meta or not isinstance(records, list):
        return records
    keys = ("article_title", "doi", "year")
    for rec in records:
        if not isinstance(rec, dict):
            continue
        for k in keys:
            val = article_meta.get(k)
            if val is None or val == "":
                continue
            cur = rec.get(k)
            if cur is None or cur == "":
                rec[k] = val
    return records


# =========================
# PDF -> CHILD CHUNKS + PARENT DOCUMENTS
# =========================

def extract_and_chunk(pdf_path, chunk_size=None, overlap=None):
    """
    Parent Document Retriever indexing.
    Optional chunk_size / overlap override module defaults (Self-RAG re-index).
    """
    chunk_size = int(chunk_size) if chunk_size is not None else CHUNK_SIZE
    overlap = int(overlap) if overlap is not None else CHUNK_OVERLAP
    chunk_size, overlap = clamp_chunk_params(chunk_size, overlap)

    doc = fitz.open(pdf_path)
    children = []
    parents = {}
    child_id = 0
    parent_id_n = 0

    for page_num, page in enumerate(doc):
        text = page.get_text() or ""
        if len(text.strip()) < 50:
            continue

        p_start = 0
        while p_start < len(text):
            parent_text = text[p_start:p_start + PARENT_SIZE]
            if len(parent_text.strip()) < 80:
                break
            parent_id = f"parent_{page_num + 1}_{parent_id_n}"
            parents[parent_id] = {
                "text": parent_text,
                "page": page_num + 1,
            }
            parent_id_n += 1

            c_start = 0
            while c_start < len(parent_text):
                child_text = parent_text[c_start:c_start + chunk_size]
                if len(child_text.strip()) > 40:
                    children.append({
                        "id": f"chunk_{child_id}",
                        "text": child_text,
                        "page": page_num + 1,
                        "parent_id": parent_id,
                    })
                    child_id += 1
                c_start += max(1, chunk_size - overlap)
                if c_start >= len(parent_text):
                    break

            p_start += max(1, PARENT_SIZE - PARENT_OVERLAP)
            if p_start >= len(text):
                break

    doc.close()
    return children, parents


# =========================
# VECTOR DB (ChromaDB) + BGE Reranker
# =========================
from sentence_transformers import SentenceTransformer, CrossEncoder

embedding_model = SentenceTransformer(
    "BAAI/bge-m3",
    trust_remote_code=True
)
reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    trust_remote_code=True
)
def embed(texts):

    if isinstance(texts, str):
        texts = [texts]

    return embedding_model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=False
    ).tolist()
    
def build_vector_store(chunks, name, parents=None):
    """Index child chunks; register parent documents for later expansion."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(name)
    except Exception:
        pass

    if parents is not None:
        PARENT_STORES[name] = parents

    collection = client.create_collection(name=name)

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        cembeddings = embed(texts)
        collection.add(
            ids=[c["id"] for c in batch],
            documents=texts,
            embeddings=cembeddings,
            metadatas=[{
                "page": int(c["page"]),
                "parent_id": str(c.get("parent_id") or ""),
            } for c in batch],
        )
    return collection


def _prefix_query(query):
    return (
        "Represent this sentence for retrieving relevant scientific passages: "
        + query
    )


def retrieve_raw(collection, query, n_results=INITIAL_TOP_K):
    """Initial retrieval with distances, metadatas and ids (for parent expansion)."""
    prefixed = _prefix_query(query)
    query_embedding = embed(prefixed)

    res = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "distances", "metadatas"],
    )

    docs = res["documents"][0] if res.get("documents") and res["documents"][0] else []
    distances = res["distances"][0] if res.get("distances") and res["distances"][0] else []
    metadatas = res["metadatas"][0] if res.get("metadatas") and res["metadatas"][0] else []
    ids = res["ids"][0] if res.get("ids") and res["ids"][0] else []
    return docs, distances, metadatas, ids


def build_initial_coverage(collection):
    """Step 2: build coverage object grouped by scientific theme."""
    coverage = {}
    for theme in COVERAGE_THEMES:
        query = RAG_QUERIES[theme]
        docs, distances, metadatas, ids = retrieve_raw(collection, query)
        coverage[theme] = {
            "chunks": len(docs),
            "mean_distance": float(np.mean(distances)) if distances else 1.0,
            "documents": docs,
            "distances": distances,
            "metadatas": metadatas,
            "ids": ids,
        }
    return coverage


def detect_weak_themes(coverage):
    """Step 3: detect weak categories without calling any LLM."""
    missing = []
    for theme, data in coverage.items():
        if data["chunks"] < LOW_CHUNK:
            missing.append(theme)
        elif data["mean_distance"] > MAX_DISTANCE:
            missing.append(theme)
    return missing


def format_coverage_summary(coverage):
    """Compact summary for the Coverage Agent (stats + short excerpts)."""
    summary = {}
    for theme, data in coverage.items():
        excerpts = [d[:200] for d in data["documents"][:2]]
        summary[theme] = {
            "chunks": data["chunks"],
            "mean_distance": round(data["mean_distance"], 4),
            "excerpts": excerpts,
        }
    return json.dumps(summary, ensure_ascii=False, indent=2)


def call_coverage_agent(coverage, model):
    """Step 4: Coverage Evaluation Agent — called only when heuristics flag weak themes."""
    user_prompt = (
        "Evaluate retrieval coverage for bioplastic formulation extraction.\n\n"
        f"RETRIEVAL SUMMARY BY TOPIC:\n{format_coverage_summary(coverage)}\n\n"
        "Return ONLY JSON."
    )
    raw = call_llm_agent(COVERAGE_AGENT_SYSTEM, user_prompt, model)
    try:
        result = parse_json_response(raw)
        return result[0] if isinstance(result, list) else result
    except ValueError:
        print("  [WARN] Coverage Agent : réponse JSON invalide, fallback heuristique")
        return {"coverage_score": 0.5, "missing": detect_weak_themes(coverage), "new_queries": []}


def rerank(query, docs, top_k=RERANK_TOP_K):
    """Step 6: BGE Reranker — select best passages from pooled retrieval."""
    if not docs:
        return []

    pairs = [[query, d] for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), reverse=True)
    return [doc for _, doc in ranked[:top_k]]


def _select_priority_chunks(coverage, all_docs, top_k=RERANK_TOP_K):
    """
    Rerank per priority theme first so mechanical/barrier text is not crowded out
    by composition/methods chunks, then fill remaining slots with a global rerank.
    Returns selected CHILD chunk texts.
    """
    selected = []
    seen = set()

    for theme, n_slots in PRIORITY_THEME_SLOTS.items():
        theme_docs = coverage.get(theme, {}).get("documents") or []
        if not theme_docs:
            continue
        query = RAG_QUERIES.get(theme, theme)
        ranked = rerank(query, theme_docs, top_k=n_slots)
        for doc in ranked:
            if doc not in seen:
                seen.add(doc)
                selected.append(doc)

    remaining_slots = max(0, top_k - len(selected))
    if remaining_slots and all_docs:
        global_query = " ".join(
            RAG_QUERIES[t]
            for t in ("mechanical", "barrier", "functional", "composition", "processing")
        )
        fillers = rerank(global_query, all_docs, top_k=top_k)
        for doc in fillers:
            if doc not in seen:
                seen.add(doc)
                selected.append(doc)
            if len(selected) >= top_k:
                break

    return selected[:top_k]


def _build_child_to_parent_map(coverage, extra_hits=None):
    """Map child document text -> parent_id from coverage metadatas (+ optional hits)."""
    mapping = {}
    for theme, data in coverage.items():
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        for doc, meta in zip(docs, metas):
            pid = (meta or {}).get("parent_id") or ""
            if pid:
                mapping[doc] = pid
    for hit in extra_hits or []:
        doc, meta = hit.get("document"), hit.get("metadata") or {}
        pid = meta.get("parent_id") or ""
        if doc and pid:
            mapping[doc] = pid
    return mapping


def expand_children_to_parents(child_texts, child_to_parent, article_id, max_parents=MAX_PARENT_DOCS):
    """
    Parent Document Retriever: replace retrieved child chunks by their unique
    parent documents (larger context windows), preserving discovery order.
    """
    parents = PARENT_STORES.get(article_id) or {}
    if not parents:
        # Fallback: no parent store → return children as-is
        return list(child_texts)

    ordered_parents = []
    seen = set()
    for child in child_texts:
        pid = child_to_parent.get(child)
        if not pid or pid in seen:
            continue
        parent = parents.get(pid)
        if not parent:
            continue
        seen.add(pid)
        ordered_parents.append({
            "parent_id": pid,
            "page": parent.get("page"),
            "text": parent.get("text", ""),
        })
        if len(ordered_parents) >= max_parents:
            break

    # If expansion failed for all, fall back to children
    if not ordered_parents:
        return [{"parent_id": None, "page": None, "text": c} for c in child_texts]
    return ordered_parents


def merge_retrieved_context(parent_docs):
    """
    Étape 2 — Merge: concatenate all retrieved parent documents into one
    coherent TEXT_CONTEXT so facts split across chunks stay together.
    """
    parts = []
    for i, p in enumerate(parent_docs):
        page = p.get("page")
        pid = p.get("parent_id") or f"doc_{i+1}"
        header = f"[PARENT {i+1} | page={page} | id={pid}]"
        parts.append(f"{header}\n{p.get('text', '').strip()}")
    return "\n\n".join(parts)


def adaptive_retrieve(collection, model, article_id=None):
    """
    Étape 1 — Retrieve:
      Initial Retrieval -> Coverage -> (Coverage Agent + Query Expansion if needed)
      -> theme-aware BGE Reranker on CHILD chunks
      -> Parent Document expansion
    Returns (parent_docs, coverage, n_children).
    """
    coverage = build_initial_coverage(collection)
    weak = detect_weak_themes(coverage)

    for theme in ("mechanical", "barrier", "functional", "processing"):
        data = coverage.get(theme, {})
        if data.get("chunks", 0) < 3 or data.get("mean_distance", 1.0) > MAX_DISTANCE:
            if theme not in weak:
                weak.append(theme)

    seen = set()
    all_docs = []
    extra_hits = []
    for theme in COVERAGE_THEMES:
        docs = coverage[theme]["documents"]
        metas = coverage[theme].get("metadatas") or []
        for doc, meta in zip(docs, metas):
            if doc not in seen:
                seen.add(doc)
                all_docs.append(doc)
                extra_hits.append({"document": doc, "metadata": meta})

    if weak:
        print(f"  → Couverture faible (heuristique) : {weak}")
        agent_result = call_coverage_agent(coverage, model)
        score = agent_result.get("coverage_score", 0)
        print(f"  → Coverage Agent score : {score:.2f}")

        new_queries = agent_result.get("new_queries", [])
        agent_missing = agent_result.get("missing", [])
        if agent_missing:
            print(f"  → Coverage Agent missing : {agent_missing}")

        theme_expansions = {
            "mechanical": [
                "tensile strength MPa elongation at break % mechanical properties table",
                "Young modulus elastic modulus stress strain results",
            ],
            "barrier": [
                "water vapor permeability WVP WVTR oxygen permeability contact angle",
                "transmittance opacity barrier properties results",
            ],
            "functional": [
                "DPPH ABTS FRAP TPC TFC antioxidant antimicrobial activity",
                "water solubility moisture content biodegradation weight loss",
            ],
            "processing": [
                "drying temperature casting method film thickness pH preparation",
                "stirring time homogenization incorporation inclusion time active agent",
                "essential oil addition mixing time sonication dispersion",
            ],
            "composition": [
                "additive essential oil extract nanoparticle ZnO CNC filler concentration",
                "active compound incorporation rate formulation composition table",
            ],
        }
        for theme, queries in theme_expansions.items():
            if theme in weak or theme in agent_missing:
                new_queries = list(new_queries) + queries

        for q in new_queries:
            docs, _, metas, _ = retrieve_raw(collection, q)
            for doc, meta in zip(docs, metas):
                if doc not in seen:
                    seen.add(doc)
                    all_docs.append(doc)
                    extra_hits.append({"document": doc, "metadata": meta})

        if new_queries:
            print(f"  → Query Expansion : {len(new_queries)} requête(s) supplémentaire(s)")
    else:
        print("  → Couverture OK (heuristique) — pas d'appel Coverage Agent")

    # Étape 1b: select best CHILD chunks
    top_children = _select_priority_chunks(coverage, all_docs, top_k=RERANK_TOP_K)
    print(
        f"  → Étape 1 Retrieve (children) : {len(all_docs)} → {len(top_children)} chunks"
    )

    # Parent Document expansion
    child_to_parent = _build_child_to_parent_map(coverage, extra_hits)
    aid = article_id or getattr(collection, "name", None)
    parent_docs = expand_children_to_parents(
        top_children, child_to_parent, aid, max_parents=MAX_PARENT_DOCS
    )
    print(
        f"  → Parent Document Retriever : {len(top_children)} children → "
        f"{len(parent_docs)} parent document(s)"
    )

    return parent_docs, coverage, len(top_children)


# =========================
# BRANCHE TABLES (Docling) — wrapper autour de tes modules existants
# =========================

_table_extractor = TableExtractor()


def extract_table_records(pdf_path):
    """
    Branche B : extrait les tables du PDF (Docling) puis les parse en records
    structurés via table_parser.parse_tables (modules non modifiés).
    Retourne une liste de dicts (sous-ensemble du schema, déjà numérisé).
    """
    try:
        dataframes = _table_extractor.extract_tables(pdf_path)
    except Exception as e:
        print(f"  [WARN] Extraction des tables échouée : {e}")
        return []

    if not dataframes:
        return []

    try:
        records = parse_tables(dataframes)
    except Exception as e:
        print(f"  [WARN] Parsing des tables échoué : {e}")
        return []

    return records or []


# Null gaps shown in TABLE_DATA (keep short — each null field × N rows bloats the prompt)
_TABLE_GAP_FIELDS = (
    "tensile_strength_mpa",
    "young_modulus_mpa",
    "elongation_at_break_percent",
    "water_vapor_permeability",
    "film_thickness_mm",
    "film_formation_method",
    "plasticizer_type",
    "feedstock",
)


def format_table_records_for_prompt(table_records):
    """
    Serialize table records as compact JSON for the fusion prompt.
    Non-null fields only + a small set of explicit null gaps for TEXT_CONTEXT fill.
    """
    if not table_records:
        return "(no tables extracted / no usable table records found)"

    compact = []
    for r in table_records:
        row = {k: v for k, v in r.items() if v is not None}
        missing = [f for f in _TABLE_GAP_FIELDS if f not in row]
        if missing:
            row["_missing"] = missing
        compact.append(row)

    text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))

    if len(text) > MAX_TABLE_CONTEXT:
        # Drop rows from the end until under budget (keep controls/early formulations)
        while compact and len(text) > MAX_TABLE_CONTEXT:
            compact.pop()
            text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        print(
            f"  [Warning] TABLE_DATA reduit a {len(compact)} ligne(s) "
            f"(<= {MAX_TABLE_CONTEXT} car.)"
        )

    return text


# =========================
# EXTRACTION FUSION (texte RAG + tables) — 3 étapes
# =========================

def extract_with_fusion(collection, model, table_records, article_id=None, pdf_path=None):
    """
    Extraction en 3 étapes (évite la perte d'info répartie entre chunks):
      1. Retrieve  — all relevant child chunks (adaptive RAG)
      2. Merge     — expand to parent documents + concatenate
      3. Extract   — structured JSON from merged TEXT_CONTEXT + TABLE_DATA
         (+ FIGURE_OCR_CONTEXT / optional Vision gap-fill)
    """
    from figure_extractor import extract_figure_ocr_context, figure_ocr_enabled
    from figure_vision import (
        apply_figure_hints,
        collect_null_properties,
        extract_vision_hints,
        figure_vision_enabled,
        format_vision_hints_for_prompt,
    )

    aid = article_id or getattr(collection, "name", None)

    # Étape 1 — Retrieve
    parent_docs, coverage, n_children = adaptive_retrieve(collection, model, article_id=aid)

    # Étape 2 — Merge
    context = merge_retrieved_context(parent_docs)
    print(
        f"  → Étape 2 Merge : {len(parent_docs)} parent(s), "
        f"{len(context)} caractères de TEXT_CONTEXT"
    )
    if len(context) > MAX_CONTEXT:
        context = context[:MAX_CONTEXT]
        print(f"  [Warning] TEXT_CONTEXT tronqué à {MAX_CONTEXT} car.")

    table_data_str = format_table_records_for_prompt(table_records)

    article_meta = extract_article_metadata(pdf_path) if pdf_path else {}
    if article_meta:
        print(
            "  → Métadonnées article : "
            f"title={'oui' if article_meta.get('article_title') else 'non'}, "
            f"doi={article_meta.get('doi') or 'non'}, "
            f"year={article_meta.get('year') or 'non'}"
        )
    article_meta_str = json.dumps(article_meta or {}, ensure_ascii=False)

    figure_ocr_context = ""
    figure_candidates: list = []
    if pdf_path and figure_ocr_enabled():
        figure_ocr_context, figure_candidates = extract_figure_ocr_context(pdf_path)

    # Étape 3 — Extract structured data (OCR figures already in prompt)
    fields_str = json.dumps(FLAT_FIELDS, ensure_ascii=False, separators=(",", ":"))
    user_prompt = USER_PROMPT_TEMPLATE.format(
        article_metadata=article_meta_str,
        table_data=table_data_str,
        context=context,
        fields=fields_str,
        figure_ocr_context=figure_ocr_context or "(none)",
        figure_vision_hints="(none)",
    )
    print(
        f"  → Étape 3 Extract : LLM fusion "
        f"(prompt ~{len(SYSTEM_PROMPT) + len(user_prompt)} car., "
        f"table={len(table_data_str)}, text={len(context)}, "
        f"fig_ocr={len(figure_ocr_context)})"
    )

    raw = call_llm(user_prompt, model)
    records = parse_json_response(raw)
    if not isinstance(records, list):
        records = [records]

    # Gap-fill Vision when properties remain null
    if (
        pdf_path
        and figure_vision_enabled()
        and figure_candidates
        and isinstance(records, list)
    ):
        gaps = collect_null_properties(records, CRITICAL_PROPERTY_FIELDS)
        if gaps:
            print(f"  → Figure Vision gap-fill : {len(gaps)} propriété(s) encore null")
            try:
                hints = extract_vision_hints(
                    figure_candidates,
                    gaps,
                    call_vision=lambda sys_p, parts: call_vision_llm(sys_p, parts),
                )
            except Exception as e:
                print(f"  [WARN] Vision gap-fill skip: {e}")
                hints = []
            if hints:
                print(f"  → {len(hints)} hint(s) Vision — merge nulls only")
                # Optional second-pass context for logging / re-fusion light path:
                # apply deterministically (safer than second full fusion)
                records = apply_figure_hints(records, hints)
                # Also keep hints string available if we ever re-prompt
                _ = format_vision_hints_for_prompt(hints)

    # Always stamp deterministic metadata (LLM often leaves title/doi null)
    records = apply_article_metadata(records, article_meta)
    return records


# =========================
# JSON PARSER (fix json.JSONDecodeError: Extra data, comme convenu)
# =========================

def parse_json_response(text):
    """
    Nettoie et parse la réponse JSON.
    Gère les balises <think>...</think> (modèles reasoning) et utilise
    json.JSONDecoder().raw_decode() pour ignorer toute donnée résiduelle
    après le JSON principal (fix de l'erreur "Extra data").
    """
    if text is None:
        raise ValueError(
            "Aucun JSON valide : reponse LLM vide (content=None). "
            "Avec DeepSeek V4, augmente max_tokens ou baisse reasoning effort."
        )
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```json|```", "", text).strip()
    if not text:
        raise ValueError("Aucun JSON valide dans la reponse (texte vide apres nettoyage).")

    match = re.search(r"(\[.*\]|\{.*\})", text, re.DOTALL)
    if not match:
        raise ValueError(f"Aucun JSON valide dans la réponse :\n{text[:300]}")

    candidate = match.group(1)

    try:
        data, _ = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON invalide même après raw_decode : {e}\n{candidate[:300]}")

    return data if isinstance(data, list) else [data]


# =========================
# PROPERTY GROUPS / VALIDATION (identique à agent1.py)
# =========================

PROPERTY_GROUPS = {
    "mechanical": {"tensile_strength_mpa", "young_modulus_mpa", "elongation_at_break_percent"},
    "functional": {
        "water_solubility_percent", "moisture_content_percent", "biodegradation_percent",
        "DPPH", "ABTS", "FRAP", "TPC", "TFC", "antimicrobian_activity", "opacity",
    },
    "barrier": {
        "water_vapor_permeability", "oxygen_permeability",
        "uv_transmittance_percent", "contact_angle_deg",
    },
    "physical": {"film_thickness_mm", "opacity", "uv_transmittance_percent"},
}

# Any one of these groups is enough for acceptance (mechanical is NOT required).
ACCEPTABLE_PROPERTY_GROUPS = ("mechanical", "barrier", "functional", "physical")

accepted_records = []
rejected_records = []


def call_validation_agent(records, model):
    """Step 8: Scientific Validation Agent — LLM review before rule-based filtering."""
    if not records:
        return records

    compact = [{k: v for k, v in r.items() if v is not None} for r in records]
    user_prompt = (
        "Validate the following extracted bioplastic formulations.\n\n"
        f"FORMULATIONS:\n{json.dumps(compact, ensure_ascii=False, indent=2)}\n\n"
        "Return ONLY JSON with valid_indices and rejections."
    )
    raw = call_llm_agent(VALIDATION_AGENT_SYSTEM, user_prompt, model)
    try:
        result = parse_json_response(raw)
        return result[0] if isinstance(result, list) else result
    except ValueError:
        print("  [WARN] Validation Agent : réponse JSON invalide, validation rule-based uniquement")
        return {"valid_indices": list(range(len(records))), "rejections": []}


def apply_validation_agent(records, model):
    """Filter records using Validation Agent + log rejections."""
    if not records:
        return records

    agent_result = call_validation_agent(records, model)
    valid_indices = set(agent_result.get("valid_indices", list(range(len(records)))))

    for rej in agent_result.get("rejections", []):
        idx = rej.get("index")
        reason = rej.get("reason", "Validation Agent rejection")
        if idx is not None and 0 <= idx < len(records):
            rejected_records.append({"record": records[idx], "reason": f"[Agent] {reason}"})
            print(f"  [Validation Agent] Formulation #{idx+1} rejetée — {reason}")

    kept = [r for i, r in enumerate(records) if i in valid_indices]
    print(f"  → Validation Agent : {len(kept)}/{len(records)} formulation(s) retenue(s)")
    return kept


def is_present(value):
    if value is None:
        return False
    if isinstance(value, str) and value.strip() == "":
        return False
    return True


def validate_moisture_context(record):
    if record.get("moisture_content_percent") is None:
        return True
    ref = record.get("moisture_content_reference")
    if ref is None:
        return False
    if str(ref).lower() != "film":
        record["moisture_content_percent"] = None
    return True


def _group_present(record, group_name):
    return any(
        is_present(record.get(f)) for f in PROPERTY_GROUPS.get(group_name, ())
    )


def has_any_property(record):
    """True if at least one measurable property exists (any family, not only mechanical)."""
    return any(_group_present(record, g) for g in ACCEPTABLE_PROPERTY_GROUPS)


def has_any_composition(record):
    return (
        is_present(record.get("feedstock")) or
        is_present(record.get("polymer_matrix")) or
        is_present(record.get("biopolymer_percent"))
    )


def is_valid_formulation(record):
    if not has_any_composition(record):
        reason = "Missing composition signal"
        rejected_records.append({"record": record, "reason": reason})
        return False, reason
    if not has_any_property(record):
        reason = "No measurable property (mechanical/barrier/functional/physical)"
        rejected_records.append({"record": record, "reason": reason})
        return False, reason
    return True, "OK"


def dataset_quality_score(record):
    """
    Quality score that does NOT require mechanical properties.
    Composition + any property family (barrier/functional/physical/mechanical) is enough
    to clear the acceptance threshold (0.5).
    """
    score = 0.0
    if has_any_composition(record):
        score += 0.3

    # Equal credit for each property family (mechanical is optional).
    present_groups = [g for g in ACCEPTABLE_PROPERTY_GROUPS if _group_present(record, g)]
    if present_groups:
        # One family -> +0.3 (composition+property = 0.6 >= 0.5)
        # Extra families -> +0.1 each (cap later)
        score += 0.3
        score += 0.1 * (len(present_groups) - 1)

    non_null = sum(1 for v in record.values() if is_present(v))
    if non_null > 8:
        score += 0.1
    if non_null > 14:
        score += 0.1

    return min(score, 1.0)


def compute_field_confidence(value):
    if value is None:
        return 0.0
    if isinstance(value, str):
        if value.strip() == "":
            return 0.0
        uncertain_tokens = ["~", "approx", "about", "≈"]
        if any(tok in value.lower() for tok in uncertain_tokens):
            return 0.5
    return 0.9

def add_confidence(record):

    field_conf = {}

    total = 0
    count = 0

    for k,v in record.items():

        if v is None:
            field_conf[k]=0
            continue

        c=compute_field_confidence(v)

        field_conf[k]=c

        total+=c
        count+=1

    record["field_confidence"]=field_conf
    record["extraction_confidence"]= total/count if count else 0

    return record

def is_high_quality(record, threshold=0.6):
    return record.get("extraction_confidence", 0) >= threshold


def infer_missing_composition(record):
    if not is_present(record.get("feedstock")):
        title = str(record.get("article_title", "")).lower()
        if "seaweed" in title:
            record["feedstock"] = "seaweed"


def _matrix_text(record):
    parts = [
        record.get("polymer_matrix"),
        record.get("feedstock"),
        record.get("additives"),
    ]
    return " ".join(str(p) for p in parts if is_present(p))


def is_synthetic_primary_matrix(record):
    """
    Reject when the formulation is synthetic / synthetic-biopolymer only
    (no natural biopolymer signal in polymer_matrix).
    Blends like starch/PLA or chitosan/PVA are kept.
    Pure PLA / PVA / PHB (even if feedstock mentions a plant) are rejected.
    """
    matrix = record.get("polymer_matrix")
    feedstock = record.get("feedstock")
    text = _matrix_text(record)
    if not text.strip():
        return False

    # polymer_matrix alone decides primary matrix: synthetic-only matrix => reject.
    if is_present(matrix):
        m = str(matrix)
        if _SYNTHETIC_TOKEN_RE.search(m) and not _NATURAL_BIOPOLYMER_RE.search(m):
            return True
        if m.strip().lower() in {s.lower() for s in SYNTHETIC}:
            return True

    # No polymer_matrix: fall back to feedstock / combined text.
    if not is_present(matrix):
        if is_present(feedstock):
            f = str(feedstock)
            if f.strip().lower() in {s.lower() for s in SYNTHETIC}:
                return True
            if _SYNTHETIC_TOKEN_RE.search(f) and not _NATURAL_BIOPOLYMER_RE.search(f):
                return True
        has_synthetic = bool(_SYNTHETIC_TOKEN_RE.search(text))
        has_natural = bool(_NATURAL_BIOPOLYMER_RE.search(text))
        if has_synthetic and not has_natural:
            return True

    return False


def _record_provenance(record):
    keys = ("source_page", "source_table_or_figure", "value_source", "property_overrides")
    prov = {k: record[k] for k in keys if record.get(k) is not None}
    return prov or None


def process_record(record, provenance=None):
    validate_moisture_context(record)
    enrich_record_units_and_names(record)
    enrich_record(record, provenance=provenance or _record_provenance(record))
    try:
        record["dataset_quality_score"] = dataset_quality_score(record)
    except Exception:
        record["dataset_quality_score"] = 0.0

    valid, reason = is_valid_formulation(record)
    infer_missing_composition(record)
    if not valid:
        return False, reason

    # Accept barrier/functional/physical-only rows: quality score no longer requires mechanical.
    if not is_high_quality(record) or record["dataset_quality_score"] < 0.5:
        rejected_records.append({
            "record": record,
            "reason": (
                "Low confidence / low dataset quality "
                f"(score={record.get('dataset_quality_score')}, "
                f"conf={record.get('extraction_confidence')})"
            ),
        })
        return False, "Low confidence"

    if is_synthetic_primary_matrix(record):
        rejected_records.append({
            "record": record,
            "reason": "Synthetic / synthetic-biopolymer primary matrix",
        })
        return False, "Synthetic polymer"
    return True, "OK"

def normalize_record(record, article_id):
    normalized = {"article_id": article_id}
    for field in FLAT_FIELDS:
        val = record.get(field, None)
        if val is not None and field not in STR_FIELDS:
            try:
                val = float(str(val).replace(",", "."))
                if val.is_integer():
                    val = int(val)
            except (ValueError, AttributeError):
                pass
        normalized[field] = val
    return normalized


# =========================
# SELF-RAG CHUNKING CRITIC
# =========================

def _chunking_stats(pdf_path, chunks, parents, chunk_size, overlap):
    lengths = [len(c.get("text") or "") for c in chunks] or [0]
    samples = []
    step = max(1, len(chunks) // 5) if chunks else 1
    for c in chunks[::step][:5]:
        t = (c.get("text") or "").replace("\n", " ")
        samples.append(t[:350])
    try:
        page_count = fitz.open(pdf_path).page_count
    except Exception:
        page_count = None
    return {
        "page_count": page_count,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "n_children": len(chunks),
        "n_parents": len(parents),
        "mean_child_len": round(sum(lengths) / max(1, len(lengths)), 1),
        "sample_chunks": samples,
    }


def maybe_rechunk_with_self_rag(pdf_path, chunks, parents, model, enabled=True,
                                chunk_size=None, overlap=None):
    """
    One LLM critic on chunking. At most one re-index with suggested params.
    Returns (chunks, parents, meta_dict).
    """
    chunk_size = int(chunk_size) if chunk_size is not None else CHUNK_SIZE
    overlap = int(overlap) if overlap is not None else CHUNK_OVERLAP
    chunk_size, overlap = clamp_chunk_params(chunk_size, overlap)
    meta = {
        "self_rag_chunking_score": None,
        "chunk_size_used": chunk_size,
        "overlap_used": overlap,
        "self_rag_reindexed": False,
    }
    if not enabled:
        return chunks, parents, meta

    stats = _chunking_stats(pdf_path, chunks, parents, chunk_size, overlap)
    try:
        raw = call_llm_agent(
            CHUNKING_CRITIC_SYSTEM,
            build_chunking_critic_prompt(stats),
            model,
        )
        parsed = parse_json_response(raw)
        obj = parsed[0] if isinstance(parsed, list) else parsed
        result = parse_chunking_critic_result(obj)
    except Exception as e:
        print(f"  [WARN] Self-RAG chunking critic ignore ({e}) — keep defaults")
        return chunks, parents, meta

    meta["self_rag_chunking_score"] = result["chunking_score"]
    print(
        f"  → Self-RAG chunking : score={result['chunking_score']:.2f} "
        f"issues={result['issues']} reindex={result['reindex']}"
    )

    if not should_reindex(result):
        return chunks, parents, meta

    new_size = result["suggested_chunk_size"]
    new_ov = result["suggested_overlap"]
    issues = [str(i).lower() for i in (result.get("issues") or [])]
    if (new_size, new_ov) == (chunk_size, overlap) and "weak_overlap" in issues:
        new_size, new_ov = bump_overlap_for_weak(chunk_size, overlap)
        print(
            f"  → Self-RAG weak_overlap : bump overlap "
            f"{overlap} → {new_ov} (size={new_size})"
        )
    if (new_size, new_ov) == (chunk_size, overlap):
        print("  → Self-RAG : params inchangés — pas de re-index")
        return chunks, parents, meta

    print(f"  → Self-RAG re-index : chunk_size={new_size}, overlap={new_ov}")
    chunks, parents = extract_and_chunk(pdf_path, chunk_size=new_size, overlap=new_ov)
    meta["chunk_size_used"] = new_size
    meta["overlap_used"] = new_ov
    meta["self_rag_reindexed"] = True
    return chunks, parents, meta


# =========================
# PROCESS PDF (fusion complète)
# =========================

def process_pdf(pdf_path, article_id, model, collection_cache=None, self_rag=True):
    print(f"\n[{article_id} | {model}] Traitement : {Path(pdf_path).name}")

    # --- Branche B : tables (Docling) ---
    table_records = extract_table_records(pdf_path)
    print(f"  → Branche tables : {len(table_records)} formulation(s) parsée(s) depuis les tableaux")

    # --- Branche A : texte (Parent Document Retriever + RAG) ---
    if collection_cache is not None and article_id in collection_cache:
        cached = collection_cache[article_id]
        if isinstance(cached, dict):
            collection = cached["collection"]
            PARENT_STORES[article_id] = cached.get("parents") or {}
        else:
            collection = cached
        print(f"  → ChromaDB réutilisée : {collection.count()} vecteurs")
    else:
        chunks, parents = extract_and_chunk(pdf_path)
        print(
            f"  → Parent Document index : {len(parents)} parent(s), "
            f"{len(chunks)} child chunk(s)"
        )
        chunks, parents, rag_meta = maybe_rechunk_with_self_rag(
            pdf_path, chunks, parents, model, enabled=self_rag
        )
        if rag_meta.get("self_rag_reindexed"):
            print(
                f"  → Parent Document re-index : {len(parents)} parent(s), "
                f"{len(chunks)} child chunk(s) "
                f"(size={rag_meta['chunk_size_used']}, "
                f"overlap={rag_meta['overlap_used']})"
            )
        collection = build_vector_store(chunks, article_id, parents=parents)
        print(f"  → ChromaDB : {collection.count()} vecteurs (children)")
        if collection_cache is not None:
            collection_cache[article_id] = {
                "collection": collection,
                "parents": parents,
                "self_rag": rag_meta,
            }

    # --- Fusion 3 étapes (Retrieve → Merge → Extract) + Validation ---
    records = extract_with_fusion(
        collection, model, table_records, article_id=article_id, pdf_path=pdf_path
    )
    print(f"  → {len(records)} formulation(s) extraites par {model}")

    records = apply_validation_agent(records, model)
    # Re-apply after validation (agent may omit title/doi)
    records = apply_article_metadata(records, extract_article_metadata(pdf_path))
    pprint.pprint(records)

    valid_records = []
    for i, r in enumerate(records):
        r = add_confidence(r)
        ok, reason = process_record(r, provenance=_record_provenance(r))
        if ok:
            valid_records.append(normalize_record(r, article_id))
        else:
            print(f"  [Rejeté] Formulation #{i+1} — {reason}")

    print(f"  → {len(valid_records)} formulation(s) valide(s) conservée(s)")
    return valid_records


# =========================
# SAVE / INCREMENTAL (identique à agent1.py)
# =========================

def model_suffix(model):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model)


def incremental_path(model):
    os.makedirs(INCREMENTAL_DIR, exist_ok=True)
    return os.path.join(INCREMENTAL_DIR, f"progress_fusion_{model_suffix(model)}.jsonl")


def append_incremental(model, article_id, pdf_name, records, status="ok", error=None):
    entry = {
        "article_id": article_id,
        "pdf_name": pdf_name,
        "status": status,
        "error": error,
        "records": records,
    }
    path = incremental_path(model)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_incremental(model, present_pdf_names=None):
    """Load resume state. If present_pdf_names is set, skip entries for deleted PDFs."""
    path = incremental_path(model)
    processed_pdf_names = set()
    all_records = []
    skipped_missing = 0

    if not os.path.exists(path):
        return processed_pdf_names, all_records

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            pdf_name = entry.get("pdf_name")
            if (
                present_pdf_names is not None
                and pdf_name
                and pdf_name not in present_pdf_names
            ):
                skipped_missing += 1
                continue
            if pdf_name:
                processed_pdf_names.add(pdf_name)
            all_records.extend(entry.get("records", []))

    if skipped_missing:
        print(
            f"=== Ignore {skipped_missing} entrée(s) de progression "
            f"pour PDF(s) absent(s) du dossier ==="
        )

    return processed_pdf_names, all_records


def reset_incremental(model):
    path = incremental_path(model)
    if os.path.exists(path):
        os.remove(path)


def save_csv(records, model):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"dataset_bioplastic_fusion_{model_suffix(model)}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["article_id"] + FLAT_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(f"\nCSV sauvegardé : {path}  ({len(records)} lignes)")
    return path


def save_json(records, model):
    path = os.path.join(OUTPUT_DIR, f"fusion_extractions_{model_suffix(model)}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"JSON sauvegardé : {path}")
    return path


# =========================
# RUN
# =========================

def run_single_model(model, collection_cache=None, resume=True, self_rag=True):
    # Only PDFs currently on disk — deleted files are intentionally ignored.
    pdfs = sorted(p for p in Path(PDF_FOLDER).glob("*.pdf") if p.is_file())
    present_names = {p.name for p in pdfs}

    if not pdfs:
        print(f"Aucun PDF trouvé dans '{PDF_FOLDER}'.")
        return []

    if not resume:
        reset_incremental(model)

    processed_pdf_names, all_records = load_incremental(
        model, present_pdf_names=present_names
    )

    print(f"\n{'='*60}")
    print(f"=== FUSION | {len(pdfs)} PDF(s) | Modèle : {model} ===")
    if processed_pdf_names:
        print(f"=== Reprise : {len(processed_pdf_names)} PDF(s) déjà traité(s), {len(all_records)} formulation(s) récupérée(s) ===")
    print(f"{'='*60}")

    for i, pdf in enumerate(pdfs):
        article_id = f"A{i+1:03d}"

        if not pdf.is_file():
            print(f"\n[{article_id} | {model}] Ignoré (fichier absent) : {pdf.name}")
            continue

        if pdf.name in processed_pdf_names:
            print(f"\n[{article_id} | {model}] Ignoré (déjà traité) : {pdf.name}")
            continue

        try:
            recs = process_pdf(str(pdf), article_id, model, collection_cache, self_rag=self_rag)
            all_records.extend(recs)
            append_incremental(model, article_id, pdf.name, recs, status="ok")
        except FileNotFoundError:
            print(f"\n[{article_id} | {model}] Ignoré (fichier absent) : {pdf.name}")
            continue
        except Exception as e:
            err = str(e).lower()
            if "no such file" in err or "cannot find the file" in err:
                print(f"\n[{article_id} | {model}] Ignoré (fichier absent) : {pdf.name}")
                continue
            print(f"  [ERREUR] {pdf.name} ({model}) : {e}")
            append_incremental(model, article_id, pdf.name, [], status="error", error=str(e))

        if i < len(pdfs) - 1:
            time.sleep(PAUSE_BETWEEN)

    if all_records:
        save_csv(all_records, model)
        save_json(all_records, model)
        print(f"\n=== Terminé ({model}) : {len(all_records)} formulation(s) au total ===")
    else:
        print(f"\n=== Aucune formulation valide extraite ({model}). ===")

    return all_records


def export_progress(model):
    path = incremental_path(model)
    if not os.path.exists(path):
        print(f"Aucune progression trouvée pour le modèle '{model}' ({path} inexistant).")
        return

    all_records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            all_records.extend(entry.get("records", []))

    if not all_records:
        print("  → Aucune formulation valide à exporter.")
        return

    save_csv(all_records, model)
    save_json(all_records, model)


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agent Fusion - Adaptive Agentic RAG + Tables Docling")
    parser.add_argument("--model", type=str, default=None,
                         help=f"Alias ou id modele. Raccourcis : {list(AVAILABLE_MODELS.keys())}")
    parser.add_argument("--fresh", action="store_true",
                         help="Ignore la progression sauvegardée et repart de zéro.")
    parser.add_argument("--export-progress", action="store_true",
                         help="N'extrait rien : génère CSV/JSON depuis la progression sauvegardée.")
    parser.add_argument("--self-rag", dest="self_rag", action="store_true", default=True,
                        help="Enable per-PDF Self-RAG chunking critic (default ON).")
    parser.add_argument("--no-self-rag", dest="self_rag", action="store_false",
                        help="Disable Self-RAG chunking critic; use default CHUNK_SIZE/OVERLAP.")
    parser.add_argument(
        "--langsmith-project",
        default=None,
        help=(
            "LangSmith project (default: biopackaging-luna for Luna, "
            "biopackaging-deepseek for DeepSeek, else biopackaging-agentic)"
        ),
    )
    args = parser.parse_args()

    os.makedirs(PDF_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)

    model = resolve_model(args.model)
    configure_langsmith_for_model(model, project=args.langsmith_project)
    if is_openrouter_model(model):
        print(f"  → Provider OpenRouter | model={model}")
    else:
        print(f"  → Provider NVIDIA | model={model}")

    if args.export_progress:
        export_progress(model)
    else:
        run_single_model(model, resume=not args.fresh, self_rag=args.self_rag)
