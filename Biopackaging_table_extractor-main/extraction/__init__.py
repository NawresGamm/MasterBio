"""Extraction agent package: Adaptive RAG + Docling + table parser."""
import sys
from pathlib import Path

_DIR = Path(__file__).parent
_ROOT = _DIR.parent

# Intra-package imports (agentfusion, table_extractor, table_parser, column_detector)
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

# Cross-package imports (shared.agentic_config)
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
