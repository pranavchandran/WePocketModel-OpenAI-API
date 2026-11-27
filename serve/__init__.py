"""Local OpenAI-compatible API adapter for Tencent WePocketModel GGUF.

This package is an *adapter*: it never replaces the inference code in
``inference/``.  It imports the original GGUF runtime and exposes it over
HTTP so OpenCode (or any OpenAI-compatible client) can talk to the model.

The original ``inference/`` modules use flat imports such as
``from checkpoint import ...``, so that directory is placed on ``sys.path``
exactly like ``inference/infer_cpu.py`` expects.  The adapter's own modules
use relative imports, keeping one canonical module instance per file.

The original Tencent implementation stays untouched on purpose.
"""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
INFERENCE_DIR = REPO_ROOT / "inference"

if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

__all__ = ["INFERENCE_DIR", "REPO_ROOT", "PACKAGE_DIR"]
