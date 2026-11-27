"""Configuration for the local WePocketModel API server.

Configuration is deliberately separate from business logic.  Every value can
be set with a ``WEPM_SERVER_*`` environment variable, a CLI flag, or the
defaults below.  Nothing here talks to the model directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DEFAULT_MODEL_ID = "wepocketmodel-2b"
DEFAULT_MODEL_DIR = Path.home() / "WePocketModel" / "checkpoints" / "WePocketModel1.0-2B-GGUF-q4"
ENV_PREFIX = "WEPM_SERVER_"


@dataclass(frozen=True)
class Settings:
    """Immutable server settings."""

    model_dir: Path = DEFAULT_MODEL_DIR
    model_id: str = DEFAULT_MODEL_ID
    host: str = "127.0.0.1"
    port: int = 8000
    threads: int = 4
    context_size: int = 8192
    gguf_variant: str = "q4"
    max_output_tokens: int = 512
    request_timeout: float = 1800.0
    log_level: str = "info"
    trust_model_code: bool = False
    gguf_library: Path | None = None
    lazy_load: bool = False

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty")
        if self.threads < 1:
            raise ValueError("threads must be positive")
        # The native runtime enforces a minimum of 128 and a maximum useful
        # budget for this laptop.  Keep validation in one place.
        if self.context_size < 128:
            raise ValueError("context_size must be at least 128")
        if not 1 <= self.max_output_tokens <= 512:
            raise ValueError("max_output_tokens must be in [1, 512]")
        if self.request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        if self.gguf_variant not in {"q4", "bf16"}:
            raise ValueError("gguf_variant must be 'q4' or 'bf16'")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from ``WEPM_SERVER_*`` variables (or ``os.environ``)."""
        source = os.environ if env is None else env

        def get(name: str, default):
            return source.get(ENV_PREFIX + name, default)

        library = get("GGUF_LIBRARY", None)
        return cls(
            model_dir=Path(get("MODEL_DIR", str(DEFAULT_MODEL_DIR))).expanduser(),
            model_id=get("MODEL_ID", DEFAULT_MODEL_ID),
            host=get("HOST", "127.0.0.1"),
            port=int(get("PORT", 8000)),
            threads=int(get("THREADS", 8)),
            context_size=int(get("CONTEXT_SIZE", 4096)),
            gguf_variant=get("GGUF_VARIANT", "q4"),
            max_output_tokens=int(get("MAX_OUTPUT_TOKENS", 512)),
            request_timeout=float(get("REQUEST_TIMEOUT", 1800.0)),
            log_level=get("LOG_LEVEL", "info"),
            trust_model_code=get("TRUST_MODEL_CODE", "0").lower() in {"1", "true", "yes"},
            gguf_library=Path(library).expanduser() if library else None,
            lazy_load=get("LAZY_LOAD", "0").lower() in {"1", "true", "yes"},
        )
