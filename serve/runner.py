"""Singleton model lifecycle and the single-inference scheduling slot.

The GGUF runtime is heavy (language weights, FP32 visual/task tensors, native
KV cache) and its native context is not re-entrant.  This runner therefore:

* loads the model exactly once per server process;
* keeps it resident between requests;
* allows only one inference at a time (the laptop has one CPU budget);
* reports honest status/RSS for health checks and benchmarks.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from .config import Settings
from .errors import ModelNotReadyError, ServerBusyError
from .prompt import (
    PromptInputs,
    TokenStream,
    generate_tokens,
    render_prompt,
)

logger = logging.getLogger(__name__)

try:  # psutil is part of the existing environment; keep a fallback anyway.
    import psutil
except Exception:  # pragma: no cover - only hit on stripped installations
    psutil = None  # type: ignore[assignment]


class ModelRunner:
    """Owns the loaded WePocketModel GGUF runtime."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.runtime: Any = None
        self.load_seconds: float | None = None
        self.load_error: BaseException | None = None
        self._load_lock = threading.Lock()
        self._ready = threading.Event()
        self._started = False
        self._slot = threading.Lock()
        self._peak_rss_mb = 0.0

    # ------------------------------------------------------------------ load
    def start_loading(self) -> None:
        """Kick off background loading exactly once (safe to call repeatedly)."""
        with self._load_lock:
            if self._started:
                return
            self._started = True
        thread = threading.Thread(
            target=self._load, name="wepm-model-load", daemon=True
        )
        thread.start()

    def _load(self) -> None:
        started = time.monotonic()
        try:
            import torch

            from .text_runtime import TextOnlyUniModelGGUF

            # Match inference/infer.py: one inter-op thread keeps CPU work
            # serialized while the native context supplies compute threads.
            torch.set_num_threads(self.settings.threads)
            torch.set_num_interop_threads(1)
            logger.info(
                "loading %s (variant=%s, context=%d, threads=%d)",
                self.settings.model_dir,
                self.settings.gguf_variant,
                self.settings.context_size,
                self.settings.threads,
            )
            self.runtime = TextOnlyUniModelGGUF(
                self.settings.model_dir,
                variant=self.settings.gguf_variant,
                library=self.settings.gguf_library,
                context_size=self.settings.context_size,
                threads=self.settings.threads,
                trust_model_code=self.settings.trust_model_code,
            )
            self.load_seconds = time.monotonic() - started
            self._update_peak_rss()
            logger.info("model ready in %.1fs", self.load_seconds)
        except BaseException as exc:  # noqa: BLE001 - surfaced through /health
            self.load_seconds = time.monotonic() - started
            self.load_error = exc
            logger.exception("model loading failed after %.1fs", self.load_seconds)
        finally:
            self._ready.set()

    def ensure_ready(self, timeout: float | None = None) -> Any:
        """Return the runtime, or raise a client-visible error."""
        if self.runtime is not None:
            return self.runtime
        if not self._started:
            self.start_loading()
        if not self._ready.wait(timeout):
            raise ModelNotReadyError(
                "the model is still loading; retry after a few seconds"
            )
        if self.load_error is not None:
            raise ModelNotReadyError(f"model loading failed: {self.load_error}")
        if self.runtime is None:  # pragma: no cover - defensive
            raise ModelNotReadyError("model is not loaded")
        return self.runtime

    # -------------------------------------------------------------- inference
    @contextmanager
    def inference_slot(self, timeout: float | None):
        """Serialize inference; a second request waits or fails fast."""
        acquired = self._slot.acquire(timeout=timeout if timeout is not None else -1)
        if not acquired:
            raise ServerBusyError(
                "another inference request is using the model; try again shortly"
            )
        try:
            yield
        finally:
            self._slot.release()

    def render(self, messages: list[dict], tools: Any) -> PromptInputs:
        """Tokenize and embed a conversation without touching the native cache."""
        runtime = self.ensure_ready(self.settings.request_timeout)
        return render_prompt(runtime, messages, tools)

    def token_stream(
        self,
        inputs: PromptInputs,
        max_new_tokens: int,
        stop_sequences: Any = (),
    ) -> TokenStream:
        """Create a token stream; caller must hold :meth:`inference_slot`."""
        if self.runtime is None:
            raise ModelNotReadyError("model is not loaded")
        return TokenStream(self.runtime, inputs, max_new_tokens, stop_sequences)

    def generate(
        self,
        inputs: PromptInputs,
        max_new_tokens: int,
        stop_sequences: Any = (),
    ):
        """Run one complete generation under the inference slot."""
        self.ensure_ready(self.settings.request_timeout)
        with self.inference_slot(self.settings.request_timeout):
            result = generate_tokens(
                self.runtime, inputs, max_new_tokens, stop_sequences
            )
        self._update_peak_rss()
        return result

    # ----------------------------------------------------------------- state
    def _update_peak_rss(self) -> None:
        rss = self.memory_rss_mb()
        if rss > self._peak_rss_mb:
            self._peak_rss_mb = rss

    def memory_rss_mb(self) -> float:
        if psutil is None:  # pragma: no cover
            return 0.0
        try:
            return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        except Exception:  # pragma: no cover - psutil can fail in containers
            return 0.0

    def health(self) -> dict:
        if self.runtime is not None:
            status = "ready"
        elif self.load_error is not None:
            status = "error"
        elif self._started:
            status = "loading"
        else:
            status = "idle"
        return {
            "status": status,
            "model": self.settings.model_id,
            "backend": "gguf",
            "loaded": self.runtime is not None,
            "load_seconds": self.load_seconds,
            "load_error": str(self.load_error) if self.load_error else None,
            "rss_mb": self.memory_rss_mb(),
            "peak_rss_mb": round(self._peak_rss_mb, 1),
            "context_size": self.settings.context_size,
            "threads": self.settings.threads,
            "inference_busy": self._slot.locked(),
        }

    def close(self) -> None:
        runtime, self.runtime = self.runtime, None
        if runtime is not None and hasattr(runtime, "close"):
            runtime.close()
        gc.collect()
