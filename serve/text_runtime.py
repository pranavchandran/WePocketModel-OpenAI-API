"""Memory-lean GGUF runtime used by the text-only API adapter.

Why this exists
---------------
``inference/gguf_runtime.UniModelGGUF`` is correct and complete, but its
constructor always:

1. materialises *every* auxiliary tensor as FP32 (the 670 MB BF16 multimodal
   file becomes ~1.34 GB), and
2. instantiates the ~300M-parameter FP32 vision tower (~1.2 GB) before copying
   the visual weights into it.

On the target laptop WSL exposes only ~3.7 GiB, and that combined peak does
not fit.  OpenCode coding sessions are text-only, so this subclass performs the
same bundle validation and loads the same task modules (slots, embedding head,
decision head, MGVB) while:

* streaming auxiliary tensors one at a time and discarding ``model.visual.*``,
  which the text generation path never touches;
* leaving ``self.vision`` as ``None``.

Image requests are rejected earlier by :mod:`serve.prompt`, so the missing
vision tower cannot surprise a client.  Nothing in ``inference/`` is modified;
this subclass reuses ``UniModelGGUF.generate``/``close`` and
``WePMRuntime._load_task_modules`` unchanged.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import torch

from checkpoint import LLAMA_CPP_COMMIT, select_runtime_sources
from common import load_contracts, validate_architecture
from .errors import UnsupportedFeatureError
from gguf_runtime import NativeText, TensorStore, UniModelGGUF, library_path


class TextOnlyUniModelGGUF(UniModelGGUF):
    """UniModelGGUF without the unused vision tower or full aux FP32 copy."""

    def __init__(
        self,
        model_dir,
        *,
        variant: str = "q4",
        library=None,
        context_size: int = 4096,
        threads: int = 8,
        trust_model_code: bool = False,
    ) -> None:
        # Deliberately does NOT call super().__init__: the parent constructor
        # would immediately allocate the vision tower and the full aux dict.
        self.native = None
        self.model_dir = Path(model_dir).resolve()
        manifest = json.loads((self.model_dir / "bundle.json").read_text())
        if (
            manifest.get("format") != "wepm-gguf-release-v1"
            or manifest.get("llama_cpp_commit") != LLAMA_CPP_COMMIT
        ):
            raise ValueError("unsupported WePM GGUF bundle or llama.cpp revision")
        language_name = manifest["language_variants"].get(variant)
        if not language_name:
            raise ValueError(f"GGUF variant {variant!r} is missing from bundle.json")
        auxiliary_name = "multimodal-BF16.gguf"
        for name in (language_name, auxiliary_name):
            path = self.model_dir / name
            expected = manifest["files"].get(name)
            if (
                Path(name).name != name
                or not expected
                or not path.is_file()
                or path.stat().st_size != expected["bytes"]
            ):
                raise ValueError(f"missing or incomplete GGUF weight file: {path}")

        for directory, table in (
            (self.model_dir, manifest["asset_sha256"]),
            (self.model_dir / "runtime_sources", manifest["runtime_source_sha256"]),
        ):
            for name, expected in table.items():
                if (
                    Path(name).name != name
                    or hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    != expected
                ):
                    raise ValueError(f"GGUF asset integrity mismatch: {name}")

        native_library = library_path(manifest["llama_cpp_commit"], library)
        self.config = json.loads((self.model_dir / "config.json").read_text())
        runtime_sources = select_runtime_sources(
            self.model_dir, trust_model_code=trust_model_code
        )
        self.contracts = load_contracts(runtime_sources)
        self.decision_config = validate_architecture(self.config, self.contracts)
        self.device, self.dtype = torch.device("cpu"), torch.float32
        language = self.model_dir / language_name
        self.language = TensorStore(language)

        # Stream auxiliary tensors instead of building one large FP32 dict.
        # Visual tensors are skipped because text generation never calls them.
        auxiliary = TensorStore(self.model_dir / auxiliary_name)
        state = {}
        for name in list(auxiliary.tensors):
            if name.startswith("model.visual."):
                continue
            state[name] = auxiliary.tensor(name)
        del auxiliary
        gc.collect()

        self.vision = None
        self._load_task_modules(runtime_sources, state)
        self.native = NativeText(language, native_library, context_size, threads)
        text_config = self.config["text_config"]
        if (
            self.native.width != text_config["hidden_size"]
            or self.native.vocabulary != text_config["vocab_size"]
        ):
            self.close()
            raise ValueError("GGUF language dimensions differ from model config")

    def _vision_features(self, pixels, grid):
        raise UnsupportedFeatureError(
            "this server runs the text-only GGUF backend; image input is not "
            "supported"
        )
