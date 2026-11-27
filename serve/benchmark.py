"""Benchmark the real GGUF runtime for one thread/context configuration.

Each invocation is a fresh process because the native KV cache is allocated at
load time.  Example::

    python -m serve.benchmark --threads 8 --context-size 4096 --tokens 64

Prints a single JSON object on stdout (human-readable progress on stderr).
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import sys
import time
from pathlib import Path

import torch

from .prompt import (
    TokenStream,
    normalize_messages,
    render_prompt,
)


def _rss_mb() -> float:
    """Current RSS in MiB (Linux)."""
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:  # pragma: no cover
        return 0.0


def _peak_rss_mb() -> float:
    """Peak RSS of this process in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports kilobytes, macOS bytes.  This project targets Linux/WSL.
    return round(usage.ru_maxrss / 1024, 1)


def _mem_available_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--variant", default="q4")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--prompt", default="Write a Python function is_prime(n).")
    parser.add_argument(
        "--tools",
        action="store_true",
        help="include two representative tool schemas in the prompt",
    )
    parser.add_argument("--trust-model-code", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    result: dict = {
        "config": {
            "model_dir": str(args.model_dir),
            "variant": args.variant,
            "threads": args.threads,
            "context_size": args.context_size,
            "max_new_tokens": args.tokens,
        }
    }
    started = time.monotonic()
    from .text_runtime import TextOnlyUniModelGGUF

    runtime = TextOnlyUniModelGGUF(
        args.model_dir,
        variant=args.variant,
        library=args.library,
        context_size=args.context_size,
        threads=args.threads,
        trust_model_code=args.trust_model_code,
    )
    result["load_seconds"] = round(time.monotonic() - started, 2)
    result["rss_after_load_mb"] = _rss_mb()
    result["peak_rss_after_load_mb"] = _peak_rss_mb()
    print(
        f"loaded in {result['load_seconds']}s, rss={result['rss_after_load_mb']} MiB",
        file=sys.stderr,
    )

    messages = normalize_messages([{"role": "user", "content": args.prompt}])
    tools = None
    if args.tools:
        from .tools import normalize_tools

        tools = normalize_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
            ]
        )
    render_start = time.monotonic()
    inputs = render_prompt(runtime, messages, tools)
    result["render_seconds"] = round(time.monotonic() - render_start, 2)
    result["prompt_tokens"] = inputs.token_count
    print(
        f"rendered {inputs.token_count} tokens in {result['render_seconds']}s",
        file=sys.stderr,
    )

    stream = TokenStream(runtime, inputs, args.tokens)
    generated = 0
    started = time.monotonic()
    for _token_id, _piece in stream:
        generated += 1
    result["generated_tokens"] = generated
    result.update(
        {
            "generation_seconds": round(stream.seconds, 2),
            "prefill_seconds": round(stream.prefill_seconds, 2),
            "decode_seconds": round(stream.decode_seconds, 2),
            "tokens_per_second": round(generated / max(stream.decode_seconds, 1e-6), 2),
            "finish_reason": stream.finish_reason,
            "text_chars": len(stream.text),
            "rss_after_generation_mb": _rss_mb(),
            "peak_rss_mb": _peak_rss_mb(),
            "mem_available_mb": _mem_available_mb(),
        }
    )
    runtime.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
