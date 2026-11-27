"""Command line entry point: ``python -m serve`` starts the local API."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import uvicorn

from .app import create_app
from .config import Settings
from .runner import ModelRunner


def build_parser() -> argparse.ArgumentParser:
    env = Settings.from_env()
    parser = argparse.ArgumentParser(
        prog="python -m serve",
        description=(
            "Serve Tencent WePocketModel 1.0 2B GGUF through an "
            "OpenAI-compatible localhost API."
        ),
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--context-size", type=int, default=None)
    parser.add_argument("--gguf-variant", choices=["q4", "bf16"], default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--request-timeout", type=float, default=None)
    parser.add_argument("--log-level", default=None)
    parser.add_argument("--gguf-library", type=Path, default=None)
    parser.add_argument("--trust-model-code", action="store_true", default=None)
    parser.add_argument(
        "--lazy",
        action="store_true",
        default=None,
        help="load the model on the first request instead of at startup",
    )
    # Kept for explicit reference; defaults come from the environment.
    parser.set_defaults(
        model_dir=env.model_dir,
        host=env.host,
        port=env.port,
        threads=env.threads,
        context_size=env.context_size,
        gguf_variant=env.gguf_variant,
        max_output_tokens=env.max_output_tokens,
        request_timeout=env.request_timeout,
        log_level=env.log_level,
        gguf_library=env.gguf_library,
        trust_model_code=env.trust_model_code,
        lazy=env.lazy_load,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = replace(
        Settings.from_env(),
        model_dir=args.model_dir.expanduser(),
        host=args.host,
        port=args.port,
        threads=args.threads,
        context_size=args.context_size,
        gguf_variant=args.gguf_variant,
        max_output_tokens=args.max_output_tokens,
        request_timeout=args.request_timeout,
        log_level=args.log_level,
        gguf_library=args.gguf_library.expanduser() if args.gguf_library else None,
        trust_model_code=args.trust_model_code,
        lazy_load=args.lazy,
    )
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    logger = logging.getLogger("serve")
    logger.info(
        "starting WePocketModel API on http://%s:%d (model=%s, context=%d, threads=%d)",
        settings.host,
        settings.port,
        settings.model_id,
        settings.context_size,
        settings.threads,
    )
    app = create_app(settings, runner=ModelRunner(settings))
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level)


if __name__ == "__main__":
    main()
