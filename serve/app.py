"""FastAPI application exposing the local model through OpenAI-shaped routes."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from .schemas import ChatRequest
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import service
from .config import Settings
from .errors import AdapterError
from .runner import ModelRunner

logger = logging.getLogger(__name__)


def create_app(settings: Settings, runner: ModelRunner | None = None) -> FastAPI:
    """Build the app.  ``runner`` is injectable for tests."""
    runner = runner if runner is not None else ModelRunner(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Loading runs in a background thread so /health stays responsive and
        # can report "loading" instead of silently blocking startup.
        if not settings.lazy_load:
            runner.start_loading()
        yield
        runner.close()

    app = FastAPI(
        title="WePocketModel Local API",
        version="1.0.0",
        summary=(
            "OpenAI-compatible adapter for Tencent WePocketModel 1.0 2B GGUF "
            "running on CPU."
        ),
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.runner = runner

    @app.exception_handler(AdapterError)
    async def _adapter_error(_: Request, exc: AdapterError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.payload())

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error.get('loc', []))}: {error.get('msg')}"
            for error in exc.errors()
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": details or "invalid request",
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": str(exc.detail),
                    "type": "invalid_request_error",
                    "code": "invalid_request_error",
                }
            },
        )

    @app.exception_handler(Exception)
    async def _unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled server error")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": f"internal server error: {exc}",
                    "type": "server_error",
                    "code": "internal_error",
                }
            },
        )

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, Any]:
        return runner.health()

    @app.get("/v1/models", tags=["openai"])
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": settings.model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "tencent-wepm",
                }
            ],
        }

    @app.post("/v1/chat/completions", tags=["openai"])
    def chat_completions(request: ChatRequest):
        prepared = service.prepare(request, settings, runner)
        if request.stream:
            return StreamingResponse(
                service.stream_sse(prepared, runner),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        return service.complete(prepared, runner)

    return app
