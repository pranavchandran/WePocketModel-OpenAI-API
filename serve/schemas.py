"""Pydantic models for the OpenAI-compatible request surface."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    """One chat message.  Content is validated further in ``prompt``."""

    role: str
    content: str | list[Any] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    """The subset of OpenAI chat completions we support, plus tolerant extras."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[Message]
    stream: bool = False
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    n: int | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    stream_options: dict[str, Any] | None = None
    user: str | None = None


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[dict[str, Any]] = Field(default_factory=list)
