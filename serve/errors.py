"""Typed errors that map cleanly onto OpenAI-style HTTP error responses."""

from __future__ import annotations


class AdapterError(Exception):
    """An error that can be returned to an OpenAI-compatible client."""

    status_code: int = 400
    code: str = "invalid_request_error"
    error_type: str = "invalid_request_error"

    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.param = param

    def payload(self) -> dict:
        error = {
            "message": self.message,
            "type": self.error_type,
            "code": self.code,
        }
        if self.param is not None:
            error["param"] = self.param
        return {"error": error}


class ValidationError(AdapterError):
    """Malformed request content (messages, tools, parameters)."""


class ToolRequestError(ValidationError):
    """Unsupported or malformed tool definitions."""


class ContextLimitError(AdapterError):
    """The prompt plus requested generation exceeds the native context."""

    code = "context_length_exceeded"
    error_type = "invalid_request_error"


class UnsupportedFeatureError(AdapterError):
    """A request uses a feature this deterministic adapter cannot honour."""

    status_code = 400
    code = "unsupported_feature"
    error_type = "invalid_request_error"


class ModelNotReadyError(AdapterError):
    """The model is still loading or failed to load."""

    status_code = 503
    code = "model_not_ready"
    error_type = "server_error"


class ServerBusyError(AdapterError):
    """Another inference request holds the single CPU inference slot."""

    status_code = 503
    code = "server_busy"
    error_type = "server_error"
