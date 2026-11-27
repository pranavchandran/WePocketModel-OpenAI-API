"""Business logic behind the OpenAI-compatible endpoints.

Kept separate from the HTTP layer so it can be unit-tested without a server
and so the model lifecycle stays in ``runner.py``.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Iterator

from .config import Settings
from .errors import AdapterError, ContextLimitError, ToolRequestError, UnsupportedFeatureError
from .prompt import PromptInputs, normalize_messages
from .schemas import ChatRequest
from .tools import (
    STREAM_TRIGGER,
    ToolCatalog,
    holdback_length,
    normalize_tools,
    parse_tool_calls,
)

logger = logging.getLogger(__name__)

_TOOL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL | re.IGNORECASE)


class ModelNotFound(AdapterError):
    status_code = 404
    code = "model_not_found"
    error_type = "invalid_request_error"


@dataclass
class PreparedRequest:
    request: ChatRequest
    model_id: str
    inputs: PromptInputs
    parse_catalog: ToolCatalog
    effective_max_tokens: int
    stop_sequences: list[str]
    ignored: list[str]


def prepare(request: ChatRequest, settings: Settings, runner: Any) -> PreparedRequest:
    """Validate one chat-completion request and render its prompt.

    Rendering happens here (before streaming starts) so malformed requests and
    context overflow return a real JSON error instead of a broken SSE stream.
    """
    model_id = request.model or settings.model_id
    if request.model is not None and request.model != settings.model_id:
        raise ModelNotFound(
            f"model {request.model!r} is not served here; this endpoint serves "
            f"{settings.model_id!r}",
            param="model",
        )
    if request.n is not None and request.n != 1:
        raise UnsupportedFeatureError("`n` must be 1; this backend generates one choice")
    if request.response_format is not None:
        raise UnsupportedFeatureError(
            "`response_format` is not supported by the deterministic GGUF backend"
        )

    ignored: list[str] = []
    if request.temperature not in (None, 0):
        ignored.append(
            f"temperature={request.temperature} ignored: the native runtime is greedy"
        )
    if request.top_p not in (None, 1):
        ignored.append(f"top_p={request.top_p} ignored: the native runtime is greedy")
    if request.seed is not None:
        ignored.append("seed ignored: the native runtime is deterministic")
    for item in ignored:
        logger.warning(item)

    # OpenAI clients use either max_tokens or max_completion_tokens; accept
    # both so OpenCode's provider settings do not silently change the budget.
    requested_max = request.max_tokens
    if requested_max is None:
        requested_max = request.max_completion_tokens
    if requested_max is None:
        effective_max = settings.max_output_tokens
    else:
        if requested_max < 1:
            raise UnsupportedFeatureError("`max_tokens` must be positive")
        effective_max = min(requested_max, settings.max_output_tokens)
        if effective_max < requested_max:
            logger.warning(
                "clamped max_tokens from %d to the configured ceiling %d",
                requested_max,
                settings.max_output_tokens,
            )

    stop_sequences = _normalize_stop(request.stop)
    messages = normalize_messages([message.model_dump() for message in request.messages])
    catalog = normalize_tools(request.tools)
    selected = _apply_tool_choice(request.tool_choice, catalog)

    inputs = runner.render(messages, selected)
    context_limit = settings.context_size
    if inputs.token_count + effective_max > context_limit:
        raise ContextLimitError(
            f"prompt uses {inputs.token_count} tokens and max_tokens is "
            f"{effective_max}, which exceeds the configured context window of "
            f"{context_limit}. Shorten the conversation/tool schemas or restart "
            f"the server with a larger --context-size.",
        )
    return PreparedRequest(
        request=request,
        model_id=model_id,
        inputs=inputs,
        parse_catalog=selected,
        effective_max_tokens=effective_max,
        stop_sequences=stop_sequences,
        ignored=ignored,
    )


def _openai_finish(native_reason: str) -> str:
    """Translate runtime finish labels to the OpenAI vocabulary."""
    return {"eos": "stop", "stop": "stop", "length": "length"}.get(
        native_reason, "stop"
    )


def _normalize_stop(stop: Any) -> list[str]:
    if stop is None:
        return []
    raw = [stop] if isinstance(stop, str) else stop
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise UnsupportedFeatureError("`stop` must be a string or a list of strings")
    sequences = [item for item in raw if item]
    if len(sequences) > 4:
        raise UnsupportedFeatureError("at most four `stop` sequences are supported")
    return sequences


def _apply_tool_choice(tool_choice: Any, catalog: ToolCatalog) -> ToolCatalog:
    if tool_choice is None:
        return catalog
    if isinstance(tool_choice, str):
        if tool_choice == "auto":
            return catalog
        if tool_choice == "required":
            return catalog
        if tool_choice == "none":
            return ToolCatalog([])
        raise ToolRequestError(
            f"unsupported tool_choice {tool_choice!r}; use auto, none, required, "
            "or a specific function object"
        )
    if isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        if tool_choice.get("type", "function") != "function" or not isinstance(name, str):
            raise ToolRequestError(
                "tool_choice object must be {'type': 'function', "
                "'function': {'name': '...'}}"
            )
        if name not in catalog.by_name:
            raise ToolRequestError(
                f"tool_choice names {name!r}, which is not in `tools`"
            )
        return ToolCatalog(
            [tool for tool in catalog.tools if tool["function"]["name"] == name]
        )
    raise ToolRequestError("tool_choice must be a string or an object")


# --------------------------------------------------------------------- non-stream
def complete(prepared: PreparedRequest, runner: Any) -> dict:
    """Generate a full completion and build an OpenAI response object."""
    result = runner.generate(
        prepared.inputs, prepared.effective_max_tokens, prepared.stop_sequences
    )
    text = result.text
    calls, warnings = parse_tool_calls(text, prepared.parse_catalog)
    for warning in warnings:
        logger.warning("tool call rejected: %s", warning)
    content = _TOOL_BLOCK_RE.sub("", text).strip()
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    finish_reason = "tool_calls" if calls else _openai_finish(result.finish_reason)
    logger.info(
        "completion: prompt=%d generated=%d finish=%s prefill=%.2fs decode=%.2fs",
        result.prompt_tokens,
        len(result.token_ids),
        finish_reason,
        result.prefill_seconds,
        result.decode_seconds,
    )
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": prepared.model_id,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": len(result.token_ids),
            "total_tokens": result.prompt_tokens + len(result.token_ids),
        },
    }


# ------------------------------------------------------------------------ stream
def _sse(payload: Any) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _delta_chunk(
    chunk_id: str,
    model: str,
    created: int,
    delta: dict,
    finish_reason: str | None = None,
    usage: dict | None = None,
    choices: list | None = None,
) -> dict:
    body: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices
        if choices is not None
        else [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def stream_sse(prepared: PreparedRequest, runner: Any) -> Iterator[str]:
    """Yield genuine token-level SSE chunks.

    Text is emitted as soon as it is decoded, except for a short hold-back that
    could be the beginning of a ``<tool_call>`` tag.  Completed tool-call blocks
    are validated and emitted as OpenAI ``tool_calls`` deltas.  Nothing is
    buffered and replayed later.
    """
    request = prepared.request
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    include_usage = bool(
        request.stream_options and request.stream_options.get("include_usage")
    )
    model = prepared.model_id

    yield _sse(
        _delta_chunk(
            chunk_id,
            model,
            created,
            {"role": "assistant", "content": ""},
        )
    )

    text_buffer = ""
    parsed_calls: list[dict] = []
    call_counter = 0
    try:
        with runner.inference_slot(runner.settings.request_timeout):
            stream = runner.token_stream(
                prepared.inputs,
                prepared.effective_max_tokens,
                prepared.stop_sequences,
            )
            for _token_id, piece in stream:
                if not piece:
                    continue
                text_buffer += piece
                while True:
                    lowered = text_buffer.lower()
                    start = lowered.find(STREAM_TRIGGER)
                    if start == -1:
                        hold = holdback_length(text_buffer)
                        cutoff = len(text_buffer) - hold
                        if cutoff > 0:
                            yield _sse(
                                _delta_chunk(
                                    chunk_id,
                                    model,
                                    created,
                                    {"content": text_buffer[:cutoff]},
                                )
                            )
                            text_buffer = text_buffer[cutoff:]
                        break
                    end = lowered.find("</tool_call>", start)
                    if end == -1:
                        if start > 0:
                            yield _sse(
                                _delta_chunk(
                                    chunk_id,
                                    model,
                                    created,
                                    {"content": text_buffer[:start]},
                                )
                            )
                            text_buffer = text_buffer[start:]
                        break
                    end_full = end + len("</tool_call>")
                    if start > 0:
                        yield _sse(
                            _delta_chunk(
                                chunk_id,
                                model,
                                created,
                                {"content": text_buffer[:start]},
                            )
                        )
                    block = text_buffer[start:end_full]
                    text_buffer = text_buffer[end_full:]
                    calls, warnings = parse_tool_calls(block, prepared.parse_catalog)
                    for warning in warnings:
                        logger.warning("tool call rejected: %s", warning)
                    for call in calls:
                        call["id"] = f"call_{call_counter}"
                        call_counter += 1
                        index = len(parsed_calls)
                        parsed_calls.append(call)
                        yield _sse(
                            _delta_chunk(
                                chunk_id,
                                model,
                                created,
                                {
                                    "tool_calls": [
                                        {
                                            "index": index,
                                            "id": call["id"],
                                            "type": "function",
                                            "function": {
                                                "name": call["function"]["name"],
                                                "arguments": call["function"][
                                                    "arguments"
                                                ],
                                            },
                                        }
                                    ]
                                },
                            )
                        )
            result = stream.result()
            if text_buffer:
                yield _sse(
                    _delta_chunk(chunk_id, model, created, {"content": text_buffer})
                )
                text_buffer = ""
            finish_reason = "tool_calls" if parsed_calls else _openai_finish(result.finish_reason)
            logger.info(
                "stream completion: prompt=%d generated=%d finish=%s",
                result.prompt_tokens,
                len(result.token_ids),
                finish_reason,
            )
            yield _sse(
                _delta_chunk(chunk_id, model, created, {}, finish_reason=finish_reason)
            )
            if include_usage:
                usage = {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": len(result.token_ids),
                    "total_tokens": result.prompt_tokens + len(result.token_ids),
                }
                yield _sse(
                    _delta_chunk(chunk_id, model, created, {}, choices=[], usage=usage)
                )
    except AdapterError as exc:
        logger.error("streaming request failed: %s", exc.message)
        yield _sse(exc.payload())
    finally:
        runner._update_peak_rss()

    yield "data: [DONE]\n\n"
