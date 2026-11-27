"""Prompt rendering and deterministic greedy generation for the GGUF runtime.

The original ``UniModelGGUF.generate`` renders exactly one user message and
returns one complete string.  OpenCode needs multi-turn history, system
messages, tool definitions and tool results, plus token-by-token streaming.

This module reuses the original runtime objects (processor, tokenizer,
embedding table, native context and RoPE helper) but performs its own chat
template rendering and generation loop so the Tencent implementation stays
byte-for-byte untouched.  The generation loop mirrors
``gguf_runtime.UniModelGGUF.generate``: greedy argmax, native KV cache, four
mRoPE position axes.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import torch

from .errors import ValidationError, UnsupportedFeatureError

logger = logging.getLogger(__name__)

VALID_ROLES = {"system", "user", "assistant", "tool"}


@dataclass
class PromptInputs:
    """Everything the native context needs for one prefill."""

    ids: Any
    embeddings: Any
    positions: Any
    token_count: int
    rendered: str
    metadata: dict = field(default_factory=dict)


@dataclass
class GenerationResult:
    """Outcome of one greedy generation run."""

    token_ids: list[int]
    text: str
    finish_reason: str
    seconds: float
    prefill_seconds: float
    decode_seconds: float
    prompt_tokens: int


def normalize_messages(raw_messages: Any) -> list[dict[str, Any]]:
    """Validate OpenAI messages and convert them to chat-template objects."""
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValidationError("`messages` must be a nonempty list")
    normalized: list[dict[str, Any]] = []
    saw_user_or_tool = False
    for index, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise ValidationError(f"messages[{index}] must be an object")
        role = message.get("role")
        if role == "developer":
            role = "system"
        if role not in VALID_ROLES:
            raise ValidationError(
                f"messages[{index}].role must be one of {sorted(VALID_ROLES)}, got {role!r}"
            )
        if role == "system" and index != 0:
            raise ValidationError("system messages must come first")
        content = message.get("content")
        text = _message_text(content, index)
        if role in {"user", "tool"} and text.strip():
            saw_user_or_tool = True
        entry: dict[str, Any] = {"role": role, "content": text}
        if role == "assistant":
            tool_calls = _assistant_tool_calls(message, index)
            if tool_calls:
                entry["tool_calls"] = tool_calls
        if role == "tool":
            tool_call_id = message.get("tool_call_id")
            if tool_call_id is not None:
                if not isinstance(tool_call_id, str):
                    raise ValidationError(
                        f"messages[{index}].tool_call_id must be a string"
                    )
                entry["tool_call_id"] = tool_call_id
        normalized.append(entry)
    if not saw_user_or_tool:
        raise ValidationError(
            "at least one user or tool message is required (the chat template "
            "needs a user query)"
        )
    if normalized[-1]["role"] not in {"user", "tool"}:
        raise ValidationError(
            "the last message must have role 'user' or 'tool' so the model has "
            "something to answer"
        )
    return normalized


def _message_text(content: Any, index: int) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part_index, part in enumerate(content):
            if not isinstance(part, dict):
                raise ValidationError(
                    f"messages[{index}].content[{part_index}] must be an object"
                )
            kind = part.get("type")
            if kind == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValidationError(
                        f"messages[{index}].content[{part_index}].text must be a string"
                    )
                parts.append(text)
            elif kind in {"image_url", "image", "input_image"}:
                raise UnsupportedFeatureError(
                    "image content is not supported by this local text adapter; "
                    "send text only"
                )
            else:
                raise ValidationError(
                    f"messages[{index}].content[{part_index}] has unsupported type {kind!r}"
                )
        return "".join(parts)
    raise ValidationError(
        f"messages[{index}].content must be a string, null, or a list of text parts"
    )


def _assistant_tool_calls(message: dict, index: int) -> list[dict[str, Any]]:
    raw = message.get("tool_calls")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValidationError(f"messages[{index}].tool_calls must be a list")
    converted: list[dict[str, Any]] = []
    for call_index, call in enumerate(raw):
        where = f"messages[{index}].tool_calls[{call_index}]"
        if not isinstance(call, dict):
            raise ValidationError(f"{where} must be an object")
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{where}.function.name must be a nonempty string")
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, ValueError):
                logger.warning("%s arguments were not valid JSON; rendering as {}", where)
                arguments = {}
        if not isinstance(arguments, dict):
            logger.warning("%s arguments were not an object; rendering as {}", where)
            arguments = {}
        converted.append({"function": {"name": name, "arguments": arguments}})
    return converted


def render_prompt(runtime: Any, messages: list[dict], tools: Any) -> PromptInputs:
    """Render an OpenAI conversation with the checkpoint's native chat template.

    ``tools`` is a :class:`serve.tools.ToolCatalog`; an empty catalog omits the
    tool preamble entirely.
    """
    rendered = runtime.processor.apply_chat_template(
        messages,
        tools=tools.tools if tools and len(tools) else None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    encoded = runtime.processor(text=[rendered], images=None, return_tensors="pt")
    ids = encoded["input_ids"].to(runtime.device)
    if ids.shape[0] != 1:
        raise ValidationError("only a single unpadded request is supported")
    embeddings = runtime._token_embeddings(ids)
    rope, delta = runtime.get_rope_index(
        spatial_merge_size=runtime.config["vision_config"]["spatial_merge_size"],
        image_token_id=runtime.config["image_token_id"],
        video_token_id=runtime.config["video_token_id"],
        vision_start_token_id=runtime.config["vision_start_token_id"],
        input_ids=ids,
        image_grid_thw=None,
        image_position_ids=None,
        attention_mask=torch.ones_like(ids),
    )
    text_positions = torch.arange(ids.shape[1], device=runtime.device).view(1, 1, -1)
    positions = torch.cat([text_positions, rope], dim=0)
    return PromptInputs(
        ids=ids,
        embeddings=embeddings,
        positions=positions,
        token_count=int(ids.shape[1]),
        rendered=rendered,
        metadata={
            "input_tokens": int(ids.shape[1]),
            "generation_prompt": True,
            "mrope_delta": int(delta[0, 0]),
        },
    )


class TokenStream:
    """Iterate one greedy generation run token by token.

    Iterating yields ``(token_id, decoded_piece)`` and records timing and the
    final text.  Using a class (instead of a plain callback) keeps the native
    context locked for exactly one complete request while still allowing the
    caller to consume tokens as they are produced.
    """

    def __init__(
        self,
        runtime: Any,
        inputs: PromptInputs,
        max_new_tokens: int,
        stop_sequences: Iterable[str] = (),
    ) -> None:
        if not 1 <= max_new_tokens <= 512:
            raise ValidationError("max_tokens must be in [1, 512]")
        self.runtime = runtime
        self.inputs = inputs
        self.max_new_tokens = max_new_tokens
        self.stop_sequences = [item for item in stop_sequences if item]
        self.token_ids: list[int] = []
        self.finish_reason = "length"
        self.prefill_seconds = 0.0
        self.decode_seconds = 0.0
        self.seconds = 0.0
        self.text = ""
        self._stop_matched = False

    def __iter__(self):
        start = time.monotonic()
        prefill_start = time.monotonic()
        logits = self.runtime.native.evaluate(
            self.inputs.embeddings, self.inputs.positions, reset=True, hidden=False
        )
        self.prefill_seconds = time.monotonic() - prefill_start
        rope_start = int(self.inputs.positions[1:].max()) + 1
        stop_ids = self.runtime._stop_token_ids()
        tokenizer = self.runtime.processor.tokenizer
        for index in range(self.max_new_tokens):
            token = int(logits.argmax())
            self.token_ids.append(token)
            piece = tokenizer.decode([token], skip_special_tokens=True)
            yield token, piece
            if token in stop_ids:
                self.finish_reason = "eos"
                break
            decoded = tokenizer.decode(self.token_ids, skip_special_tokens=True)
            matched_stop = next(
                (item for item in self.stop_sequences if decoded.endswith(item)), None
            )
            if matched_stop is not None:
                self.finish_reason = "stop"
                self.text = decoded[: -len(matched_stop)]
                self._stop_matched = True
                break
            if index + 1 == self.max_new_tokens:
                break
            pos = torch.full((4, 1, 1), rope_start + index, dtype=torch.long)
            pos[0] = self.inputs.ids.shape[1] + index
            logits = self.runtime.native.evaluate(
                self.runtime._token_embeddings(
                    torch.tensor([[token]], device=self.runtime.device)
                ),
                pos,
                reset=False,
                hidden=False,
            )
        self.seconds = time.monotonic() - start
        self.decode_seconds = self.seconds - self.prefill_seconds
        if not self._stop_matched:
            self.text = tokenizer.decode(self.token_ids, skip_special_tokens=True)
        return self.result()

    def result(self) -> GenerationResult:
        return GenerationResult(
            token_ids=list(self.token_ids),
            text=self.text,
            finish_reason=self.finish_reason,
            seconds=self.seconds,
            prefill_seconds=self.prefill_seconds,
            decode_seconds=self.decode_seconds,
            prompt_tokens=self.inputs.token_count,
        )


def generate_tokens(
    runtime: Any,
    inputs: PromptInputs,
    max_new_tokens: int,
    stop_sequences: Iterable[str] = (),
) -> GenerationResult:
    """Blocking convenience wrapper around :class:`TokenStream`."""
    stream = TokenStream(runtime, inputs, max_new_tokens, stop_sequences)
    for _ in stream:
        pass
    return stream.result()
