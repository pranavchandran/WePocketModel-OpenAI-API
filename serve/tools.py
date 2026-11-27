"""OpenAI tool definitions and model tool-call parsing.

The WePocketModel checkpoint ships a Qwen-style chat template that renders
OpenAI tool schemas into a system preamble and asks the model to answer with::

    <tool_call>
    <function=name>
    <parameter=arg>
    value
    </parameter>
    </function>
    </tool_call>

This module:

* validates incoming OpenAI tool definitions (the adapter never executes them);
* parses both that native XML format and common JSON fallbacks;
* validates parsed arguments against each tool's JSON Schema;
* returns OpenAI ``tool_calls`` objects.

No tool name, filename or "successful" result is ever invented here.  Invalid
calls are dropped with a warning instead of being fabricated.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .errors import ToolRequestError

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNCTION_RE = re.compile(
    r"<function\s*=\s*([^>]+?)>\s*(.*?)\s*</function>", re.DOTALL | re.IGNORECASE
)
_PARAMETER_RE = re.compile(
    r"<parameter\s*=\s*([^>]+?)>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE
)

# A bare prefix of the opening tag must be held back while streaming so a tag
# split across tokens is never emitted as plain text.
STREAM_TRIGGER = "<tool_call"


class ToolCatalog:
    """Validated, lookup-friendly view of an OpenAI ``tools`` array."""

    def __init__(self, tools: list[dict[str, Any]]) -> None:
        self.tools = tools
        self.by_name: dict[str, dict[str, Any]] = {}
        for tool in tools:
            function = tool["function"]
            self.by_name[function["name"]] = function

    def __len__(self) -> int:
        return len(self.tools)

    def __bool__(self) -> bool:
        return bool(self.tools)


def normalize_tools(raw_tools: Any) -> ToolCatalog:
    """Validate an OpenAI ``tools`` payload and return a :class:`ToolCatalog`.

    Only ``function`` tools are supported, which is what OpenCode sends.
    Anything else is rejected rather than silently ignored.
    """
    if raw_tools is None:
        return ToolCatalog([])
    if not isinstance(raw_tools, list):
        raise ToolRequestError("`tools` must be a list of function tool definitions")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, tool in enumerate(raw_tools):
        where = f"tools[{index}]"
        if not isinstance(tool, dict):
            raise ToolRequestError(f"{where} must be an object")
        kind = tool.get("type", "function")
        if kind != "function":
            raise ToolRequestError(
                f"{where}: only type='function' tools are supported, got {kind!r}"
            )
        function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = function.get("name")
        if not isinstance(name, str) or not TOOL_NAME_RE.match(name):
            raise ToolRequestError(
                f"{where}.function.name must match {TOOL_NAME_RE.pattern}"
            )
        if name in seen:
            raise ToolRequestError(f"{where}: duplicate tool name {name!r}")
        seen.add(name)
        description = function.get("description", "")
        if not isinstance(description, str):
            raise ToolRequestError(f"{where}.function.description must be a string")
        parameters = function.get("parameters")
        if parameters is None:
            parameters = {"type": "object", "properties": {}}
        _validate_parameter_schema(parameters, f"{where}.function.parameters")
        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )
    return ToolCatalog(normalized)


def _validate_parameter_schema(schema: Any, where: str) -> None:
    if not isinstance(schema, dict):
        raise ToolRequestError(f"{where} must be a JSON Schema object")
    schema_type = schema.get("type", "object")
    if schema_type != "object":
        raise ToolRequestError(
            f"{where}.type must be 'object' for function parameters, got {schema_type!r}"
        )
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ToolRequestError(f"{where}.properties must be an object")
    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_name, str):
            raise ToolRequestError(f"{where}.properties keys must be strings")
        if not isinstance(prop_schema, dict):
            raise ToolRequestError(f"{where}.properties.{prop_name} must be an object")
        _validate_value_schema(prop_schema, f"{where}.properties.{prop_name}")
    required = schema.get("required", [])
    if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
        raise ToolRequestError(f"{where}.required must be a list of property names")
    missing = [item for item in required if item not in properties]
    if missing:
        raise ToolRequestError(
            f"{where}.required lists unknown properties: {', '.join(missing)}"
        )


def _validate_value_schema(schema: dict, where: str) -> None:
    declared = schema.get("type")
    allowed = {None, "object", "array", "string", "number", "integer", "boolean", "null"}
    if declared is not None and declared not in allowed:
        raise ToolRequestError(f"{where}.type is not a JSON Schema type: {declared!r}")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise ToolRequestError(f"{where}.enum must be a list")
    if declared == "object":
        _validate_parameter_schema(schema, where)
    elif declared == "array":
        items = schema.get("items")
        if items is not None:
            if not isinstance(items, dict):
                raise ToolRequestError(f"{where}.items must be an object")
            _validate_value_schema(items, f"{where}.items")


def parse_tool_calls(text: str, catalog: ToolCatalog) -> tuple[list[dict], list[str]]:
    """Extract validated OpenAI tool calls from model output.

    Returns ``(calls, warnings)``.  Unparseable or schema-invalid calls are
    dropped; nothing is invented.  When ``catalog`` is empty, every call is
    rejected because the client did not declare the tool.
    """
    warnings: list[str] = []
    candidates: list[tuple[str, Any]] = []

    for block in _TOOL_CALL_BLOCK_RE.findall(text or ""):
        function_match = _FUNCTION_RE.search(block)
        if not function_match:
            warnings.append("ignored a <tool_call> block without a <function=...> body")
            continue
        name = function_match.group(1).strip()
        raw_arguments: dict[str, Any] = {}
        for param_match in _PARAMETER_RE.finditer(function_match.group(2)):
            param_name = param_match.group(1).strip()
            raw_arguments[param_name] = _parse_xml_scalar(param_match.group(2))
        candidates.append((name, raw_arguments))

    if not candidates:
        candidates = _json_candidates(text)

    calls: list[dict] = []
    for name, arguments in candidates:
        function = catalog.by_name.get(name)
        if function is None:
            warnings.append(
                f"dropped tool call {name!r}: not present in the declared tools"
            )
            continue
        try:
            normalized = _coerce_and_validate(arguments, function.get("parameters") or {})
        except ValueError as exc:
            warnings.append(f"dropped tool call {name!r}: {exc}")
            continue
        calls.append(
            {
                "id": f"call_{len(calls)}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(normalized, ensure_ascii=False),
                },
            }
        )
    return calls, warnings


def _parse_xml_scalar(value: str) -> Any:
    """Interpret a Qwen ``<parameter>`` body the way Qwen parsers do."""
    stripped = value.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return stripped


def _json_candidates(text: str) -> list[tuple[str, Any]]:
    """Best-effort extraction of JSON tool-call shapes from model prose."""
    cleaned = _strip_code_fences(text or "")
    decoder = json.JSONDecoder()
    candidates: list[tuple[str, Any]] = []

    def absorb(obj: Any) -> None:
        if isinstance(obj, dict):
            shape = _shape_from_object(obj)
            if shape is not None:
                candidates.append(shape)
                return
            for value in obj.values():
                absorb(value)
        elif isinstance(obj, list):
            for value in obj:
                absorb(value)

    # Scan for JSON objects left-to-right.  This covers a bare JSON object and
    # objects embedded in prose without duplicating the whole-document parse.
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned[index:])
        except (json.JSONDecodeError, ValueError):
            continue
        absorb(obj)
    unique: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for name, arguments in candidates:
        key = f"{name}:{json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
        if key not in seen:
            seen.add(key)
            unique.append((name, arguments))
    return unique


def _shape_from_object(obj: dict) -> tuple[str, Any] | None:
    """Map a JSON object onto ``(tool_name, arguments)`` when it looks like a call."""
    if isinstance(obj.get("tool_calls"), list):
        # Nested containers are handled by absorb(); ignore the envelope here.
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("function")
    if isinstance(name, dict):
        name = name.get("name")
    if isinstance(name, str):
        arguments = obj.get("arguments")
        if arguments is None:
            arguments = obj.get("parameters")
        if arguments is None:
            arguments = {
                key: value
                for key, value in obj.items()
                if key not in {"name", "tool", "function", "arguments", "parameters"}
            }
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, ValueError):
                return None
        if not isinstance(arguments, dict):
            return None
        return name, arguments
    if isinstance(obj.get("function"), dict):
        function = obj["function"]
        if isinstance(function.get("name"), str):
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (json.JSONDecodeError, ValueError):
                    return None
            if isinstance(arguments, dict):
                return function["name"], arguments
    return None


def _strip_code_fences(text: str) -> str:
    fenced = re.findall(r"```(?:json|JSON)?\s*(.*?)```", text, re.DOTALL)
    return fenced[-1].strip() if fenced else text.strip()


def _coerce_and_validate(arguments: Any, schema: dict) -> dict:
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a JSON object")
    coerced = {
        key: _coerce_value(value, schema.get("properties", {}).get(key, {}))
        for key, value in arguments.items()
    }
    errors: list[str] = []
    _collect_errors(coerced, schema, "$", errors)
    if errors:
        raise ValueError("; ".join(errors[:5]))
    return coerced


def _coerce_value(value: Any, schema: dict) -> Any:
    declared = schema.get("type")
    if declared in {"number", "integer"} and isinstance(value, str):
        try:
            return int(value) if declared == "integer" else float(value)
        except ValueError:
            return value
    if declared == "boolean" and isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
    return value


def _collect_errors(value: Any, schema: dict, path: str, errors: list[str]) -> None:
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path} must be one of {schema['enum']!r}")
        return
    declared = schema.get("type")
    if declared == "object" or (declared is None and isinstance(value, dict)):
        if not isinstance(value, dict):
            errors.append(f"{path} must be an object")
            return
        properties = schema.get("properties", {})
        for required in schema.get("required", []):
            if required not in value:
                errors.append(f"{path}.{required} is required")
        for key, item in value.items():
            child = f"{path}.{key}"
            if key in properties:
                _collect_errors(item, properties[key], child, errors)
            elif schema.get("additionalProperties") is False:
                errors.append(f"{child} is not allowed")
    elif declared == "array":
        if not isinstance(value, list):
            errors.append(f"{path} must be an array")
            return
        items = schema.get("items")
        if isinstance(items, dict):
            for index, item in enumerate(value):
                _collect_errors(item, items, f"{path}[{index}]", errors)
    elif declared == "string":
        if not isinstance(value, str):
            errors.append(f"{path} must be a string")
    elif declared == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{path} must be a number")
    elif declared == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{path} must be an integer")
    elif declared == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{path} must be a boolean")
    elif declared == "null":
        if value is not None:
            errors.append(f"{path} must be null")


def holdback_length(buffer: str) -> int:
    """Length of the longest suffix of ``buffer`` that could start a tool tag."""
    limit = min(len(buffer), len(STREAM_TRIGGER) - 1)
    for size in range(limit, 0, -1):
        if STREAM_TRIGGER.startswith(buffer[-size:]):
            return size
    return 0


def iter_complete_blocks(buffer: str) -> tuple[list[str], str]:
    """Split complete ``<tool_call>`` blocks out of a text buffer.

    Returns ``(blocks, remainder)``.  An unclosed opening tag stays in the
    remainder so callers can keep buffering it.
    """
    blocks: list[str] = []
    rest = buffer
    while True:
        opened = rest.lower().find(STREAM_TRIGGER)
        if opened == -1:
            break
        closed = rest.lower().find("</tool_call>", opened)
        if closed == -1:
            break
        end = closed + len("</tool_call>")
        blocks.append(rest[opened:end])
        # Drop the block, keep any text that followed it.
        rest = rest[:opened] + rest[end:]
    return blocks, rest
