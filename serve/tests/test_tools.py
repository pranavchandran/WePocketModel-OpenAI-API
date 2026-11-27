"""Unit tests for OpenAI tool parsing and schema validation."""

from __future__ import annotations

import unittest

from serve.errors import ToolRequestError
from serve.tools import (
    holdback_length,
    iter_complete_blocks,
    normalize_tools,
    parse_tool_calls,
)


def catalog_with_write_file():
    return normalize_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "count": {"type": "integer"},
                            "mode": {"type": "string", "enum": ["a", "b"]},
                        },
                        "required": ["path"],
                    },
                },
            }
        ]
    )


class NormalizeToolsTests(unittest.TestCase):
    def test_accepts_openai_shape(self):
        catalog = catalog_with_write_file()
        self.assertIn("write_file", catalog.by_name)

    def test_rejects_non_function_tools(self):
        with self.assertRaises(ToolRequestError):
            normalize_tools([{"type": "web_search"}])

    def test_rejects_bad_name_and_duplicate(self):
        with self.assertRaises(ToolRequestError):
            normalize_tools(
                [{"type": "function", "function": {"name": "bad name"}}]
            )
        with self.assertRaises(ToolRequestError):
            normalize_tools(
                [
                    {"type": "function", "function": {"name": "dup"}},
                    {"type": "function", "function": {"name": "dup"}},
                ]
            )

    def test_rejects_required_unknown_property(self):
        with self.assertRaises(ToolRequestError):
            normalize_tools(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "x",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "required": ["missing"],
                            },
                        },
                    }
                ]
            )


class XmlParseTests(unittest.TestCase):
    def test_multiline_parameters(self):
        text = (
            "I will write the file.\n"
            "<tool_call>\n<function=write_file>\n"
            "<parameter=path>\nhello.py\n</parameter>\n"
            "<parameter=count>\n3\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        calls, warnings = parse_tool_calls(text, catalog_with_write_file())
        self.assertEqual(warnings, [])
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "write_file")
        self.assertEqual(
            call["function"]["arguments"], '{"path": "hello.py", "count": 3}'
        )

    def test_multiple_blocks(self):
        text = (
            "<tool_call><function=write_file><parameter=path>a</parameter>"
            "</function></tool_call>"
            "<tool_call><function=write_file><parameter=path>b</parameter>"
            "</function></tool_call>"
        )
        calls, _ = parse_tool_calls(text, catalog_with_write_file())
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["id"], "call_0")
        self.assertEqual(calls[1]["id"], "call_1")

    def test_missing_required_argument_is_dropped(self):
        text = "<tool_call><function=write_file><parameter=count>2</parameter></function></tool_call>"
        calls, warnings = parse_tool_calls(text, catalog_with_write_file())
        self.assertEqual(calls, [])
        self.assertTrue(any("path" in warning for warning in warnings))

    def test_enum_violation_is_dropped(self):
        text = (
            "<tool_call><function=write_file><parameter=path>a</parameter>"
            "<parameter=mode>z</parameter></function></tool_call>"
        )
        calls, warnings = parse_tool_calls(text, catalog_with_write_file())
        self.assertEqual(calls, [])
        self.assertTrue(warnings)

    def test_unknown_tool_is_dropped_not_fabricated(self):
        text = "<tool_call><function=mystery><parameter=x>1</parameter></function></tool_call>"
        calls, warnings = parse_tool_calls(text, catalog_with_write_file())
        self.assertEqual(calls, [])
        self.assertTrue(any("mystery" in warning for warning in warnings))

    def test_empty_catalog_rejects_everything(self):
        text = "<tool_call><function=write_file><parameter=path>a</parameter></function></tool_call>"
        calls, _ = parse_tool_calls(text, normalize_tools(None))
        self.assertEqual(calls, [])


class JsonFallbackTests(unittest.TestCase):
    def test_flat_tool_object(self):
        calls, _ = parse_tool_calls(
            '{"tool": "write_file", "path": "hello.py"}',
            catalog_with_write_file(),
        )
        self.assertEqual(len(calls), 1)
        self.assertIn("hello.py", calls[0]["function"]["arguments"])

    def test_openai_envelope(self):
        payload = {
            "tool_calls": [
                {
                    "id": "ignore_me",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": {"path": "x"}},
                }
            ]
        }
        calls, _ = parse_tool_calls(__import__("json").dumps(payload), catalog_with_write_file())
        self.assertEqual(calls[0]["function"]["name"], "write_file")

    def test_prose_with_fenced_json(self):
        text = 'Here you go:\n```json\n{"name": "write_file", "arguments": {"path": "z"}}\n```'
        calls, _ = parse_tool_calls(text, catalog_with_write_file())
        self.assertEqual(len(calls), 1)

    def test_invalid_arguments_are_dropped(self):
        calls, warnings = parse_tool_calls(
            '{"name": "write_file", "arguments": {"path": 7}}',
            catalog_with_write_file(),
        )
        self.assertEqual(calls, [])
        self.assertTrue(warnings)


class StreamingBufferTests(unittest.TestCase):
    def test_holdback_matches_partial_tag_only(self):
        self.assertEqual(holdback_length("hello <tool"), len("<tool"))
        self.assertEqual(holdback_length("hello <tool_call"), 0)
        self.assertEqual(holdback_length("plain text"), 0)

    def test_iter_complete_blocks_removes_blocks(self):
        blocks, rest = iter_complete_blocks("a<tool_call>x</tool_call>b")
        self.assertEqual(blocks, ["<tool_call>x</tool_call>"])
        self.assertEqual(rest, "ab")

    def test_iter_complete_blocks_keeps_unclosed_tag(self):
        blocks, rest = iter_complete_blocks("a<tool_call>x")
        self.assertEqual(blocks, [])
        self.assertEqual(rest, "a<tool_call>x")


if __name__ == "__main__":
    unittest.main()
