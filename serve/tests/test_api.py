"""API tests using an injected fake runner (no model weights are loaded)."""

from __future__ import annotations

import json
import unittest
from contextlib import contextmanager

from fastapi.testclient import TestClient

from serve.app import create_app
from serve.config import Settings
from serve.prompt import GenerationResult, PromptInputs


class StubTokenStream:
    def __init__(self, pieces, result):
        self.pieces = pieces
        self._result = result

    def __iter__(self):
        for piece in self.pieces:
            yield 1, piece

    def result(self) -> GenerationResult:
        return self._result


class StubRunner:
    """Deterministic stand-in for ModelRunner."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.stream_pieces = ["Hello", " ", "world"]
        self.stream_text = "Hello world"
        self.rendered = []

    def health(self):
        return {
            "status": "ready",
            "model": self.settings.model_id,
            "loaded": True,
            "context_size": self.settings.context_size,
        }

    @contextmanager
    def inference_slot(self, timeout):
        yield

    def render(self, messages, tools):
        self.rendered.append((messages, tools))
        text = "\n".join(
            message["content"]
            for message in messages
            if isinstance(message["content"], str)
        )
        return PromptInputs(
            ids=None,
            embeddings=None,
            positions=None,
            token_count=len(text.split()),
            rendered=text,
        )

    def _result(self, inputs):
        return GenerationResult(
            token_ids=[1, 2, 3],
            text=self.stream_text,
            finish_reason="eos",
            seconds=0.1,
            prefill_seconds=0.05,
            decode_seconds=0.05,
            prompt_tokens=inputs.token_count,
        )

    def generate(self, inputs, max_new_tokens, stop_sequences=()):
        return self._result(inputs)

    def token_stream(self, inputs, max_new_tokens, stop_sequences=()):
        return StubTokenStream(self.stream_pieces, self._result(inputs))

    def _update_peak_rss(self):
        pass

    def close(self):
        pass


def build_client() -> tuple[TestClient, StubRunner]:
    settings = Settings(
        model_dir="/tmp/unused",
        context_size=128,
        max_output_tokens=16,
        threads=2,
        lazy_load=True,
    )
    runner = StubRunner(settings)
    return TestClient(create_app(settings, runner=runner)), runner


def sse_events(raw: str) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        for line in raw.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


class HealthTests(unittest.TestCase):
    def test_health_and_models(self):
        client, _ = build_client()
        with client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ready")
            models = client.get("/v1/models")
            self.assertEqual(models.status_code, 200)
            data = models.json()["data"]
            self.assertEqual(data[0]["id"], "wepocketmodel-2b")
            self.assertEqual(data[0]["object"], "model")


class CompletionTests(unittest.TestCase):
    def test_simple_completion_shape_and_usage(self):
        client, _ = build_client()
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "wepocketmodel-2b",
                    "messages": [{"role": "user", "content": "hello there"}],
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["model"], "wepocketmodel-2b")
        choice = body["choices"][0]
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], "Hello world")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(body["usage"]["prompt_tokens"], 2)
        self.assertEqual(body["usage"]["completion_tokens"], 3)
        self.assertEqual(body["usage"]["total_tokens"], 5)

    def test_unknown_model_is_404(self):
        client, _ = build_client()
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", response.json())

    def test_invalid_role_is_400(self):
        client, _ = build_client()
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "wizard", "content": "hi"}]},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("role", response.json()["error"]["message"])

    def test_bad_tool_definition_is_400(self):
        client, _ = build_client()
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "retrieval"}],
                },
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("function", response.json()["error"]["message"])

    def test_context_overflow_is_400_with_numbers(self):
        client, _ = build_client()
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "word " * 200}],
                    "max_tokens": 8,
                },
            )
        self.assertEqual(response.status_code, 400)
        message = response.json()["error"]["message"]
        self.assertIn("128", message)
        self.assertIn("context", message)

    def test_n_greater_than_one_rejected(self):
        client, _ = build_client()
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "n": 2,
                },
            )
        self.assertEqual(response.status_code, 400)


class ToolCallTests(unittest.TestCase):
    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]

    XML = (
        "<tool_call><function=write_file><parameter=path>hello.py</parameter>"
        "</function></tool_call>"
    )

    def test_non_streaming_tool_call(self):
        client, runner = build_client()
        runner.stream_text = self.XML
        with client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "write it"}],
                    "tools": self.TOOLS,
                },
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        choice = body["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        message = choice["message"]
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "write_file")
        arguments = json.loads(message["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(arguments, {"path": "hello.py"})
        self.assertEqual(message["content"], "")

    def test_streaming_tool_call_across_split_tokens(self):
        client, runner = build_client()
        # Split the tag across pieces to exercise the streaming hold-back.
        runner.stream_pieces = [
            "sure ",
            "<tool_",
            "call><function=write_file><parameter=path>a.py</parameter>",
            "</function></tool_call>",
        ]
        with client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "write it"}],
                    "tools": self.TOOLS,
                    "stream": True,
                },
            ) as response:
                self.assertEqual(response.status_code, 200)
                raw = b"".join(response.iter_bytes()).decode()
        events = sse_events(raw)
        deltas = [event["choices"][0]["delta"] for event in events]
        tool_delta = next(delta for delta in deltas if "tool_calls" in delta)
        self.assertEqual(tool_delta["tool_calls"][0]["function"]["name"], "write_file")
        finishes = [
            event["choices"][0]["finish_reason"]
            for event in events
            if event["choices"]
        ]
        self.assertIn("tool_calls", finishes)
        self.assertTrue(raw.endswith("data: [DONE]\n\n"))

    def test_tool_choice_none_hides_tools(self):
        client, runner = build_client()
        with client:
            client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": self.TOOLS,
                    "tool_choice": "none",
                },
            )
        _messages, tools = runner.rendered[-1]
        self.assertEqual(len(tools), 0)


class StreamingTextTests(unittest.TestCase):
    def test_text_arrives_as_incremental_deltas(self):
        client, _ = build_client()
        with client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ) as response:
                raw = b"".join(response.iter_bytes()).decode()
        events = sse_events(raw)
        contents = [
            event["choices"][0]["delta"].get("content", "") for event in events
        ]
        self.assertIn("Hello", contents)
        self.assertTrue(raw.endswith("data: [DONE]\n\n"))


if __name__ == "__main__":
    unittest.main()
