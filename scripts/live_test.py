"""Progressive live tests against a running local API server.

Usage: python scripts/live_test.py [base_url]
Writes a full JSON report and prints human-readable progress.
"""

from __future__ import annotations

import json
import sys
import time

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
REPORT = sys.argv[2] if len(sys.argv) > 2 else "results/live_api_test.json"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace.",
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
            "description": "Write text content to a file in the workspace.",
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
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

report: dict = {"base": BASE, "steps": {}}


def record(name: str, started: float, payload) -> None:
    report["steps"][name] = {
        "seconds": round(time.monotonic() - started, 2),
        "payload": payload,
    }
    print(f"[done] {name} in {report['steps'][name]['seconds']}s", flush=True)


def main() -> None:
    client = httpx.Client(
        base_url=BASE, timeout=httpx.Timeout(1800.0, connect=10.0)
    )

    started = time.monotonic()
    record("health", started, client.get("/health").json())

    started = time.monotonic()
    record("models", started, client.get("/v1/models").json())

    started = time.monotonic()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "wepocketmodel-2b",
            "messages": [{"role": "user", "content": "Say exactly: hello"}],
            "max_tokens": 8,
        },
    )
    record("simple_text", started, response.json())

    started = time.monotonic()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "wepocketmodel-2b",
            "messages": [
                {
                    "role": "user",
                    "content": "Write a Python function is_prime(n). Output code only.",
                }
            ],
            "max_tokens": 96,
        },
    )
    record("python_code", started, response.json())

    started = time.monotonic()
    events = []
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "wepocketmodel-2b",
            "messages": [{"role": "user", "content": "Count from 1 to 5."}],
            "max_tokens": 24,
            "stream": True,
        },
    ) as response:
        for line in response.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[len("data: ") :]))
    record("streaming", started, {"events": events})

    started = time.monotonic()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "wepocketmodel-2b",
            "messages": [
                {
                    "role": "user",
                    "content": "Create hello.py containing print('Hello World'). "
                    "Use the appropriate tool.",
                }
            ],
            "tools": TOOLS,
            "max_tokens": 160,
        },
    )
    tool_payload = response.json()
    record("tool_selection", started, tool_payload)

    choice = tool_payload["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    if calls:
        started = time.monotonic()
        follow_up = client.post(
            "/v1/chat/completions",
            json={
                "model": "wepocketmodel-2b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Create hello.py containing print('Hello World').",
                    },
                    {"role": "assistant", "content": "", "tool_calls": calls},
                    {
                        "role": "tool",
                        "tool_call_id": calls[0]["id"],
                        "content": "File created successfully.",
                    },
                ],
                "tools": TOOLS,
                "max_tokens": 32,
            },
        )
        record("tool_result_follow_up", started, follow_up.json())
    else:
        report["steps"]["tool_result_follow_up"] = {
            "seconds": 0,
            "payload": {"skipped": True, "reason": "no tool call was produced"},
        }

    with open(REPORT, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"report written to {REPORT}", flush=True)


if __name__ == "__main__":
    main()
