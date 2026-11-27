# WePocketModel 1.0 2B → local OpenAI-compatible API → OpenCode

This document explains, in plain language, how a Tencent **WePocketModel 1.0 2B**
GGUF model running on the CPU inside WSL is exposed as a local OpenAI-compatible
API and used by **OpenCode** as its coding agent brain.

It was written for the *Roaming Rebel* YouTube tutorial, so the concepts are
explained first and the commands second.

---

## 1. The problem in one paragraph

OpenCode speaks the OpenAI chat protocol (`/v1/chat/completions`, SSE streaming,
`tool_calls`). WePocketModel ships a command-line inference program, not an HTTP
server. This project adds a small adapter that keeps the model loaded in memory
and translates between the two protocols. The adapter **never executes tools**:
OpenCode stays in charge of reading files, editing files and running commands.

---

## 2. Why not use llama.cpp's built-in server?

The GGUF bundle is pinned to a specific llama.cpp revision, and the build
(`inference/native/CMakeLists.txt`) deliberately disables `LLAMA_BUILD_SERVER`.
That is not an accident:

* WePocketModel does not feed **token IDs** to llama.cpp. It feeds **custom
  embedding vectors** produced by its own vision/MGVB/task pipeline.
* It uses a **four-axis multimodal RoPE position layout**
  (`sequence, height, width, temporal`, see `bundle.json`).
* The native bridge (`inference/native/wepm_gguf.cpp`) is a tiny C ABI that
  accepts embeddings + 4-axis positions and returns logits or hidden states.

A stock `llama-server` cannot express any of that, so reusing it would break the
model. The adapter therefore drives the original runtime directly.

**Good news:** the checkpoint's own `chat_template.jinja` already understands
OpenAI tool schemas. It renders tools into a system preamble and asks the model
to answer in Qwen's native XML format:

```xml
<tool_call>
<function=write_file>
<parameter=path>
hello.py
</parameter>
</function>
</tool_call>
```

So tool calling uses the model's *trained* format, not a invented JSON hack. A
JSON fallback parser is included because models sometimes improvise.

---

## 3. Architecture

```text
OpenCode (Windows)
    │  OpenAI chat completions + SSE
    ▼
Windows ── WSL virtual network (http://<wsl-ip>:8000/v1) ──► FastAPI server (Ubuntu 24.04)
                                                              │
                                                              ├─ /health
                                                              ├─ /v1/models
                                                              └─ /v1/chat/completions
                                                                     │
                                                                     ▼
                                                          ModelRunner (one loaded model,
                                                          one inference slot)
                                                                     │
                                                                     ▼
                                                TextOnlyUniModelGGUF  (serve/text_runtime.py)
                                                                     │
                                        Streamed non-visual aux tensors │ skipped vision tower
                                                                     ▼
                                  original inference/gguf_runtime.py + native libwepm_gguf.so
                                                                     │
                                                                     ▼
                                            Q4_K_M language GGUF + task slots/heads + MGVB
```

### Request lifecycle

1. OpenCode POSTs an OpenAI chat request, including `tools`.
2. `serve.prompt.normalize_messages` validates roles/content; images are rejected
   with a clear error (this is a text-only server).
3. The original chat template renders the conversation *and* the tool schemas.
4. `serve.tools.ToolCatalog` validated the incoming schemas earlier; the adapter
   never trusts them blindly.
5. `TextOnlyUniModelGGUF` tokenizes, looks up embeddings, computes 4-axis RoPE
   positions and calls the native `wepm_eval` (prefill).
6. Tokens are generated greedily, one at a time, through the native KV cache.
7. Non-streaming: the full text is parsed and returned as one JSON object.
   Streaming: each decoded token is pushed out immediately as an SSE delta.
8. If the text contains complete `<tool_call>` blocks, they are validated against
   the declared JSON Schemas and returned as OpenAI `tool_calls`; the adapter
   otherwise returns the text with `finish_reason: "stop"`.

---

## 4. Files added or changed

Nothing under `inference/` was modified. All new code lives outside it.

| Path | Purpose |
| --- | --- |
| `serve/__init__.py` | Makes `inference/` importable; one canonical module set |
| `serve/config.py` | Immutable settings, `WEPM_SERVER_*` env vars |
| `serve/errors.py` | Typed errors → OpenAI-shaped JSON responses |
| `serve/prompt.py` | Message validation, chat-template rendering, greedy token stream |
| `serve/tools.py` | Tool schema validation, native XML + JSON call parsing, streaming buffer helpers |
| `serve/text_runtime.py` | Memory-lean subclass that skips the unused vision tower |
| `serve/runner.py` | Load-once lifecycle, single inference slot, health/RSS |
| `serve/service.py` | Request validation, OpenAI response/SSE construction |
| `serve/app.py` | FastAPI routes and error handlers |
| `serve/__main__.py` | CLI entry point (`python -m serve`) |
| `serve/benchmark.py` | Single-config benchmark, JSON output |
| `serve/tests/test_tools.py` | Parser/schema unit tests |
| `serve/tests/test_api.py` | API tests with an injected fake runner |
| `serve/requirements.txt` | Extra packages needed by the adapter |
| `configs/opencode.wepocketmodel.json` | OpenCode provider template |
| `scripts/start_api.sh` | Start the API inside WSL (loopback by default) |
| `scripts/start_api_for_opencode.sh` | Start it reachable from Windows |
| `scripts/update_opencode_config.ps1` | Write the global OpenCode config with the current WSL IP |
| `scripts/live_test.py` | Progressive end-to-end API test suite |
| `scripts/watch_server.py` | Poll `/health` while the model loads |
| `scripts/bench_sweep*.sh` | Thread-sweep helpers |
| `LOCAL_API.md` | This document |

---

## 5. Setup

### 5.1 Enter Ubuntu after restarting Windows

From **Windows PowerShell**:

```powershell
wsl -d Ubuntu-24.04
```

You are now in Ubuntu. Every command below runs there.

### 5.2 Activate the project and virtual environment

```bash
cd ~/WePocketModel
source .venv/bin/activate
python -V          # Python 3.12.3
```

The adapter needs two small packages that were added to the existing venv:

```bash
python -m pip install -r serve/requirements.txt
```

(Already installed on this machine; the file is provided for reproducibility.)

### 5.3 Start and stop the API

Loopback only (safest, recommended for curl tests):

```bash
python -m serve --host 127.0.0.1 --port 8000 --threads 4 --context-size 8192
```

Or use the helper:

```bash
bash scripts/start_api.sh
```

Watch readiness:

```bash
python scripts/watch_server.py http://127.0.0.1:8000/health 240
```

`/health` reports `loading`, `ready` or `error`, load time, resident memory,
context size and thread count. A first (cold) load takes about 1–2 minutes;
warm loads are usually 45–75 s.

**Stop** the server with `Ctrl+C` (or kill the background job).

### 5.4 API endpoints

| Endpoint | Description |
| --- | --- |
| `GET /health` | Status, load time, RSS, context, threads |
| `GET /v1/models` | OpenAI model list (`wepocketmodel-2b`) |
| `POST /v1/chat/completions` | OpenAI chat completions, `stream: true` for SSE |

curl smoke test:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"wepocketmodel-2b","messages":[{"role":"user","content":"Say hello"}],"max_tokens":16}'
```

---

## 6. Connecting OpenCode (Windows) to the API (WSL)

WSL2 normally uses NAT networking: `localhost` on Windows is **not** the same as
`localhost` inside Ubuntu. Two extra facts matter here:

* OpenCode is installed on Windows.
* The laptop has no admin rights in this session, so `netsh portproxy` is not
  available.

The supported approach is therefore:

1. Start the server on WSL's virtual interface:

   ```bash
   bash scripts/start_api_for_opencode.sh
   ```

2. From Windows PowerShell, write the global OpenCode config (it detects the
   current WSL IP and backs up any existing file):

   ```powershell
   powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\<linux-user>\WePocketModel\scripts\update_opencode_config.ps1
   ```

3. Run OpenCode (replace <linux-user> in the script path above with your Ubuntu username):

   ```powershell
   New-Item -ItemType Directory -Force "$HOME\Desktop\oc_test_wepm" | Out-Null
Set-Location "$HOME\Desktop\oc_test_wepm"
   opencode run --standalone --model wepocket/wepocketmodel-2b --auto "Create hello.py"
   ```

### Security note

`start_api_for_opencode.sh` binds `0.0.0.0` **inside WSL**. This server has no authentication. Network reachability depends on WSL mode and firewall configuration; do not expose it to untrusted networks. If you want strict loopback, keep `--host 127.0.0.1` and run
OpenCode inside WSL instead, or set up a Windows port proxy with admin rights.
The WSL IP changes after a WSL restart, hence the config updater script.

### Generated OpenCode configuration

`~/.config/opencode/opencode.json` ends up looking like this (IP filled in):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "wepocket/wepocketmodel-2b",
  "compaction": { "auto": false },
  "providers": {
    "wepocket": {
      "name": "WePocketModel 1.0 2B (local)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://<wsl-ip>:8000/v1",
        "encoding": "none",
        "headerTimeout": 1800000,
        "chunkTimeout": 600000
      },
      "compatibility": {
        "maxTokensField": "max_tokens",
        "streamUsage": true,
        "requireFinishReason": true,
        "supportsPromptCacheKey": false
      },
      "models": {
        "wepocketmodel-2b": {
          "name": "WePocketModel 1.0 2B Q4 (local)",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 8192, "input": 7680, "output": 512 }
        }
      }
    }
  }
}
```

Why these fields matter:

* `package`: OpenCode's OpenAI-compatible runtime.
* `maxTokensField: max_tokens`: our API accepts both `max_tokens` and
  `max_completion_tokens`, but pinning the field avoids provider guessing.
* `limit.context: 8192`: OpenCode measured its own system prompt + tool schemas
  at **7039 tokens**, so 4096 fails. 8192 leaves room for output and a few
  tool results.
* `compaction.auto: false`: the server refuses to truncate silently. Letting
  OpenCode auto-compact with the same slow model would add surprise latency.

---

## 7. How tool calling works internally

1. OpenCode sends `tools: [{type:"function", function:{name, parameters}}]`.
2. The adapter validates names, parameter schemas and `required` lists
   (`serve/tools.py`).
3. The **checkpoint's own chat template** renders those schemas into the prompt.
4. The model replies with its trained XML format (normally), e.g.

   ```xml
   <tool_call>
   <function=write_file>
   <parameter=path>hello.py</parameter>
   <parameter=content>print('Hello World')</parameter>
   </function>
   </tool_call>
   ```

5. The parser also accepts common JSON shapes as a fallback, then validates the
   arguments against the declared schema (types, enums, required keys,
   additional properties). Unknown tools and invalid arguments are dropped with
   a warning — never fabricated.
6. The response contains standard OpenAI objects:

   ```json
   {
     "choices": [{
       "message": {
         "role": "assistant",
         "content": "",
         "tool_calls": [{
           "id": "call_0",
           "type": "function",
           "function": {"name": "write_file", "arguments": "{\"path\": \"hello.py\"}"}
         }]
       },
       "finish_reason": "tool_calls"
     }]
   }
   ```

7. OpenCode executes the tool itself and sends back `role: "tool"` messages.
   The chat template wraps those in `<tool_response>` and the model continues.
   `tool_call_id` is accepted and preserved in history.

### Streaming honesty

Streaming is genuinely token-level. A small hold-back keeps a `<tool_call>` tag
that is split across tokens from leaking into `content`. Completed blocks are
validated and emitted as `tool_calls` deltas. Nothing is generated ahead and
replayed. If a tag never closes, the buffered text is emitted as ordinary text
rather than pretending it was a call.

---

## 8. Tests

Unit tests (fast, no model):

```bash
python -m unittest discover -s serve/tests -t .
```

Live end-to-end suite (needs the server running):

```bash
python scripts/live_test.py http://127.0.0.1:8000 results/live_api_test.json
```

It covers: health, model list, text generation, Python code generation, SSE
streaming, multi-tool selection, response format, and a returned tool result.

Benchmark one configuration (one fresh process per config):

```bash
python -m serve.benchmark \
  --model-dir checkpoints/WePocketModel1.0-2B-GGUF-q4 \
  --threads 4 --context-size 8192 --tokens 64 --tools
```

Sweep helper:

```bash
bash scripts/bench_sweep.sh
```

---

## 9. Measured benchmarks

Environment: Intel i5-10300H, 8 GB laptop RAM, WSL Ubuntu 24.04 exposing
**3.7 GiB** RAM and 8 vCPUs, Q4_K_M language weights, CPU only.

### Thread sweep (context 4096, 32 generated tokens, lean runtime)

| Threads | Decode speed | Decode time (32 tok) | RSS after load |
| ---: | ---: | ---: | ---: |
| 2 | 2.3 tok/s | 13.8 s | 3220 MB |
| 3 | 0.8 – 8.5 tok/s | 3.8 – 41.3 s | 3193 MB |
| **4** | **3.4 – 8.3 tok/s** | **3.9 – 9.4 s** | **2977 MB** |
| 5 | 3.9 tok/s | 8.2 s | — |
| 6 | 3.9 tok/s | 8.2 s | 3194 MB |
| 8 | 2.3 tok/s | 14.3 s | 3207 MB |

Run-to-run spread is large because WSL shares the CPU with Windows. Four
threads (the CPU's physical core count) is the best practical default; more
threads add synchronization overhead and memory for little gain.

### Final clean run (context 8192, 4 threads, tool-schema prompt)

| Metric | Value |
| --- | --- |
| Cold model load | 69 s |
| Peak RSS after load | 3255 MB |
| Prompt | 329 tokens, rendered in 1.08 s |
| Native prefill | 12.0 s (~27 tok/s) |
| Decode | 13.96 s / 64 tokens = **4.6 tok/s** (0.22 s/token) |
| Free RAM after generation | ~1.2 GiB |

### Live API request times (server context 4096, 4 threads)

| Request | Wall time |
| --- | ---: |
| Simple text, 8 output tokens | 14.2 s |
| Python `is_prime`, 96 output tokens | 18.0 s |
| Streaming, 24 output tokens | 2.8 s |
| Tool selection, 411-token prompt, 47 output tokens | 17.8 s |
| Tool-result follow-up, 466-token prompt, 27 output tokens | 14.8 s |

These include native prefill and the shared laptop's noise; treat them as
orders of magnitude, not promises.

### Practical conclusions

* One model instance at a time. Running two (for example a benchmark while the
  server is up) exhausts the 3.7 GiB WSL limit and makes everything drastically
  slower.
* 4 threads, context 8192 is the tested default.
* Long prompts dominate latency: a 7039-token OpenCode prompt costs roughly
  8–12 s of prefill before the first token appears.

---

## 10. Known limitations

1. **Text only.** Image inputs are rejected with a clear error. The vision tower
   is deliberately not loaded to stay inside 3.7 GiB.
2. **Greedy decoding.** The native bridge exposes argmax only. `temperature`,
   `top_p` and `seed` are logged as ignored; `n > 1` and `response_format` are
   rejected.
3. **One concurrent inference.** Requests queue behind a single slot. `/health`
   stays responsive.
4. **Fixed context at startup.** Default 8192. Overflow returns a precise 400
   error naming the token counts; nothing is silently truncated.
5. **Long OpenCode sessions can overflow.** Auto-compaction is disabled, so a
   very long session will eventually be rejected instead of summarized. Restart
   the session or raise `--context-size` if RAM allows.
6. **Tool calls are parsed, not native API plumbing.** They rely on the
   checkpoint's trained chat format; malformed or unknown calls are dropped.
7. **`stop` sequences** are honoured in non-streaming mode and best-effort in
   streaming mode (a token may already have been streamed when the sequence
   completes).
8. **Cosmetic `<think>` blocks.** The checkpoint emits an empty thinking block
   even with `enable_thinking=False`; it is returned as assistant `content`.
9. **OpenCode must run where the WSL IP is reachable.** If WSL restarts, rerun
   `update_opencode_config.ps1` before starting OpenCode.
10. **Windows/WSL resource settings were not changed.** WSL's 3.7 GiB limit is
    the default. Raising it requires editing `.wslconfig` and user approval.

---

## 11. Quick tutorial script (copy/paste)

**Windows PowerShell**

```powershell
wsl -d Ubuntu-24.04
```

**Ubuntu**

```bash
cd ~/WePocketModel
source .venv/bin/activate
bash scripts/start_api_for_opencode.sh
```

**New Windows PowerShell window**

```powershell
powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\<linux-user>\WePocketModel\scripts\update_opencode_config.ps1
New-Item -ItemType Directory -Force "$HOME\Desktop\oc_test_wepm" | Out-Null
Set-Location "$HOME\Desktop\oc_test_wepm"
opencode run --standalone --model wepocket/wepocketmodel-2b --auto "Create hello.py containing print('Hello World')"
```

If OpenCode prints a context-window error, check `/health` for `context_size`,
make sure the server was started with `--context-size 8192`, and rerun the
config updater so OpenCode's `limit.context` matches.
