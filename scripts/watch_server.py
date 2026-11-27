"""Watch /health while the model loads, one compact line per poll."""

from __future__ import annotations

import json
import sys
import time
import urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/health"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 240.0
deadline = time.monotonic() + seconds
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            payload = json.load(response)
        print(
            f"{time.strftime('%H:%M:%S')} status={payload['status']} "
            f"rss={payload['rss_mb']}MiB peak={payload['peak_rss_mb']}MiB "
            f"load={payload['load_seconds']} error={payload['load_error']}",
            flush=True,
        )
        if payload["status"] in {"ready", "error"}:
            break
    except Exception as exc:  # noqa: BLE001 - polling loop
        print(f"{time.strftime('%H:%M:%S')} waiting: {exc}", flush=True)
    time.sleep(4)
