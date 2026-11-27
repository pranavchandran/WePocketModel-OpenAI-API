#!/usr/bin/env bash
# Start the local WePocketModel API inside WSL.
#
# Default binds to loopback only. To let OpenCode (running on Windows) reach the
# server, start it with WEPM_HOST=0.0.0.0 or use start_api_for_opencode.sh.
set -euo pipefail
cd "$HOME/WePocketModel"
source .venv/bin/activate
exec python -m serve \
  --host "${WEPM_HOST:-127.0.0.1}" \
  --port "${WEPM_PORT:-8000}" \
  --threads "${WEPM_THREADS:-4}" \
  --context-size "${WEPM_CONTEXT:-8192}"
