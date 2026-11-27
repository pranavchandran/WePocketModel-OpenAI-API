#!/usr/bin/env bash
# Start the API so OpenCode on the Windows host can reach it through the WSL
# virtual network.  The server listens on the WSL interface, not on a public
# LAN adapter; Windows reaches it at the printed address.
set -euo pipefail
export WEPM_HOST=0.0.0.0
"$(dirname "$0")/start_api.sh"
