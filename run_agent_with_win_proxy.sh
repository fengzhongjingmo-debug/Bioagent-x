#!/usr/bin/env bash
set -euo pipefail

# Run a single command with Windows-side VPN/proxy environment variables.
# The proxy is scoped to this process tree only; it does not modify shell startup
# files or the global WSL environment.

WIN_PROXY_HOST="${WIN_PROXY_HOST:-172.30.64.1}"
WIN_PROXY_PORT="${WIN_PROXY_PORT:-7897}"
WIN_PROXY_URL="${WIN_PROXY_URL:-http://${WIN_PROXY_HOST}:${WIN_PROXY_PORT}}"

export HTTP_PROXY="${HTTP_PROXY:-$WIN_PROXY_URL}"
export HTTPS_PROXY="${HTTPS_PROXY:-$WIN_PROXY_URL}"
export http_proxy="${http_proxy:-$HTTP_PROXY}"
export https_proxy="${https_proxy:-$HTTPS_PROXY}"

# Keep local model services and loopback calls off the proxy.
NO_PROXY_DEFAULT="localhost,127.0.0.1,::1,0.0.0.0,172.30.64.1"
export NO_PROXY="${NO_PROXY:-$NO_PROXY_DEFAULT}"
export no_proxy="${no_proxy:-$NO_PROXY}"

if [[ $# -eq 0 ]]; then
  cat >&2 <<USAGE
Usage:
  $0 <command> [args...]

Example:
  $0 python $BIOAGENTX_ROOT/run_upstream_a1_trace_pilot.py ...

Current proxy:
  HTTP_PROXY=$HTTP_PROXY
  HTTPS_PROXY=$HTTPS_PROXY
  NO_PROXY=$NO_PROXY
USAGE
  exit 2
fi

echo "[win-proxy] HTTP_PROXY=$HTTP_PROXY" >&2
echo "[win-proxy] NO_PROXY=$NO_PROXY" >&2
exec "$@"
