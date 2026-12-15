#!/usr/bin/env bash
# Edge (Mac) -> Cloud (GPU Server) SSH local port-forwarding helper
# Exposes remote 127.0.0.1:8000 (vLLM / TabbyAPI / ExLlamaV3) locally at http://127.0.0.1:8000/v1
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <user@cloud-gpu-host> [local_port=8000] [remote_port=8000]"
  exit 1
fi

REMOTE_HOST="$1"
LOCAL_PORT="${2:-8000}"
REMOTE_PORT="${3:-8000}"

if [[ ! "$REMOTE_HOST" =~ ^[[:alnum:]_.@-]+$ || "$REMOTE_HOST" == -* ]]; then
  echo "Invalid SSH host" >&2
  exit 2
fi
for PORT in "$LOCAL_PORT" "$REMOTE_PORT"; do
  if [[ ! "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    echo "Invalid port" >&2
    exit 2
  fi
done

echo "Opening SSH tunnel: local 127.0.0.1:${LOCAL_PORT} -> ${REMOTE_HOST}:127.0.0.1:${REMOTE_PORT}"
echo "Then run on Mac:"
echo "  .venv/bin/modelsentry quick --dry-run --api-base http://127.0.0.1:${LOCAL_PORT}/v1 --model your-model-name"
exec ssh -o ExitOnForwardFailure=yes -N -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" "${REMOTE_HOST}"
