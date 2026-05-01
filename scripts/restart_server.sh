#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_NAME="search-ye97.service"

if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "${SERVICE_NAME}" 2>/dev/null; then
  echo "${SERVICE_NAME} is active; not starting a second backend from restart_server.sh"
  echo "use: sudo systemctl restart ${SERVICE_NAME}"
  exit 0
fi

"${ROOT}/scripts/stop_server.sh" || true
sleep 1
"${ROOT}/scripts/start_server.sh"
