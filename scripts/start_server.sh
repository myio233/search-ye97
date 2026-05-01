#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${ROOT}/storage/server.pid"
LOG_FILE="${ROOT}/storage/server.log"
SERVICE_NAME="search-ye97.service"

if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "${SERVICE_NAME}" 2>/dev/null; then
  echo "${SERVICE_NAME} is already active; refusing to start a second backend process"
  echo "use: sudo systemctl restart ${SERVICE_NAME}"
  exit 1
fi

if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "server already running: $(cat "${PID_FILE}")"
  exit 0
fi

mkdir -p "${ROOT}/storage"
setsid bash -lc "cd '${ROOT}/backend' && exec '${ROOT}/backend/.venv/bin/python' '${ROOT}/backend/run.py' >> '${LOG_FILE}' 2>&1" >/dev/null 2>&1 < /dev/null &
echo $! > "${PID_FILE}"
echo "started $(cat "${PID_FILE}")"
