#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${ROOT}/storage/server.pid"
SERVICE_NAME="search-ye97.service"

if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet "${SERVICE_NAME}" 2>/dev/null; then
  rm -f "${PID_FILE}"
  echo "${SERVICE_NAME} is active; not stopping the systemd-managed backend from this script"
  echo "use: sudo systemctl stop ${SERVICE_NAME}"
  exit 0
fi

if [[ ! -f "${PID_FILE}" ]]; then
  echo "server not running"
  exit 0
fi

PID="$(cat "${PID_FILE}")"
if kill -0 "${PID}" 2>/dev/null; then
  kill "${PID}"
fi
pkill -f "${ROOT}/backend/run.py" 2>/dev/null || true
rm -f "${PID_FILE}"
echo "stopped"
