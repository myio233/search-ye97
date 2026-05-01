#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="${ROOT}/backend"
VENV="${BACKEND}/.venv"

python3 -m venv "${VENV}"
"${VENV}/bin/pip" install -r "${BACKEND}/requirements.txt"

if [[ ! -f "${BACKEND}/.env" && -f "${BACKEND}/.env.example" ]]; then
  cp "${BACKEND}/.env.example" "${BACKEND}/.env"
fi

echo "bootstrap complete"
