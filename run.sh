#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "Using active virtual environment: $VIRTUAL_ENV"
elif [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  source "$ROOT_DIR/.venv/bin/activate"
elif [[ -f "$ROOT_DIR/../pair_venv/bin/activate" ]]; then
  source "$ROOT_DIR/../pair_venv/bin/activate"
else
  echo "Error: No virtual environment found. Create .venv or activate pair_venv first."
  exit 1
fi

export PYTHONPATH="$ROOT_DIR"
python3 -m fovea_core.main