#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo 'Run this script on the rented Linux x86_64 GPU server.' >&2
  exit 1
fi
PYTHON_BIN="${A_PYTHON_BIN:-python3.10}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] in [(3, 10), (3, 11)], "Use Python 3.10 or 3.11"'
if [[ "$(git -C "$PROJECT_DIR" branch --show-current)" != A ]]; then
  echo 'Expected branch A.' >&2
  exit 1
fi
ENV_DIR="$PROJECT_DIR/paper/local/a-blackwell-env"
"$PYTHON_BIN" -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip
"$ENV_DIR/bin/python" -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
INSTALL_SOURCE=(--no-cache-dir)
if [[ -n "${A_WHEELHOUSE:-}" ]]; then
  [[ -d "$A_WHEELHOUSE" ]] || { echo 'A_WHEELHOUSE must be a directory.' >&2; exit 1; }
  INSTALL_SOURCE+=(--no-index --find-links "$A_WHEELHOUSE")
fi
"$ENV_DIR/bin/python" -m pip install "${INSTALL_SOURCE[@]}" -r "$SCRIPT_DIR/requirements-blackwell.txt"
"$ENV_DIR/bin/python" -m pip check
"$ENV_DIR/bin/python" "$SCRIPT_DIR/prepare_a.py" generate
echo "Environment prepared: $ENV_DIR"
echo 'Next: prepare_a.py check --phase priority --gpu'
