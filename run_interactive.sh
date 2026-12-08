#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n "${ANKLE_PYTHON:-}" ]]; then
  PYTHON_BIN="$ANKLE_PYTHON"
elif [[ -x "$PWD/venv/bin/python" ]]; then
  PYTHON_BIN="$PWD/venv/bin/python"
else
  PYTHON_BIN="python3"
fi
"$PYTHON_BIN" python/interactive_sim.py "$@"
