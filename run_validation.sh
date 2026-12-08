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
cmake -S . -B build_validation -DCMAKE_BUILD_TYPE=Release
cmake --build build_validation -j 4
MUJOCO_GL="${MUJOCO_GL:-egl}" "$PYTHON_BIN" -m unittest discover -s tests -v
MUJOCO_GL="${MUJOCO_GL:-egl}" "$PYTHON_BIN" scripts/run_validation.py "$@"
"$PYTHON_BIN" scripts/make_paper_figures.py "$@"
"$PYTHON_BIN" scripts/analyze_xcbot_limits.py "$@"
"$PYTHON_BIN" scripts/derive_joint_limits.py "$@"
