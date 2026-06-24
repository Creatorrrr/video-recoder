#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing $PYTHON_BIN. Run: python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi
PYTHON_BIN="$(cd "$(dirname "$PYTHON_BIN")" && pwd)/$(basename "$PYTHON_BIN")"

CLI_MODE=0
KILL_EXISTING=1
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      CLI_MODE=1
      KILL_EXISTING=0
      ;;
    --smoke|--record-smoke|--playback-smoke)
      CLI_MODE=1
      ;;
  esac
done

if [[ "$KILL_EXISTING" == "1" && "${OAK_VIEWER_KEEP_EXISTING:-0}" != "1" ]]; then
  while read -r pid; do
    [[ -z "$pid" ]] && continue
    [[ "$pid" == "$$" ]] && continue
    kill "$pid" 2>/dev/null || true
  done < <(pgrep -f "oak_d_lite_viewer.py" || true)
  sleep 0.5
  while read -r pid; do
    [[ -z "$pid" ]] && continue
    [[ "$pid" == "$$" ]] && continue
    kill -9 "$pid" 2>/dev/null || true
  done < <(pgrep -f "oak_d_lite_viewer.py" || true)
fi

VENV_SITE="$("$PYTHON_BIN" - <<'PY'
import sysconfig
print(sysconfig.get_paths()["purelib"])
PY
)"
export PYTHONPATH="${VENV_SITE}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "$CLI_MODE" == "1" ]]; then
  exec "$PYTHON_BIN" oak_d_lite_viewer.py "$@"
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  APP_PYTHON="$("$PYTHON_BIN" - <<'PY'
from pathlib import Path
import sys
candidate = Path(sys.base_prefix) / "python.app" / "Contents" / "MacOS" / "python"
print(candidate if candidate.exists() else "")
PY
)"
  if [[ -n "$APP_PYTHON" && -x "$APP_PYTHON" ]]; then
    export PYTHONEXECUTABLE="$PYTHON_BIN"
    "$APP_PYTHON" "$PWD/oak_d_lite_viewer.py" "$@" &
    app_pid=$!
    sleep 0.4
    /usr/bin/osascript -e 'tell application id "com.continuum.python" to activate' >/dev/null 2>&1 || true
    wait "$app_pid"
    exit $?
  fi
fi

if command -v pythonw >/dev/null 2>&1; then
  export PYTHONEXECUTABLE="$PYTHON_BIN"
  exec pythonw oak_d_lite_viewer.py "$@"
fi

exec "$PYTHON_BIN" oak_d_lite_viewer.py "$@"
