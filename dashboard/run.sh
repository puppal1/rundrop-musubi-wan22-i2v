#!/usr/bin/env bash
# created: 2026-12-06T02:03:00-08:00
# updated: 2026-12-06T02:03:00-08:00
# Ostris-lite dashboard on :8675
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK_ROOT:-/workspace}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK/job" "$WORK/outputs" "$WORK/datasets"
cd "$ROOT"
exec python -m uvicorn app:app --host 0.0.0.0 --port 8675 --log-level info
