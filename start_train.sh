#!/usr/bin/env bash
# created: 2026-12-05T22:54:00-08:00
# updated: 2026-12-06T02:04:00-08:00
# Start Wan 2.2 train in tmux; log file is tailed into container stdout by boot.
# Compile OFF: measured ~40s/it + 34 inductor workers → ~1.8–3s/it + 0 workers (A100-SXM 2026-12-05).
# Rundrop Deck calls this helper only — do not strip TORCH_COMPILE_DISABLE.
set -euo pipefail

WORK="${WORK_ROOT:-/workspace}"
TRAIN_DIR="$WORK/musubi-train"
EXPERT="${1:-${TRAIN_EXPERT:-high}}"
SESSION="train-${EXPERT}"
LOG="$WORK/outputs/train_${EXPERT}.log"
JOB_CONFIG="${JOB_CONFIG:-$WORK/job/config.json}"

mkdir -p "$WORK/outputs" "$WORK/job"
cd "$TRAIN_DIR"
cp -n dataset-config.toml.example dataset-config.toml 2>/dev/null || true

if [[ ! -f train_wan22_i2v_runpod.py ]]; then
  echo "ERROR: missing $TRAIN_DIR/train_wan22_i2v_runpod.py — wait for boot"
  exit 1
fi

# updated: 2026-12-05T23:23:00-08:00 — keep compile off; ~10–20× faster wan_cache_latents vs inductor thrash
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export JOB_CONFIG

tmux kill-session -t "$SESSION" 2>/dev/null || true
: > "$LOG"
tmux new-session -d -s "$SESSION" "cd $TRAIN_DIR && \
  export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 TORCHINDUCTOR_COMPILE_THREADS=1 \
         OMP_NUM_THREADS=${OMP_NUM_THREADS} MKL_NUM_THREADS=${MKL_NUM_THREADS} \
         JOB_CONFIG=${JOB_CONFIG} && \
  python -u train_wan22_i2v_runpod.py --expert $EXPERT 2>&1 | tee -a $LOG"
echo "[start_train] Rundrop Deck / CLI session=$SESSION expert=$EXPERT log=$LOG"
echo "[start_train] attach: tmux attach -t $SESSION"
echo "[start_train] tail:   tail -f $LOG"
echo "[start_train] (boot forwards this log into Runpod Container Logs)"
tmux ls
