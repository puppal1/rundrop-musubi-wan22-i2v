#!/usr/bin/env bash
# created: 2026-12-05T21:55:00-08:00
# updated: 2026-12-05T22:15:00-08:00
# Wan 2.2 Trainer boot — Secure + global /mnt; public clones + deps; no auto-train.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
# updated: 2026-12-05T22:15:00-08:00 — Secure+global is the training shape (not Community)
WORK="${WORK_ROOT:-/mnt/workspace}"
TRAIN_DIR="$WORK/musubi-train"
MUSUBI_DIR="$WORK/musubi-tuner"
TRAIN_REPO="${TRAIN_REPO:-https://github.com/puppal1/rundrop-musubi-wan22-i2v.git}"
MUSUBI_REPO="${MUSUBI_REPO:-https://github.com/kohya-ss/musubi-tuner.git}"
GIT_NAME="${GIT_NAME:-wan22-trainer}"
GIT_EMAIL="${GIT_EMAIL:-wan22-trainer@users.noreply.github.com}"

echo "[boot $(date -Is)] work=$WORK"

# --- Secure + global volume gate ---
# updated: 2026-12-05T22:15:00-08:00
REQUIRE_GLOBAL_MNT="${REQUIRE_GLOBAL_MNT:-1}"
if [[ "$REQUIRE_GLOBAL_MNT" == "1" ]]; then
  if ! command -v findmnt >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq util-linux >/dev/null || true
  fi
  if ! findmnt -n /mnt >/dev/null 2>&1; then
    echo "[boot] ERROR: /mnt is not a mounted volume."
    echo "[boot] This trainer needs Secure Cloud + global volume mounted at /mnt."
    echo "[boot] Community Cloud cannot mount global volumes — wrong shape for training."
    echo "[boot] sleeping so SSH still works — STOP this pod and redeploy Secure + /mnt."
    sleep infinity
  fi
  echo "[boot] /mnt volume ok ($(findmnt -n -o SOURCE /mnt 2>/dev/null || echo mounted))"
fi

# --- VRAM gate (Wan 2.2 I2V A14B needs ≥60GB) ---
# updated: 2026-12-05T22:08:00-08:00
MIN_VRAM_GB="${MIN_VRAM_GB:-60}"
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  VRAM_GB=$((VRAM_MB / 1024))
  echo "[boot] GPU VRAM ≈ ${VRAM_GB}GB (min ${MIN_VRAM_GB}GB)"
  if [[ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]]; then
    echo "[boot] ERROR: need ≥${MIN_VRAM_GB}GB VRAM (A100-80GB / H100 / …). This GPU is too small for Wan 2.2 A14B train."
    echo "[boot] sleeping so SSH still works — stop/terminate this pod and pick a ≥${MIN_VRAM_GB}GB card."
    sleep infinity
  fi
else
  echo "[boot] WARN: nvidia-smi missing at boot — VRAM check skipped"
fi

# --- packages ---
# updated: 2026-12-05T22:01:00-08:00
apt-get update -qq
apt-get install -y -qq git curl tmux ffmpeg ca-certificates >/dev/null

# --- git identity ---
# updated: 2026-12-05T22:01:00-08:00
git config --global user.name "$GIT_NAME"
git config --global user.email "$GIT_EMAIL"
git config --global init.defaultBranch main
git config --global pull.rebase false

# Optional private-fork auth
# updated: 2026-12-05T22:01:00-08:00
if [[ -n "${GH_TOKEN:-}" ]] && command -v gh >/dev/null 2>&1; then
  printf '%s\n' "$GH_TOKEN" | gh auth login --with-token 2>/dev/null || true
  gh auth setup-git 2>/dev/null || true
fi

mkdir -p "$TRAIN_DIR" "$MUSUBI_DIR" "$WORK/datasets" "$WORK/outputs" "$WORK/hf-cache"

export HF_HOME="$WORK/hf-cache"
export HF_HUB_CACHE="$WORK/hf-cache"
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- clone train repo ---
# updated: 2026-12-05T21:55:00-08:00
if [[ ! -d "$TRAIN_DIR/.git" ]]; then
  git clone "$TRAIN_REPO" "$TRAIN_DIR"
else
  git -C "$TRAIN_DIR" pull --ff-only || true
fi

# --- clone musubi ---
# updated: 2026-12-05T21:55:00-08:00
if [[ ! -d "$MUSUBI_DIR/.git" ]]; then
  git clone "$MUSUBI_REPO" "$MUSUBI_DIR"
else
  git -C "$MUSUBI_DIR" pull --ff-only || true
fi

# --- python deps (once) ---
# updated: 2026-12-05T21:55:00-08:00
MARKER="$WORK/.musubi_deps_ok"
if [[ ! -f "$MARKER" ]]; then
  pip3 install -q --upgrade pip
  pip3 install -q "transformers>=4.46.0" huggingface_hub hf_transfer pydantic==1.10.13 albumentations==1.4.3 accelerate
  (
    cd "$MUSUBI_DIR"
    pip3 install -q -r requirements.txt 2>/dev/null || pip3 install -q -e .
  )
  touch "$MARKER"
  echo "[boot] deps installed"
else
  echo "[boot] deps marker present — skip"
fi

echo "[boot] ready. TRAIN_EXPERT=${TRAIN_EXPERT:-unset}"
echo "[boot] start: tmux new -s train → cd $TRAIN_DIR && python train_wan22_i2v_runpod.py --expert \${TRAIN_EXPERT:-high}"
# Keep container alive for SSH
sleep infinity
