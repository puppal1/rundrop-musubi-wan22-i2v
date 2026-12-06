#!/usr/bin/env bash
# created: 2026-12-05T21:55:00-08:00
# updated: 2026-12-05T22:19:00-08:00
# Wan 2.2 Trainer boot — Secure pod, container /workspace (volume optional); no auto-train.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
# updated: 2026-12-05T22:19:00-08:00 — default /workspace; do NOT require global /mnt
WORK="${WORK_ROOT:-/workspace}"
TRAIN_DIR="$WORK/musubi-train"
MUSUBI_DIR="$WORK/musubi-tuner"
TRAIN_REPO="${TRAIN_REPO:-https://github.com/puppal1/rundrop-musubi-wan22-i2v.git}"
MUSUBI_REPO="${MUSUBI_REPO:-https://github.com/kohya-ss/musubi-tuner.git}"
GIT_NAME="${GIT_NAME:-wan22-trainer}"
GIT_EMAIL="${GIT_EMAIL:-wan22-trainer@users.noreply.github.com}"

echo "[boot $(date -Is)] work=$WORK"

# Optional gate only if explicitly enabled (default off — /mnt is LoRAs keep-set, not train root)
# updated: 2026-12-05T22:19:00-08:00
REQUIRE_GLOBAL_MNT="${REQUIRE_GLOBAL_MNT:-0}"
if [[ "$REQUIRE_GLOBAL_MNT" == "1" ]]; then
  if ! command -v findmnt >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq util-linux >/dev/null || true
  fi
  if ! findmnt -n /mnt >/dev/null 2>&1; then
    echo "[boot] ERROR: REQUIRE_GLOBAL_MNT=1 but /mnt is not mounted."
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

# --- clone helpers (global volumes reject chmod/locks — prefer container disk) ---
# updated: 2026-12-05T22:31:00-08:00
clone_or_sync() {
  local repo="$1" dest="$2"
  if [[ -d "$dest/.git" ]]; then
    git -C "$dest" pull --ff-only || true
    return 0
  fi
  if ! git clone "$repo" "$dest"; then
    echo "[boot] WARN: git clone failed at $dest (global/object mount?). falling back to copy without .git"
    rm -rf "$dest"
    local tmp
    tmp="$(mktemp -d /tmp/clone.XXXXXX)"
    git clone --depth 1 "$repo" "$tmp/repo"
    mkdir -p "$dest"
    # strip .git so chmod/lock is not required on destination
    rm -rf "$tmp/repo/.git"
    cp -a "$tmp/repo/." "$dest/"
    rm -rf "$tmp"
  fi
}

# --- clone train repo ---
# updated: 2026-12-05T22:31:00-08:00
clone_or_sync "$TRAIN_REPO" "$TRAIN_DIR"

# --- clone musubi ---
# updated: 2026-12-05T22:31:00-08:00
clone_or_sync "$MUSUBI_REPO" "$MUSUBI_DIR"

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
  # updated: 2026-12-05T22:46:00-08:00 — musubi can bump torch; re-pin torchvision match
  # Keep image CUDA 12.4 pair unless TORCH_PIN unset
  if [[ "${TORCH_PIN:-1}" == "1" ]]; then
    pip3 install -q --force-reinstall torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  fi
  touch "$MARKER"
  echo "[boot] deps installed"
else
  echo "[boot] deps marker present — skip"
fi

echo "[boot] ready. TRAIN_EXPERT=${TRAIN_EXPERT:-unset}"
echo "[boot] start: tmux new -s train → cd $TRAIN_DIR && python train_wan22_i2v_runpod.py --expert \${TRAIN_EXPERT:-high}"

# --- Jupyter (template startJupyter is overridden by our entrypoint) ---
# updated: 2026-12-05T22:36:00-08:00
if command -v jupyter >/dev/null 2>&1 || command -v jupyter-lab >/dev/null 2>&1; then
  JCMD="$(command -v jupyter-lab 2>/dev/null || echo jupyter)"
  # Runpod injects JUPYTER_PASSWORD when startJupyter=true
  nohup "$JCMD" lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
    --ServerApp.token="${JUPYTER_PASSWORD:-}" \
    --ServerApp.password="" \
    --ServerApp.root_dir="${WORK:-/workspace}" \
    >/tmp/jupyter.log 2>&1 &
  echo "[boot] Jupyter Lab on :8888 (token from JUPYTER_PASSWORD) pid=$!"
else
  echo "[boot] WARN: jupyter not found — SSH only"
fi

# Keep container alive for SSH
sleep infinity
