#!/usr/bin/env bash
# created: 2026-12-05T21:55:00-08:00
# updated: 2026-12-06T02:16:00-08:00
# Wan 2.2 Trainer boot — Secure, /workspace; Jupyter :8888 + TB :6006 + wamuStudio :8675.
# Jupyter/wamuStudio self-boot early so Connect is not stuck Initializing during musubi pip.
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

# Optional gate only if explicitly enabled (default off)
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

mkdir -p "$TRAIN_DIR" "$MUSUBI_DIR" "$WORK/datasets" "$WORK/outputs" "$WORK/hf-cache" "$WORK/job"

export HF_HOME="$WORK/hf-cache"
export HF_HUB_CACHE="$WORK/hf-cache"
export HF_HUB_ENABLE_HF_TRANSFER=1

# --- HTTP helpers (early self-boot for Connect probes) ---
# updated: 2026-12-06T02:16:00-08:00
port_up() {
  local p="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -lnt 2>/dev/null | grep -q ":${p} " && return 0
  fi
  if command -v curl >/dev/null 2>&1; then
    curl -sf -o /dev/null --max-time 1 "http://127.0.0.1:${p}/" && return 0
  fi
  return 1
}

start_jupyter() {
  # jupyter-lab must NOT get a trailing "lab" arg — becomes cwd /lab and dies.
  if port_up 8888; then
    echo "[boot] Jupyter already listening :8888"
    return 0
  fi
  if command -v jupyter-lab >/dev/null 2>&1; then
    nohup jupyter-lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
      --ServerApp.token="${JUPYTER_PASSWORD:-}" \
      --ServerApp.password="" \
      --ServerApp.root_dir="${WORK:-/workspace}" \
      >/tmp/jupyter.log 2>&1 &
    echo "[boot] Jupyter Lab :8888 pid=$! (jupyter-lab; token=JUPYTER_PASSWORD)"
  elif command -v jupyter >/dev/null 2>&1; then
    nohup jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
      --ServerApp.token="${JUPYTER_PASSWORD:-}" \
      --ServerApp.password="" \
      --ServerApp.root_dir="${WORK:-/workspace}" \
      >/tmp/jupyter.log 2>&1 &
    echo "[boot] Jupyter Lab :8888 pid=$! (jupyter lab; token=JUPYTER_PASSWORD)"
  else
    echo "[boot] WARN: jupyter not found yet"
    return 1
  fi
}

start_wamu() {
  local dir="${1:-$TRAIN_DIR/dashboard}"
  if port_up 8675; then
    echo "[boot] wamuStudio already listening :8675"
    return 0
  fi
  if [[ ! -f "$dir/app.py" ]]; then
    echo "[boot] WARN: wamuStudio missing at $dir"
    return 1
  fi
  chmod +x "$dir/run.sh" 2>/dev/null || true
  nohup bash "$dir/run.sh" >/tmp/wamuStudio.log 2>&1 &
  echo "[boot] wamuStudio :8675 pid=$! (self-boot; log=/tmp/wamuStudio.log)"
}

# Bring Jupyter up BEFORE long musubi pip so Connect :8888 is not Initializing for minutes.
start_jupyter || true

# --- clone helpers (global volumes reject chmod/locks — keep git on container disk) ---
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
    rm -rf "$tmp/repo/.git"
    cp -a "$tmp/repo/." "$dest/"
    rm -rf "$tmp"
  fi
}

# --- clone train repo ---
# updated: 2026-12-05T22:31:00-08:00
clone_or_sync "$TRAIN_REPO" "$TRAIN_DIR"

# Early wamuStudio (after TRAIN_DIR exists) — Connect :8675 while musubi still installing.
# updated: 2026-12-06T02:16:00-08:00
pip3 install -q fastapi uvicorn python-multipart pyyaml 2>/dev/null || true
start_wamu "$TRAIN_DIR/dashboard" || true

# --- clone musubi ---
# updated: 2026-12-05T22:31:00-08:00
clone_or_sync "$MUSUBI_REPO" "$MUSUBI_DIR"

# --- python deps (once) ---
# updated: 2026-12-05T23:48:00-08:00
# transformers 5.x disables torch unless >=2.5 — we pin torch 2.4.1 for cu124, so cap transformers <5.
MARKER="$WORK/.musubi_deps_ok"
if [[ ! -f "$MARKER" ]]; then
  pip3 install -q --upgrade pip
  pip3 install -q "transformers>=4.46.0,<5" huggingface_hub hf_transfer pydantic==1.10.13 albumentations==1.4.3 accelerate tensorboard fastapi uvicorn python-multipart pyyaml
  (
    cd "$MUSUBI_DIR"
    pip3 install -q -r requirements.txt 2>/dev/null || pip3 install -q -e .
  )
  # musubi can bump torch to incompatible pair — re-pin image CUDA 12.4 match
  if [[ "${TORCH_PIN:-1}" == "1" ]]; then
    pip3 install -q --force-reinstall torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
  fi
  # re-assert transformers after musubi requirements (may pull 5.x)
  pip3 install -q "transformers>=4.46.0,<5"
  touch "$MARKER"
  echo "[boot] deps installed"
else
  echo "[boot] deps marker present — skip"
fi
# updated: 2026-12-05T23:48:00-08:00 — heal pods that already have marker + transformers 5.x
python3 - <<'PY' || pip3 install -q "transformers>=4.46.0,<5"
import transformers
from transformers.utils import is_torch_available
assert transformers.__version__.startswith("4."), transformers.__version__
assert is_torch_available(), "transformers cannot see torch"
print(f"[boot] transformers {transformers.__version__} torch_ok={is_torch_available()}")
PY

# Make start helper executable when present
# updated: 2026-12-05T22:54:00-08:00
chmod +x "$TRAIN_DIR/start_train.sh" 2>/dev/null || true
# updated: 2026-12-06T02:04:00-08:00 — wamuStudio
chmod +x "$TRAIN_DIR/dashboard/run.sh" 2>/dev/null || true
mkdir -p "$WORK/job"
# light deps for wamuStudio even when musubi marker already present
pip3 install -q fastapi uvicorn python-multipart pyyaml 2>/dev/null || true

echo "[boot] ready. TRAIN_EXPERT=${TRAIN_EXPERT:-unset}"
echo "[boot] README: https://github.com/puppal1/rundrop-musubi-wan22-i2v#readme"
echo "[boot] train: bash $TRAIN_DIR/start_train.sh high   # or: low"
echo "[boot] wamuStudio: https://<podId>-8675.proxy.runpod.net  (token=JUPYTER_PASSWORD)"
echo "[boot] job logs: $WORK/outputs/train_*.log (also forwarded to Container Logs)"

# --- Forward job logs into container stdout (Runpod Logs → Container) ---
# updated: 2026-12-05T22:54:00-08:00
# tmux/train does not write to PID1; without this, dashboard only shows boot.
mkdir -p "$WORK/outputs"
touch "$WORK/outputs/train_high.log" "$WORK/outputs/train_low.log"
(
  # -F follows through rotate/recreate; prefix keeps streams readable in UI
  tail -n0 -F "$WORK/outputs/train_high.log" "$WORK/outputs/train_low.log" 2>/dev/null \
    | while IFS= read -r line; do
        printf '%s\n' "[train] $line"
      done
) &
echo "[boot] log-forwarder pid=$! → Container Logs"

# --- Ensure HTTP services after deps (idempotent) ---
# updated: 2026-12-06T02:16:00-08:00
start_jupyter || true

# --- TensorBoard :6006 (entrypoint overrides Runpod HTTP probe) ---
# updated: 2026-12-05T22:51:00-08:00
if ! port_up 6006; then
  if command -v tensorboard >/dev/null 2>&1; then
    nohup tensorboard --logdir="${WORK}/outputs" --host 0.0.0.0 --port 6006 \
      >/tmp/tensorboard.log 2>&1 &
    echo "[boot] TensorBoard :6006 pid=$! logdir=${WORK}/outputs"
  else
    echo "[boot] WARN: tensorboard not found — :6006 will stay Initializing"
  fi
else
  echo "[boot] TensorBoard already listening :6006"
fi

start_wamu "$TRAIN_DIR/dashboard" || true

# Watchdog: Jupyter flakes under load — restart if :8888 drops. Prefer wamuStudio for uploads.
# updated: 2026-12-06T02:16:00-08:00
(
  while true; do
    sleep 45
    if ! port_up 8888; then
      echo "[boot] watchdog: Jupyter :8888 down — restart"
      start_jupyter || true
    fi
    if ! port_up 8675; then
      echo "[boot] watchdog: wamuStudio :8675 down — restart"
      start_wamu "$TRAIN_DIR/dashboard" || true
    fi
  done
) >/tmp/http-watchdog.log 2>&1 &
echo "[boot] http-watchdog pid=$! (jupyter+wamuStudio)"

# Keep container alive for SSH
sleep infinity
