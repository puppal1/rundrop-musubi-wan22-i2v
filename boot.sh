#!/usr/bin/env bash
# created: 2026-12-05T21:55:00-08:00
# updated: 2026-12-05T21:55:00-08:00
# Rundrop musubi Wan22 I2V boot — git/gh + clone + deps; no auto-train.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
WORK="${WORK_ROOT:-/mnt/workspace}"
TRAIN_DIR="$WORK/musubi-train"
MUSUBI_DIR="$WORK/musubi-tuner"
TRAIN_REPO="${TRAIN_REPO:-https://github.com/puppal1/rundrop-musubi-wan22-i2v.git}"
MUSUBI_REPO="${MUSUBI_REPO:-https://github.com/kohya-ss/musubi-tuner.git}"
GIT_NAME="${GIT_NAME:-puppal1}"
GIT_EMAIL="${GIT_EMAIL:-prish.uppal@gmail.com}"

echo "[boot $(date -Is)] work=$WORK"

# --- packages ---
# updated: 2026-12-05T21:55:00-08:00
apt-get update -qq
apt-get install -y -qq git curl tmux ffmpeg ca-certificates >/dev/null
if ! command -v gh >/dev/null 2>&1; then
  curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
    | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg status=none
  chmod go+r /usr/share/keyrings/githubcli-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
    > /etc/apt/sources.list.d/github-cli.list
  apt-get update -qq && apt-get install -y -qq gh >/dev/null
fi

# --- git identity ---
# updated: 2026-12-05T21:55:00-08:00
git config --global user.name "$GIT_NAME"
git config --global user.email "$GIT_EMAIL"
git config --global init.defaultBranch main
git config --global pull.rebase false

# --- GitHub auth (account on this server) ---
# updated: 2026-12-05T21:55:00-08:00
if [[ -n "${GH_TOKEN:-}" ]]; then
  echo "$GH_TOKEN" | gh auth login --with-token 2>/dev/null || true
  gh auth setup-git 2>/dev/null || true
  echo "[boot] gh auth: $(gh api user -q .login 2>/dev/null || echo 'token set')"
else
  echo "[boot] WARN: GH_TOKEN unset — public clones only"
fi

mkdir -p "$WORK" /workspace
# Prefer /mnt when global is mounted; keep /workspace symlink for gym habits
if [[ -d /mnt/workspace ]] || mountpoint -q /mnt 2>/dev/null; then
  mkdir -p "$TRAIN_DIR" "$MUSUBI_DIR" "$WORK/datasets" "$WORK/outputs" "$WORK/hf-cache"
  ln -sfn "$WORK" /workspace/rundrop 2>/dev/null || true
else
  echo "[boot] ERROR: /mnt not mounted — Secure + global required"
  sleep infinity
fi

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
