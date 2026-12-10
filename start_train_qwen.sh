#!/usr/bin/env bash
# created: 2026-12-09T16:06:00-08:00
# updated: 2026-12-09T16:06:00-08:00
# wamuStudio Qwen-Image 2.1 runner (Ostris). Provisional — recipe not locked.
set -euo pipefail

export TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

WORK="${WORK_ROOT:-/workspace}"
JOB_CFG="${JOB_CONFIG:-$WORK/job/config.json}"
OUT_DIR="${WORK}/outputs"
TRAIN_DIR="${WORK}/ostris-qwen"
LOG="${OUT_DIR}/train_solo.log"
SLOT="${1:-solo}"

mkdir -p "$OUT_DIR" "$TRAIN_DIR" "$WORK/datasets/rekha/images"
touch "$LOG"

echo "[qwen] $(date -u +%Y-%m-%dT%H:%M:%SZ) start slot=$SLOT cfg=$JOB_CFG" | tee -a "$LOG"

# Write Ostris-shaped YAML from JOB_CONFIG (python one-shot).
python3 - <<'PY' | tee -a "$LOG"
# created: 2026-12-09T16:06:00-08:00
import json, os, pathlib, sys
from datetime import datetime, timezone

work = pathlib.Path(os.environ.get("WORK_ROOT", "/workspace"))
cfg_path = pathlib.Path(os.environ.get("JOB_CONFIG", str(work / "job" / "config.json")))
out_dir = work / "outputs"
train_dir = work / "ostris-qwen"
ds_images = work / "datasets" / "rekha" / "images"
cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

name = cfg.get("output_name") or "rekha-qwen21"
stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
yaml_path = train_dir / f"{name}_{stamp}.yaml"

# Scratch Ostris config — NOT locked (see OSTRIS_QWEN_IMAGE_21_A100.md)
doc = f"""# auto-written by start_train_qwen.sh · {stamp}
# family: qwen_image_21 · provisional
job: {name}_{stamp}
config:
  name: {name}_{stamp}
  process:
    - type: sd_trainer
      training_folder: "{out_dir.as_posix()}"
      device: cuda:0
      trigger_word: "{cfg.get('trigger') or 'rekha_1996'}"
      network:
        type: lora
        linear: {cfg.get('network_dim') or 16}
        linear_alpha: {cfg.get('network_alpha') or 16}
      save:
        dtype: float16
        save_every: {cfg.get('save_every_n_steps') or 500}
        max_step_saves_to_keep: 8
      datasets:
        - folder_path: "{ds_images.as_posix()}"
          caption_ext: txt
          caption_dropout_rate: 0.05
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: [1024]
      train:
        batch_size: 1
        steps: {cfg.get('max_steps') or 3000}
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: flowmatch
        optimizer: adamw8bit
        lr: {cfg.get('learning_rate') or '1e-4'}
        timestep_type: {cfg.get('timestep_type') or 'shift'}
        dtype: bf16
      model:
        name_or_path: "{cfg.get('name_or_path') or 'Comfy-Org/Qwen-Image-2.1'}"
        arch: "{cfg.get('arch') or 'qwen_image_2'}"
        quantize: {str(bool(cfg.get('quantize', True))).lower()}
        qtype: "{cfg.get('qtype') or 'convrot8'}"
        quantize_te: {str(bool(cfg.get('quantize_te', True))).lower()}
        qtype_te: "{cfg.get('qtype_te') or 'convrot8'}"
        low_vram: {str(bool(cfg.get('low_vram', False))).lower()}
      sample:
        sampler: flowmatch
        sample_every: {cfg.get('sample_every_n_steps') or 500}
        width: 1024
        height: 1024
        prompts:
          - "{cfg.get('trigger') or 'rekha_1996'}, mid-50s, clear face, waist-up, soft studio light, no bindi"
"""
train_dir.mkdir(parents=True, exist_ok=True)
yaml_path.write_text(doc, encoding="utf-8")
print(f"[qwen] wrote {yaml_path}")
# marker for wamuStudio
(work / "job" / "qwen_last_yaml.json").write_text(
    json.dumps({"yaml": str(yaml_path), "ts": stamp, "family": "qwen_image_21"}, indent=2) + "\n",
    encoding="utf-8",
)
PY

# Prefer Ostris ai-toolkit if present; else idle with clear message.
AT_ROOT="${AI_TOOLKIT_ROOT:-/app/ai-toolkit}"
if [[ -f "$AT_ROOT/run.py" ]]; then
  YAML=$(python3 -c "import json,pathlib; print(json.loads(pathlib.Path('$WORK/job/qwen_last_yaml.json').read_text())['yaml'])")
  echo "[qwen] launching Ostris: $AT_ROOT/run.py $YAML" | tee -a "$LOG"
  # tmux session name train-solo for wamuStudio stop
  if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t train-solo 2>/dev/null || true
    tmux new-session -d -s train-solo "cd '$AT_ROOT' && python run.py '$YAML' 2>&1 | tee -a '$LOG'; echo Training exit code: \${PIPESTATUS[0]} | tee -a '$LOG'"
    echo "[qwen] tmux train-solo started" | tee -a "$LOG"
  else
    (cd "$AT_ROOT" && python run.py "$YAML" 2>&1 | tee -a "$LOG")
    echo "Training exit code: $?" | tee -a "$LOG"
  fi
else
  echo "[qwen] WARN: Ostris ai-toolkit not found at $AT_ROOT" | tee -a "$LOG"
  echo "[qwen] YAML written under $TRAIN_DIR — install toolkit or set AI_TOOLKIT_ROOT, then re-run." | tee -a "$LOG"
  echo "[qwen] UI/config path is ready; train binary deferred." | tee -a "$LOG"
  # Keep a short tmux so monitor shows activity without fake train
  if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t train-solo 2>/dev/null || true
    tmux new-session -d -s train-solo "echo '[qwen] waiting for ai-toolkit at $AT_ROOT' | tee -a '$LOG'; sleep 5; echo 'Training exit code: 2' | tee -a '$LOG'"
  fi
  exit 2
fi
