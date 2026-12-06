#!/usr/bin/env python3
# created: 2026-12-05T21:55:00-08:00
# updated: 2026-12-05T23:42:00-08:00
"""Wan 2.2 I2V A14B LoRA — Runpod /mnt edition (musubi-tuner).

Usage:
  python train_wan22_i2v_runpod.py --expert high
  python train_wan22_i2v_runpod.py --expert low
  python train_wan22_i2v_runpod.py --expert high --merge lightning
"""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import subprocess
import sys

# --- paths (container /workspace; volume optional) ---
# updated: 2026-12-05T21:55:00-08:00
# updated: 2026-12-05T22:19:00-08:00 — default /workspace (no forced /mnt)
WORK = os.environ.get("WORK_ROOT", "/workspace")
MUSUBI_DIR = f"{WORK}/musubi-tuner"
OUTPUT_DIR = f"{WORK}/outputs"
RESUME_DIR = f"{WORK}/outputs/resume_checkpoints"
DATASET_CONFIG = os.environ.get(
    "DATASET_CONFIG", f"{WORK}/musubi-train/dataset-config.toml"
)
HF_CACHE = f"{WORK}/hf-cache"

OUTPUT_NAME = "rekha-wan22-i2v"
MERGE_STRENGTH = 1.0
SCRIPT_TASK = "i2v"

LR_SCHEDULER = "polynomial"
LR_SCHEDULER_POWER = "2"
MIN_LR_RATIO = "0.01"
OPTIMIZER = "adamw8bit"
SEED = "1996"
DISCRETE_FLOW_SHIFT = "5.0"

EXPERT_CONFIG = {
    "high": {
        "learning_rate": "1e-4",
        "network_dim": "8",
        "network_alpha": "8",
        "max_epochs": "20",
        "save_every": "5",
    },
    "low": {
        "learning_rate": "8e-5",
        "network_dim": "42",
        "network_alpha": "42",
        "max_epochs": "20",
        "save_every": "5",
    },
}

MERGE_PRESETS = {
    "lightning": {
        "repo_id": "lightx2v/Wan2.2-Lightning",
        "i2v": {
            "high": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
            "low": "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
        },
    },
}


def main() -> int:
    # updated: 2026-12-05T21:55:00-08:00
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", choices=["high", "low"], required=True)
    ap.add_argument("--merge", default=None)
    args = ap.parse_args()
    noise = args.expert
    merge = args.merge or None
    expert = EXPERT_CONFIG[noise]
    is_high = noise == "high"
    label = "HIGH-NOISE" if is_high else "LOW-NOISE"

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESUME_DIR, exist_ok=True)
    os.makedirs(HF_CACHE, exist_ok=True)
    os.environ.setdefault("HF_HOME", HF_CACHE)
    os.environ.setdefault("HF_HUB_CACHE", HF_CACHE)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    if not os.path.isfile(DATASET_CONFIG):
        print(f"ERROR: missing {DATASET_CONFIG} — copy dataset-config.toml.example and point at /mnt dataset")
        return 2
    if not os.path.isdir(MUSUBI_DIR):
        print(f"ERROR: musubi not at {MUSUBI_DIR} — run boot.sh first")
        return 2

    os.chdir(MUSUBI_DIR)
    script_prefix = (
        "src/musubi_tuner/"
        if os.path.exists("src/musubi_tuner/wan_train_network.py")
        else ""
    )

    import huggingface_hub  # noqa: WPS433 — after HF env

    def cached_download(repo_id: str, filename: str) -> str:
        try:
            return huggingface_hub.hf_hub_download(
                repo_id=repo_id, filename=filename, local_files_only=True
            )
        except Exception:
            return huggingface_hub.hf_hub_download(repo_id=repo_id, filename=filename)

    comfy_22 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    comfy_21 = "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
    dit_file = (
        f"split_files/diffusion_models/wan2.2_i2v_"
        f"{'high' if is_high else 'low'}_noise_14B_fp16.safetensors"
    )
    dit_path = cached_download(comfy_22, dit_file)
    vae_path = cached_download(comfy_21, "split_files/vae/wan_2.1_vae.safetensors")
    t5_path = cached_download("Wan-AI/Wan2.1-I2V-14B-720P", "models_t5_umt5-xxl-enc-bf16.pth")

    if merge:
        preset = MERGE_PRESETS.get(merge)
        if not preset or SCRIPT_TASK not in preset:
            print(f"WARN: unknown merge {merge}; stock DiT")
        else:
            mf = preset[SCRIPT_TASK].get(noise)
            if mf:
                print(f"NOTE: merge preset {merge} requested — use Modal merge path or pre-merge offline; stock DiT for now")
                _ = cached_download(preset["repo_id"], mf)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    name = f"{OUTPUT_NAME}-{noise}-{timestamp}"
    run_out = f"{OUTPUT_DIR}/{OUTPUT_NAME}"
    os.makedirs(run_out, exist_ok=True)

    print("=" * 60)
    print(f"  Wan 2.2 I2V A14B — {label} (Runpod /mnt)")
    print(f"  Output: {name}")
    print("=" * 60)

    resume = None
    cands = sorted(glob.glob(f"{RESUME_DIR}/*.safetensors"), key=os.path.getmtime, reverse=True)
    if cands:
        resume = cands[0]
        print(f"  RESUME: {resume}")

    # updated: 2026-12-05T23:42:00-08:00
    # Cache: VAE on GPU (no --vae_cache_cpu) — A100-80 had ~36% GPU / 11GB with CPU feature
    # cache while Modal-matched flag left headroom unused. Cap workers (default=cpu-1 ≈254 thrash).
    # --skip_existing so high can reuse caches copied to /mnt → /workspace.
    cache_workers = os.environ.get("CACHE_NUM_WORKERS", "8")
    print(f"  cache_latents: GPU VAE, num_workers={cache_workers}, skip_existing")
    subprocess.run(
        [
            "python",
            f"{script_prefix}wan_cache_latents.py",
            "--dataset_config",
            DATASET_CONFIG,
            "--vae",
            vae_path,
            "--i2v",
            "--num_workers",
            cache_workers,
            "--skip_existing",
        ],
        check=True,
    )
    subprocess.run(
        [
            "python",
            f"{script_prefix}wan_cache_text_encoder_outputs.py",
            "--dataset_config",
            DATASET_CONFIG,
            "--t5",
            t5_path,
            "--batch_size",
            "16",
            "--fp8_t5",
            "--num_workers",
            cache_workers,
            "--skip_existing",
        ],
        check=True,
    )

    min_ts, max_ts = ("900", "1000") if is_high else ("0", "900")
    train_cmd = [
        "accelerate",
        "launch",
        "--num_cpu_threads_per_process",
        "1",
        "--mixed_precision",
        "fp16",
        f"{script_prefix}wan_train_network.py",
        "--task",
        "i2v-A14B",
        "--dit",
        dit_path,
        "--vae",
        vae_path,
        "--t5",
        t5_path,
        "--dataset_config",
        DATASET_CONFIG,
        "--sdpa",
        "--mixed_precision",
        "fp16",
        "--fp8_base",
        "--fp8_scaled",
        "--vae_cache_cpu",
        "--min_timestep",
        min_ts,
        "--max_timestep",
        max_ts,
        "--preserve_distribution_shape",
        "--optimizer_type",
        OPTIMIZER,
        "--optimizer_args",
        "weight_decay=0.01",
        "--learning_rate",
        expert["learning_rate"],
        "--lr_scheduler",
        LR_SCHEDULER,
        "--lr_scheduler_min_lr_ratio",
        MIN_LR_RATIO,
        "--lr_scheduler_power",
        LR_SCHEDULER_POWER,
        "--gradient_checkpointing",
        "--max_data_loader_n_workers",
        "2",
        "--persistent_data_loader_workers",
        "--network_module",
        "networks.lora_wan",
        "--network_dim",
        expert["network_dim"],
        "--network_alpha",
        expert["network_alpha"],
        "--timestep_sampling",
        "shift",
        "--discrete_flow_shift",
        DISCRETE_FLOW_SHIFT,
        "--max_train_epochs",
        expert["max_epochs"],
        "--save_every_n_epochs",
        expert["save_every"],
        "--seed",
        SEED,
        "--output_dir",
        run_out,
        "--output_name",
        name,
        "--log_with",
        "tensorboard",
        "--logging_dir",
        f"{run_out}/logs",
    ]
    if resume:
        train_cmd += ["--network_weights", resume]

    result = subprocess.run(train_cmd)
    print(f"\nTraining exit code: {result.returncode}")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
