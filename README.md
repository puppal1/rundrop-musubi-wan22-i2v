# Wan 2.2 Trainer (≥60GB VRAM)
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T22:10:00-08:00 -->

Public Runpod community templates for **Wan 2.2 I2V A14B** LoRA training with **musubi-tuner**.

## Minimum GPU: **60GB VRAM**
<!-- 2026-12-05T22:10:00-08:00 -->

| Requirement | Value |
|---|---|
| **Min VRAM** | **≥ 60GB** |
| Recommended | **A100-80GB** (or H100 / H200 / 96GB class) |
| Too small | L40S 48GB, RTX 4090 24GB, RTX 6000 Ada 48GB, etc. |

Boot runs `nvidia-smi` and **refuses** GPUs under 60GB (`MIN_VRAM_GB=60`). The Runpod console may still list smaller cards — do not deploy those.

## Deploy (public templates)
<!-- 2026-12-05T22:10:00-08:00 -->

| Host CUDA | Template name | Deploy URL |
|---|---|---|
| **12.4–12.9** | Wan 2.2 CU12 Trainer (≥60GB) | https://console.runpod.io/deploy?template=oebsqy9sjw |
| **13.0–13.4** | Wan 2.2 CU13 Trainer (≥60GB) | https://console.runpod.io/deploy?template=pvel73kzei |

- CU13 image **cannot** run on CU12 hosts (and the reverse).
- Both templates are **`public: true`**. Direct deploy links work even if Explore search is slow to index.
- Template ids: `oebsqy9sjw` (CU12), `pvel73kzei` (CU13)

## After boot
<!-- 2026-12-05T22:01:00-08:00 -->

```bash
tmux new -s train
cd /workspace/musubi-train
cp dataset-config.toml.example dataset-config.toml
# put captions+media under /workspace/datasets/rekha/{images,videos}
python train_wan22_i2v_runpod.py --expert high   # or: --expert low
```

Optional: set env/secret `HF_TOKEN` for Hugging Face downloads.

## Storage note
<!-- 2026-12-05T22:10:00-08:00 -->

Default workdir is `/workspace` (container disk). For Secure + global volume, set `WORK_ROOT=/mnt/workspace` and mount at `/mnt`.
