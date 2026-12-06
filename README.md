# Wan 2.2 Trainer — Secure (≥60GB VRAM)
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T22:19:00-08:00 -->

Public Runpod templates for **Wan 2.2 I2V A14B** LoRA training with **musubi-tuner**.

**Prefer Secure Cloud.** Workdir is **`/workspace`** (container disk) — **no volume required** to boot.  
Global `/mnt` is optional (e.g. keep-set LoRAs only); Comfy-on-global is abandoned — see `GLOBAL_VOLUME_NOTES.md`.

## Minimum GPU: **60GB VRAM**
<!-- 2026-12-05T22:19:00-08:00 -->

| Requirement | Value |
|---|---|
| **Cloud** | **Secure** preferred |
| **Work root** | `/workspace` (default) |
| **Volume** | **Not required** for train boot |
| **Min VRAM** | **≥ 60GB** |
| Recommended | **A100-80GB** (or H100 / H200 / 96GB class) |
| Too small | L40S 48GB, RTX 4090 24GB, RTX 6000 Ada 48GB, etc. |

Boot refuses GPUs under 60GB (`MIN_VRAM_GB=60`).

## Deploy
<!-- 2026-12-05T22:19:00-08:00 -->

| Host CUDA | Template name | Deploy URL |
|---|---|---|
| **12.4–12.9** | Wan 2.2 CU12 Trainer Secure (>=60GB) | https://console.runpod.io/deploy?template=oebsqy9sjw |
| **13.0–13.4** | Wan 2.2 CU13 Trainer Secure (>=60GB) | https://console.runpod.io/deploy?template=pvel73kzei |

1. Open deploy link → **Secure Cloud**
2. GPU **≥60GB** (A100-80 recommended)
3. Deploy — **skip volume** unless you intentionally want `/mnt` for LoRAs

## After boot
<!-- 2026-12-05T22:19:00-08:00 -->

```bash
tmux new -s train
cd /workspace/musubi-train
cp dataset-config.toml.example dataset-config.toml
# put captions+media under /workspace/datasets/rekha/{images,videos}
python train_wan22_i2v_runpod.py --expert high   # or: --expert low
```
