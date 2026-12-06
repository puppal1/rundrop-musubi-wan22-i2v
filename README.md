# Wan 2.2 Trainer — Secure (≥60GB VRAM)
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T22:15:00-08:00 -->

Public Runpod templates for **Wan 2.2 I2V A14B** LoRA training with **musubi-tuner**.

**Training shape: Secure Cloud + global volume at `/mnt`.**  
Community Cloud cannot mount global volumes — do not deploy these templates on Community.

## Minimum GPU: **60GB VRAM**
<!-- 2026-12-05T22:15:00-08:00 -->

| Requirement | Value |
|---|---|
| **Cloud** | **Secure** (required) |
| **Volume** | Global volume mounted at **`/mnt`** |
| **Work root** | `/mnt/workspace` |
| **Min VRAM** | **≥ 60GB** |
| Recommended | **A100-80GB** (or H100 / H200 / 96GB class) |
| Too small | L40S 48GB, RTX 4090 24GB, RTX 6000 Ada 48GB, etc. |

Boot refuses Community/no-`/mnt` (`REQUIRE_GLOBAL_MNT=1`) and GPUs under 60GB (`MIN_VRAM_GB=60`).

## Deploy (Secure)
<!-- 2026-12-05T22:15:00-08:00 -->

| Host CUDA | Template name | Deploy URL |
|---|---|---|
| **12.4–12.9** | Wan 2.2 CU12 Trainer Secure (≥60GB) | https://console.runpod.io/deploy?template=oebsqy9sjw |
| **13.0–13.4** | Wan 2.2 CU13 Trainer Secure (≥60GB) | https://console.runpod.io/deploy?template=pvel73kzei |

1. Open deploy link → **Secure Cloud** (not Community)
2. GPU **≥60GB** (A100-80 recommended) — ~$2.09/hr PCIe / ~$2.19/hr SXM
3. Confirm global volume attached at **`/mnt`** (template defaults to account volume)
4. Deploy

CU13 image **cannot** run on CU12 hosts (and the reverse). Template ids: `oebsqy9sjw` (CU12), `pvel73kzei` (CU13).

## After boot
<!-- 2026-12-05T22:15:00-08:00 -->

```bash
tmux new -s train
cd /mnt/workspace/musubi-train
cp dataset-config.toml.example dataset-config.toml
# put captions+media under /mnt/workspace/datasets/rekha/{images,videos}
python train_wan22_i2v_runpod.py --expert high   # or: --expert low
```

Optional: set env/secret `HF_TOKEN` for Hugging Face downloads.

## Why not Community
<!-- 2026-12-05T22:15:00-08:00 -->

Training needs persistent datasets, HF cache, and checkpoints across pods. That lives on the **global volume**. Community pods cannot mount it — wrong use case for this trainer.
