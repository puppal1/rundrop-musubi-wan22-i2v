# Wan 2.2 Trainer — Secure (≥60GB VRAM)
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T22:22:00-08:00 -->

Public Runpod template for **Wan 2.2 I2V A14B** LoRA training with **musubi-tuner**.

**One template** covers host **CUDA 12.4–13.4** (CU12 image runs on CU12 and CU13 hosts).  
Prefer **Secure Cloud**. Workdir **`/workspace`** — no volume required.

## Minimum GPU: **60GB VRAM**
<!-- 2026-12-05T22:22:00-08:00 -->

| Requirement | Value |
|---|---|
| **Cloud** | **Secure** preferred |
| **Work root** | `/workspace` |
| **Volume** | Not required |
| **Host CUDA** | **12.4–13.4** |
| **Min VRAM** | **≥ 60GB** |
| Recommended | **A100-80GB** |

## Deploy
<!-- 2026-12-05T22:22:00-08:00 -->

**https://console.runpod.io/deploy?template=oebsqy9sjw**

Template id: `oebsqy9sjw` — **Wan 2.2 Trainer Secure (>=60GB)**  
Image: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`

(Old CU13-only twin `pvel73kzei` is unpublished/deprecated.)

## After boot
<!-- 2026-12-05T22:22:00-08:00 -->

```bash
tmux new -s train
cd /workspace/musubi-train
cp dataset-config.toml.example dataset-config.toml
# dataset → /workspace/datasets/rekha/{images,videos}
python train_wan22_i2v_runpod.py --expert high   # or: --expert low
```
