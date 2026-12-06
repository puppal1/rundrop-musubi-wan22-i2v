# Wan 2.2 CU13 Trainer
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T22:01:00-08:00 -->

Public Runpod community template for **Wan 2.2 I2V A14B** LoRA training with **musubi-tuner** on **CUDA 13.2**.

## Deploy
<!-- 2026-12-05T22:01:00-08:00 -->

**https://console.runpod.io/deploy?template=pvel73kzei**

| | |
|---|---|
| Template | `pvel73kzei` · **Wan 2.2 CU13 Trainer** |
| Image | `runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404` |
| GPU | A100-80GB recommended (14B) |
| Workdir | `/workspace` (Community-safe; no volume required) |

## After boot
<!-- 2026-12-05T22:01:00-08:00 -->

```bash
tmux new -s train
cd /workspace/musubi-train
# put dataset at /workspace/datasets/rekha/{images,videos}
cp dataset-config.toml.example dataset-config.toml
# edit paths if needed
python train_wan22_i2v_runpod.py --expert high   # or: --expert low
```

Optional: Runpod account secret `HF_TOKEN` for Hugging Face downloads.

## Secure + global volume
<!-- 2026-12-05T22:01:00-08:00 -->

Set env `WORK_ROOT=/mnt/workspace` and mount your global/network volume at `/mnt`.
