# rundrop musubi Wan 2.2 I2V — Runpod template
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T21:55:00-08:00 -->

Secure Cloud **A100-80GB** ×2 (high + low). Global vol at `/mnt`. Survives Cursor restarts (tmux).

## Deploy
<!-- 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-05T21:58:00-08:00 -->

1. Template id **`pvel73kzei`** — name `rundrop-musubi-wan22-i2v`
2. Image: **`runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404`** (CUDA **13.2** — matches A100 Secure stock)
3. GPU: Secure A100 PCIe **$2.09/hr** or SXM **$2.19/hr**
4. Attach global volume `cmw5johrl000007l21o5z6o7n` → `/mnt`
5. Two pods: env `TRAIN_EXPERT=high` / `TRAIN_EXPERT=low`
6. GitHub: private repo https://github.com/puppal1/rundrop-musubi-wan22-i2v — pods auth via secret `GH_TOKEN`

## On boot
<!-- 2026-12-05T21:55:00-08:00 -->

`boot.sh` configures git (`puppal1`), logs into GitHub via `GH_TOKEN`, clones this repo + `kohya-ss/musubi-tuner` under `/mnt/workspace/`, installs deps. Then sleeps — train is manual in tmux.

## Train
<!-- 2026-12-05T21:55:00-08:00 -->

```bash
tmux new -s train
cd /mnt/workspace/musubi-train
python train_wan22_i2v_runpod.py --expert high   # or low
```

Dataset must already be on `/mnt/workspace/datasets/rekha/` (not in this git repo).

## Secrets (Runpod)
<!-- 2026-12-05T21:55:00-08:00 -->

| Secret | Env |
|---|---|
| `HF_TOKEN` | `{{ RUNPOD_SECRET_HF_TOKEN }}` |
| `GH_TOKEN` | `{{ RUNPOD_SECRET_GH_TOKEN }}` |
