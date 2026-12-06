# Job setup — dual Secure A100 (high + low)
<!-- created: 2026-12-05T23:24:00-08:00 -->
<!-- updated: 2026-12-06T02:04:00-08:00 -->

For rundrop job `2026-12-05_2223_wan22-secure-dual` and any similar high+low pair on template `oebsqy9sjw`.

Prefer **Rundrop Deck** on Connect `:8675` (`/?token=<JUPYTER_PASSWORD>`) for config, dual enqueue, start/stop, log/loss milestones, and ETA/$ burn.

## Hard rule — never skip compile OFF
<!-- 2026-12-05T23:24:00-08:00 -->

Measured on Secure A100-SXM `qcwtfs68xipxis` (2026-12-05):

| Mode | `wan_cache_latents` | Workers |
|---|---|---|
| Raw python / compile on | **~40 s/it** | **34** inductor |
| `start_train.sh` (compile off) | **~1.8–3 s/it** short clips | **0** |

**Do not repeat on high.** Only:

```bash
bash /workspace/musubi-train/start_train.sh high   # or: low
```

Never: `python train_wan22_i2v_runpod.py --expert …` without the env exports in `start_train.sh`.

## High spin checklist
<!-- 2026-12-05T23:24:00-08:00 -->

1. User resumes/spins high after low reaches **epoch 1** (agent does not create/start).
2. Wait boot: Jupyter :8888, TensorBoard :6006, `[boot] ready`.
3. Confirm helper has compile off:
   ```bash
   grep TORCH_COMPILE_DISABLE /workspace/musubi-train/start_train.sh
   ```
4. Dataset **and latent caches** on `/workspace/datasets/rekha/`:
   ```bash
   # on low after cache finishes — keep for high
   mkdir -p /mnt/datasets/rekha
   rsync -a /workspace/datasets/rekha/ /mnt/datasets/rekha/
   # on high after boot
   rsync -a /mnt/datasets/rekha/ /workspace/datasets/rekha/
   ```
   Trainer uses `--skip_existing` so high skips already-cached latents/text.
5. Confirm latest train script (GPU VAE cache + `num_workers=8`):
   ```bash
   grep -n 'num_workers\\|vae_cache_cpu\\|skip_existing' /workspace/musubi-train/train_wan22_i2v_runpod.py
   # cache_latents should NOT pass --vae_cache_cpu; train step may still use --vae_cache_cpu
   ```
6. Launch: `bash /workspace/musubi-train/start_train.sh high`
7. First 1–2 min: **0** inductor workers; GPU util should be **higher** than ~36% during cache; short media faster than CPU-VAE path.
8. If ~40 s/it or 30+ inductor workers → kill tmux, fix helper, relaunch. Do not wait it out.

## Cache speed notes (git defaults)
<!-- 2026-12-05T23:42:00-08:00 -->

| Lever | Git default now | Why |
|---|---|---|
| Compile | OFF via `start_train.sh` | 34 inductor workers → ~40 s/it |
| `wan_cache_latents` VAE | **GPU** (no `--vae_cache_cpu`) | CPU feature-cache left A100 at ~36% / 11GB |
| `num_workers` | **8** (`CACHE_NUM_WORKERS`) | musubi default `cpu_count-1` ≈ 254 on Secure |
| `--skip_existing` | on | reuse `/mnt` caches on high |
| Train step `--vae_cache_cpu` | **kept** | save VRAM during DiT train |

This **low** run started before those cache flags landed — do not restart it mid-cache.

Logs: `/workspace/outputs/train_high.log` · tmux `train-high`.
