# Job setup — dual Secure A100 (high + low)
<!-- created: 2026-12-05T23:24:00-08:00 -->
<!-- updated: 2026-12-05T23:24:00-08:00 -->

For rundrop job `2026-12-05_2223_wan22-secure-dual` and any similar high+low pair on template `oebsqy9sjw`.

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
4. Dataset at `/workspace/datasets/rekha/` (from `/mnt/datasets/rekha` if needed).
5. Launch: `bash /workspace/musubi-train/start_train.sh high`
6. First 1–2 min: **0** inductor workers, **~2–3 s/it** on short media, GPU util rising.
7. If ~40 s/it or 30+ workers → kill tmux session, fix helper, relaunch. Do not wait it out.

Logs: `/workspace/outputs/train_high.log` · tmux `train-high`.
