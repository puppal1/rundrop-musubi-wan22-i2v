# wamuStudio on Runpod Hub
<!-- created: 2026-12-06T09:30:00-08:00 -->
<!-- updated: 2026-12-06T09:50:00-08:00 — 4-tab screenshots -->

**wamuStudio** is the in-pod job console for Wan 2.2 I2V LoRA training (musubi-tuner).

| Mode | What you get |
|---|---|
| **Hub smoke (this Dockerfile)** | `handler.py` ping → 200 OK for Hub build/test |
| **Pod deploy (real train)** | `boot.sh` → Jupyter :8888 + **wamuStudio :8675** + TensorBoard :6006 |

## Screenshots
<!-- created: 2026-12-06T09:50:00-08:00 -->

| Monitor | Config |
|---|---|
| ![Monitor](screenshots/01-monitor.png) | ![Config](screenshots/02-config.png) |

| Dataset | Queue |
|---|---|
| ![Dataset](screenshots/03-dataset.png) | ![Queue](screenshots/04-queue.png) |

## Credentials (plaintext on purpose)
<!-- created: 2026-12-06T09:30:00-08:00 -->

Connect URLs include your **pod id** (only visible to who spun it). Defaults:

| Service | Cred |
|---|---|
| wamuStudio `:8675` | `?token=wamu` (`JUPYTER_PASSWORD`) |
| Jupyter `:8888` | token `wamu` |

## Next steps after Hub approve
<!-- created: 2026-12-06T09:30:00-08:00 -->

1. Deploy as **Pod** (≥60 GB VRAM, Secure A100 preferred).
2. Open `https://<podId>-8675.proxy.runpod.net/?token=wamu`
3. Upload dataset / start train from wamuStudio (compile off).

Full docs: repo root `README.md` + `JOB_SETUP.md`.
