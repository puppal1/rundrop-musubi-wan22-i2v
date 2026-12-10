# Wan 2.2 Trainer + wamuStudio — Secure (≥60GB VRAM)
<!-- created: 2026-12-05T21:55:00-08:00 -->
<!-- updated: 2026-12-09T16:06:00-08:00 — Qwen-Image 2.1 family switch -->

Public Runpod template for **Wan 2.2 I2V A14B** LoRA training with **musubi-tuner**, plus **wamuStudio** (Ostris-shaped job console on Connect **:8675**).

**Also:** Family switch to **Qwen-Image 2.1** (Ostris) — see [`WAMU_QWEN.md`](WAMU_QWEN.md). Recipe provisional. <!-- 2026-12-09T16:06:00-08:00 -->

**Deploy (Pod template):** https://console.runpod.io/deploy?template=oebsqy9sjw  
Template id: `oebsqy9sjw` · Image CU12 (`cuda12.4.1`) · host CUDA **12.4–13.4** · Secure preferred · **≥60GB** GPU (A100-80)

**Hub (console.runpod.io/hub):** scaffold in `.runpod/` + root `handler.py` — see [`HUB_PUBLISH.md`](HUB_PUBLISH.md). After approval, prefer **Deploy → Pod** from the Hub page for the next train test. Default token **`wamu`**.

## wamuStudio
<!-- created: 2026-12-06T02:04:00-08:00 -->
<!-- updated: 2026-12-06T09:50:00-08:00 — 4-tab screenshots -->

Product name for the in-pod console (not “dashboard”): **wamuStudio**.  
Families: **Wan 2.2 I2V** (default) · **Qwen-Image 2.1** (header select). <!-- 2026-12-09T16:06:00-08:00 -->

Theme gallery / mock: https://puppal1.github.io/rundrop-musubi-wan22-i2v/

| Monitor | Config |
|---|---|
| ![Monitor](docs/screenshots/01-monitor.png) | ![Config](docs/screenshots/02-config.png) |

| Dataset | Queue |
|---|---|
| ![Dataset](docs/screenshots/03-dataset.png) | ![Queue](docs/screenshots/04-queue.png) |

| Port | Service |
|---|---|
| **8675** | **wamuStudio** — config (form+YAML), dataset TOML, cache/resume, dual queue, log/loss+milestones, ETA/$ burn, upload/samples |
| **8888** | Jupyter Lab |
| **6006** | TensorBoard |

URL: `https://<podId>-8675.proxy.runpod.net/?token=<JUPYTER_PASSWORD>`  
Agent poll: `GET /api/progress` → local rundrop `progress.json`. Launch train only via wamuStudio or `start_train.sh` (compile-off).

## Hard rules (learned)
<!-- 2026-12-05T22:51:00-08:00 -->

| Do | Don't |
|---|---|
| Work on **`/workspace`** (container disk) | Mount global volume at **`/workspace`** — git/chmod fails → exit 128 loop |
| Optional global at **`/mnt`** for LoRAs/datasets keep | Expect Community + global (Community cannot mount global) |
| Wait for boot: Jupyter **:8888** + **wamuStudio :8675** self-boot early (before musubi pip); TB **:6006** after deps | Panic forever — early HTTP should answer; if Jupyter flakes use wamuStudio upload + watchdog restarts |
| After musubi deps, torch is re-pinned **2.4.1 + torchvision 0.19.1** | Leave torch 2.15 + old torchvision (breaks `torchvision::nms`) |
| Start train via `start_train.sh` / wamuStudio (compile **off**) | Run raw python without `TORCH_COMPILE_DISABLE` — inductor thrash on cache |

## Torch compile OFF (required for cache speed)
<!-- 2026-12-05T23:23:00-08:00 -->

`start_train.sh` exports:

- `TORCH_COMPILE_DISABLE=1`
- `TORCHDYNAMO_DISABLE=1`
- `TORCHINDUCTOR_COMPILE_THREADS=1`
- `OMP_NUM_THREADS=8` / `MKL_NUM_THREADS=8`

**Measured on Secure A100-SXM (qcwtfs68xipxis, 2026-12-05):**

| Mode | `wan_cache_latents` rate | Workers | Notes |
|---|---|---|---|
| Default (compile on) | **~40 s/it** | **34** inductor | CPU thrash; GPU underused |
| Compile disabled | **~1.8–3 s/it** short clips | **0** | ~10–20× faster; longer clips naturally ~15–19 s/it |

Do **not** re-enable torch.compile for latent/text cache on this template unless you re-measure. Keep these env vars in any alternate launch path.

Dual high+low job playbook (no repeats on high): see [`JOB_SETUP.md`](JOB_SETUP.md). <!-- 2026-12-05T23:24:00-08:00 -->

## Deploy checklist
<!-- 2026-12-05T22:51:00-08:00 -->

1. Open deploy link → **Secure Cloud**
2. GPU **A100 80GB** (PCIe ~$2.09/hr or SXM ~$2.19/hr)
3. Optional: attach global volume at **`/mnt`** only (never `/workspace`)
4. Set env `TRAIN_EXPERT=high` or `low` (informational; you still pass `--expert` below)
5. Deploy → wait until SSH/Jupyter up (first boot installs deps + re-pins torch; several minutes)

### HTTP services after boot
<!-- 2026-12-05T22:51:00-08:00 -->

| Port | Service | URL |
|---|---|---|
| **8675** | **wamuStudio** | `https://<podId>-8675.proxy.runpod.net/?token=<JUPYTER_PASSWORD>` |
| **8888** | Jupyter Lab | `https://<podId>-8888.proxy.runpod.net` (token = `JUPYTER_PASSWORD`) |
| **6006** | TensorBoard | `https://<podId>-6006.proxy.runpod.net` (`/workspace/outputs`) |
| **22** | SSH | `ssh <podId>-…@ssh.runpod.io` |

## Start training
<!-- 2026-12-05T22:54:00-08:00 -->

### 1. Dataset

Put media under:

```text
/workspace/datasets/rekha/images/   # image + matching .txt captions
/workspace/datasets/rekha/videos/   # video + matching .txt captions
```

Optional keep-copy on volume: `/mnt/datasets/rekha/` (same layout).

### 2. Start train (use the helper)

```bash
bash /workspace/musubi-train/start_train.sh high   # or: low
```

That creates tmux session `train-high` / `train-low` and tees to  
`/workspace/outputs/train_high.log` or `train_low.log`.  
Also forces torch.compile **off** (see table above) — required; do not strip those exports.

Attach: `tmux attach -t train-high`  
Detach: `Ctrl-b` then `d`.

### 3. Where logs appear
<!-- 2026-12-05T22:54:00-08:00 -->

| Place | What you see |
|---|---|
| **Runpod → Logs → Container** | Boot lines **plus** `[train] …` lines (boot tails the job log into stdout) |
| **File** | `/workspace/outputs/train_<expert>.log` |
| **tmux** | Live interactive session |
| **TensorBoard :6006** | Scalars under `/workspace/outputs` once training writes them |

Container Logs alone used to stop at `[boot] ready` because train ran only inside detached tmux — fixed by the log-forwarder in `boot.sh` + `start_train.sh`.

Outputs / checkpoints: `/workspace/outputs/` (resume under `outputs/resume_checkpoints/` when used).

### 4. What the script does
<!-- 2026-12-05T22:51:00-08:00 -->

1. Downloads DiT / VAE / T5 into `/workspace/hf-cache` (needs `HF_TOKEN` secret for gated repos if required)
2. `wan_cache_latents` → `wan_cache_text_encoder_outputs`
3. `accelerate launch wan_train_network.py` for the chosen expert (`high` or `low`)

## Boot sequence (automatic)
<!-- 2026-12-05T22:51:00-08:00 -->

1. VRAM ≥60GB gate  
2. Clone this repo + musubi-tuner into `/workspace`  
3. Install deps; **force torch==2.4.1 / torchvision==0.19.1 / torchaudio==2.4.1 (cu124)**  
4. Start Jupyter **:8888** + TensorBoard **:6006**  
5. Start log-forwarder (`tail -F` train_*.log → Container Logs as `[train] …`)  
6. `sleep infinity` (SSH stays up; you start train with `start_train.sh`)

## Troubleshooting
<!-- 2026-12-05T22:51:00-08:00 -->

| Symptom | Fix |
|---|---|
| Container exit **128**, `chmod … Operation not permitted` | Global was on `/workspace` — remount at `/mnt`, restart |
| `torchvision::nms does not exist` | Re-pin: `pip3 install --force-reinstall torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124` then delete `/workspace/.musubi_deps_ok` only if you need a full deps redo |
| Jupyter/TB stuck **Initializing** | Boot still installing, or old image without TB/Jupyter start — pull latest boot from this repo |
| `/tmp/trainrepo already exists` | Entrypoint now `rm -rf /tmp/trainrepo` before clone |
| Cache stuck ~40 s/it + dozens of inductor workers | Kill train; restart with `start_train.sh` (compile off). Expect ~2–3 s/it on short media |
| Cache GPU ~36% / slow vs Modal with compile already off | Pull latest `train_wan22_i2v_runpod.py`: GPU VAE for cache (no `--vae_cache_cpu`), `--num_workers 8`, `--skip_existing`. Train step still uses `--vae_cache_cpu`. <!-- 2026-12-05T23:42:00-08:00 --> |
| `Unable to convert output to PyTorch tensors` / `is_torch_available False` | `transformers` 5.x needs torch≥2.5; we pin 2.4.1. Fix: `pip3 install 'transformers>=4.46.0,<5'` then restart train. <!-- 2026-12-05T23:48:00-08:00 --> |
| Connect :8888 stuck **Initializing** / log `No such file or directory: /lab` | Boot ran `jupyter-lab lab`. Fixed in boot — use `jupyter-lab` alone (or `jupyter lab`). Restart Jupyter; train unaffected. TB `:6006` often already OK. <!-- 2026-12-06T00:12:00-08:00 --> |

Source: https://github.com/puppal1/rundrop-musubi-wan22-i2v  
