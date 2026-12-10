# Hub publish — wamuStudio
<!-- created: 2026-12-06T09:30:00-08:00 -->
<!-- updated: 2026-12-06T10:05:00-08:00 — Hub test GPU/CUDA fix -->

Goal: list **wamuStudio** (this repo) on https://console.runpod.io/hub for the **next training run** test.

## Already in repo
<!-- created: 2026-12-06T09:30:00-08:00 -->
<!-- updated: 2026-12-06T09:50:00-08:00 -->

| Path | Role |
|---|---|
| `handler.py` | Hub smoke (ping → 200) |
| `.runpod/hub.json` | Listing metadata; `endpointType: LB` so Pod deploy is offered |
| `.runpod/tests.json` | `wamustudio_ping` |
| `.runpod/Dockerfile` | Slim image for Hub build/test |
| `.runpod/README.md` | Hub-facing blurb + 4-tab screenshots |
| `.runpod/screenshots/` | Monitor / Config / Dataset / Queue PNGs |
| `docs/index.html` | Theme gallery mock (GH Pages) with tab switcher |

Existing Pod template (unchanged): `oebsqy9sjw` — still the production train path.

## Your console steps (once release is up)
<!-- created: 2026-12-06T09:30:00-08:00 -->

1. Open https://console.runpod.io/hub → **Add your repo** → **Get Started**
2. Paste: `https://github.com/puppal1/rundrop-musubi-wan22-i2v`
3. Confirm `.runpod/hub.json` + `tests.json` + release are detected
4. Wait **Pending** (build/test) → Runpod **manual review** → live on Hub
5. **Next train:** Deploy from Hub as **Pod** (not Serverless), open `:8675?token=wamu`, run smoke train

## Notes
<!-- created: 2026-12-06T09:30:00-08:00 -->
<!-- updated: 2026-12-06T10:05:00-08:00 -->

- Hub indexes **GitHub releases**, not bare commits — bump a release to refresh the listing.
- Smoke handler does **not** train; full train still needs Pod + dataset under `/workspace/datasets/rekha/`.
- Optional: Hub badge in root README after the listing is approved.
- **2026-12-06T10:05:** first Hub build **failed** — test GPU (4090) had no stock on CUDA 12.x; Hub fell back to unavailable MIG/Blackwell. Fix: `tests.json` → `NVIDIA RTX A6000` + CUDA **13.2/13.0** included. Re-release to rebuild.
