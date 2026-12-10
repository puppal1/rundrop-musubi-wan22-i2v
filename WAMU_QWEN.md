# wamuStudio · Qwen-Image 2.1 family
<!-- created: 2026-12-09T16:06:00-08:00 -->
<!-- updated: 2026-12-09T16:06:00-08:00 -->

Header **Family** switch: `wan22_i2v` (musubi) | `qwen_image_21` (Ostris). <!-- 2026-12-09T16:06:00-08:00 -->

## What shipped
<!-- created: 2026-12-09T16:06:00-08:00 -->

| Piece | Path |
|---|---|
| Families index | `dashboard/families.json` |
| Wan schema | `dashboard/config_schema_wan22.json` (+ legacy `config_schema.json`) |
| Qwen schema | `dashboard/config_schema_qwen21.json` — **provisional** knobs |
| API | `GET /api/families` · `GET /api/schema?family=` · `POST /api/family?family=` |
| Runner | `start_train_qwen.sh` → writes Ostris YAML · runs `ai-toolkit` if present |
| UI | Family select · solo queue · hide Wan dual when Qwen |

## Qwen train path on Pod
<!-- created: 2026-12-09T16:06:00-08:00 -->

1. Put image+`.txt` under `/workspace/datasets/rekha/images/` (from `qwen/dataset/rekha/_candidates`). <!-- 2026-12-09T16:06:00-08:00 -->
2. Open `:8675` → Family **Qwen-Image 2.1** → Config → Save. <!-- 2026-12-09T16:06:00-08:00 -->
3. Queue **Enqueue solo** → **Start**. <!-- 2026-12-09T16:06:00-08:00 -->
4. Needs `AI_TOOLKIT_ROOT` (default `/app/ai-toolkit`) with Ostris `run.py`. Else YAML is written and phase=`waiting_toolkit`. <!-- 2026-12-09T16:06:00-08:00 -->

## Not locked
<!-- created: 2026-12-09T16:06:00-08:00 -->

Recipe knobs remain scratch (`OSTRIS_QWEN_IMAGE_21_A100.md`). Do not treat UI defaults as owned. Edit **2511** is infer-only — not this family. <!-- 2026-12-09T16:06:00-08:00 -->
