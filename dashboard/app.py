#!/usr/bin/env python3
# created: 2026-12-06T02:03:00-08:00
# updated: 2026-12-09T16:06:00-08:00 — family switch: wan22_i2v | qwen_image_21
"""wamuStudio — job console on Runpod (:8675). Families: Wan 2.2 musubi + Qwen-Image 2.1 Ostris."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PRODUCT = "wamuStudio"
PRODUCT_SLUG = "wamustudio"
# updated: 2026-12-09T16:06:00-08:00

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("WORK_ROOT", "/workspace"))
JOB = WORK / "job"
TRAIN_DIR = WORK / "musubi-train"
OUTPUTS = WORK / "outputs"
DATASETS = WORK / "datasets" / "rekha"
START_TRAIN = TRAIN_DIR / "start_train.sh"
START_TRAIN_QWEN = HERE.parent / "start_train_qwen.sh"  # template root
DATASET_TOML = TRAIN_DIR / "dataset-config.toml"
MNT_JOB = Path("/mnt/job")

SCHEMA_PATH = HERE / "config_schema.json"  # legacy fallback
SCHEMA_WAN = HERE / "config_schema_wan22.json"
SCHEMA_QWEN = HERE / "config_schema_qwen21.json"
FAMILIES_PATH = HERE / "families.json"
BENCH_PATH = HERE / "benchmarks.json"
STATIC = HERE / "static"

app = FastAPI(title=PRODUCT, version="0.2.0")
if STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def _families() -> dict[str, Any]:
    # created: 2026-12-09T16:06:00-08:00
    return _read_json(
        FAMILIES_PATH,
        {
            "default": "wan22_i2v",
            "families": [
                {"id": "wan22_i2v", "schema": "config_schema_wan22.json", "supports_dual": True},
                {"id": "qwen_image_21", "schema": "config_schema_qwen21.json", "supports_dual": False},
            ],
        },
    )


def _family_meta(family: str | None) -> dict[str, Any]:
    # created: 2026-12-09T16:06:00-08:00
    fams = _families()
    fid = family or fams.get("default") or "wan22_i2v"
    for f in fams.get("families") or []:
        if f.get("id") == fid:
            return f
    return {"id": "wan22_i2v", "schema": "config_schema_wan22.json", "supports_dual": True}


def _schema_path_for(family: str | None) -> Path:
    # created: 2026-12-09T16:06:00-08:00
    meta = _family_meta(family)
    name = meta.get("schema") or "config_schema_wan22.json"
    p = HERE / name
    if p.is_file():
        return p
    if family == "qwen_image_21" and SCHEMA_QWEN.is_file():
        return SCHEMA_QWEN
    if SCHEMA_WAN.is_file():
        return SCHEMA_WAN
    return SCHEMA_PATH


def _active_family(cfg: dict[str, Any] | None = None) -> str:
    # created: 2026-12-09T16:06:00-08:00
    cfg = cfg if cfg is not None else _read_json(JOB / "config.json", {})
    return str(cfg.get("family") or _families().get("default") or "wan22_i2v")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _auth(
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    expected = os.environ.get("DASH_TOKEN") or os.environ.get("JUPYTER_PASSWORD") or ""
    if not expected:
        return
    got = token or ""
    if authorization and authorization.lower().startswith("bearer "):
        got = authorization.split(" ", 1)[1].strip()
    if got != expected:
        raise HTTPException(401, "unauthorized — pass ?token= or Bearer (JUPYTER_PASSWORD / DASH_TOKEN)")


def _read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _default_config(family: str | None = None) -> dict[str, Any]:
    # updated: 2026-12-09T16:06:00-08:00 — family-aware defaults
    fam = family or _families().get("default") or "wan22_i2v"
    schema = _read_json(_schema_path_for(fam), {"groups": []})
    cfg: dict[str, Any] = {
        "_product": PRODUCT,
        "_updated": _now(),
        "family": fam,
        "torch_compile_disable": True,
    }
    if fam == "wan22_i2v":
        cfg["expert"] = "low"
    else:
        cfg["expert"] = "solo"
    expert = str(cfg.get("expert") or "low")
    for g in schema.get("groups", []):
        for f in g.get("fields", []):
            key = f["key"]
            if "default_by_expert" in f:
                cfg[key] = f["default_by_expert"].get(expert, f["default_by_expert"].get("low"))
            elif "default" in f:
                cfg[key] = f["default"]
    cfg["family"] = fam
    return cfg


def _ensure_job_files() -> None:
    JOB.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DATASETS.mkdir(parents=True, exist_ok=True)
    (DATASETS / "images").mkdir(exist_ok=True)
    (DATASETS / "videos").mkdir(exist_ok=True)
    if not (JOB / "config.json").is_file():
        _write_json(JOB / "config.json", _default_config())
    if not (JOB / "queue.json").is_file():
        _write_json(JOB / "queue.json", {"_updated": _now(), "items": []})
    if not (JOB / "progress.json").is_file():
        _write_json(
            JOB / "progress.json",
            {
                "_updated": _now(),
                "product": PRODUCT,
                "status": "idle",
                "phase": "idle",
                "milestones": [],
            },
        )


def _mirror_progress(progress: dict[str, Any]) -> None:
    _write_json(JOB / "progress.json", progress)
    job_id = progress.get("job_id") or progress.get("dual_job_id") or "local"
    if MNT_JOB.exists() or Path("/mnt").exists():
        try:
            dest = MNT_JOB / str(job_id) / "progress.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            _write_json(dest, progress)
        except Exception:
            pass


def _sh(cmd: list[str], timeout: int = 15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return str(e)


def _gpu_info() -> dict[str, Any]:
    out = _sh(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 4:
        return {
            "name": parts[0],
            "util_pct": float(parts[1] or 0),
            "mem_used_mb": float(parts[2] or 0),
            "mem_total_mb": float(parts[3] or 0),
        }
    return {"name": "unknown", "util_pct": 0, "mem_used_mb": 0, "mem_total_mb": 0}


def _disk(path: Path) -> dict[str, Any]:
    try:
        u = shutil.disk_usage(path)
        return {"path": str(path), "free_gb": round(u.free / 1e9, 2), "total_gb": round(u.total / 1e9, 2)}
    except Exception:
        return {"path": str(path), "free_gb": None, "total_gb": None}


def _inductor_workers() -> int:
    out = _sh(["bash", "-lc", "ps -eo cmd | grep -E 'inductor|torchinductor' | grep -v grep | wc -l"])
    try:
        return int(out.strip().splitlines()[-1])
    except Exception:
        return 0


def _tmux_sessions() -> list[str]:
    out = _sh(["tmux", "ls"])
    if "no server" in out.lower() or "error" in out.lower():
        return []
    return [ln.split(":")[0] for ln in out.splitlines() if ":" in ln]


def _compile_off_ok(family: str | None = None) -> bool:
    # updated: 2026-12-09T16:06:00-08:00
    fam = family or _active_family()
    if fam == "qwen_image_21":
        script = START_TRAIN_QWEN if START_TRAIN_QWEN.is_file() else HERE.parent / "start_train_qwen.sh"
        if not script.is_file():
            return False
        return "TORCH_COMPILE_DISABLE" in script.read_text(encoding="utf-8", errors="ignore")
    if not START_TRAIN.is_file():
        return False
    return "TORCH_COMPILE_DISABLE=1" in START_TRAIN.read_text(encoding="utf-8", errors="ignore")


def _parse_log_tail(expert: str, n: int = 80) -> dict[str, Any]:
    # updated: 2026-12-09T16:06:00-08:00 — accept solo for Qwen
    log = OUTPUTS / f"train_{expert}.log"

    text = ""
    if log.is_file():
        lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
        text = "\n".join(lines[-n:])
    phase = "idle"
    if "Encoding dataset" in text or "wan_cache_latents" in text or "cache_latents" in text:
        phase = "caching_latents"
    if "cache_text" in text or "text_encoder" in text.lower() or "cache_text_embeddings" in text:
        phase = "caching_text"
    if (
        "wan_train_network" in text
        or "Trainable" in text
        or "epoch" in text.lower()
        or "sd_trainer" in text
        or "[qwen] launching Ostris" in text
    ):
        phase = "training"
    if "Saving" in text or "saved" in text.lower():
        phase = "saving"
    if "Training exit code: 0" in text:
        phase = "done"
    if "ai-toolkit not found" in text or "Training exit code: 2" in text:
        phase = "waiting_toolkit"
    if "Traceback" in text or "ERROR" in text:
        phase = "error"
    s_it = None
    m = re.findall(r"([\d.]+)s/it", text)
    if m:
        try:
            s_it = float(m[-1])
        except Exception:
            pass
    # also it/s → invert
    if s_it is None:
        m2 = re.findall(r"([\d.]+)it/s", text)
        if m2:
            try:
                v = float(m2[-1])
                if v > 0:
                    s_it = 1.0 / v
            except Exception:
                pass
    epoch = None
    em = re.findall(r"epoch\s*[:=]?\s*(\d+)", text, re.I)
    if em:
        epoch = int(em[-1])
    step = None
    sm = re.findall(r"step\s*[:=]?\s*(\d+)", text, re.I)
    if sm:
        step = int(sm[-1])
    # tqdm 45/120 or 22it
    it_cur, it_total = None, None
    mt = re.findall(r"(\d+)\s*/\s*(\d+)\s*\[", text)
    if mt:
        it_cur, it_total = int(mt[-1][0]), int(mt[-1][1])
    else:
        mi = re.findall(r"\r?(\d+)it\s*\[", text)
        if mi:
            it_cur = int(mi[-1])
    return {
        "expert": expert,
        "log_path": str(log),
        "tail": text,
        "phase": phase,
        "s_per_it": s_it,
        "epoch": epoch,
        "step": step,
        "it_cur": it_cur,
        "it_total": it_total,
    }


def _loss_series(max_points: int = 500) -> dict[str, Any]:
    """Best-effort TB scalar read; empty if no events yet."""
    points: list[dict[str, float]] = []
    milestones: list[dict[str, Any]] = []
    logs_root = OUTPUTS
    event_files: list[Path] = []
    if logs_root.is_dir():
        event_files = list(logs_root.rglob("events.out.tfevents.*"))
    if not event_files:
        return {"points": points, "milestones": milestones, "source": None}
    event_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    chosen = event_files[0]
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ea = EventAccumulator(str(chosen.parent), size_guidance={"scalars": max_points})
        ea.Reload()
        tags = ea.Tags().get("scalars") or []
        tag = next((t for t in tags if "loss" in t.lower()), tags[0] if tags else None)
        if tag:
            for e in ea.Scalars(tag)[-max_points:]:
                points.append({"step": float(e.step), "value": float(e.value)})
        # epoch-ish milestones every save_every from config
        cfg = _read_json(JOB / "config.json", {})
        try:
            save_every = int(cfg.get("save_every_n_epochs") or 5)
        except Exception:
            save_every = 5
        if points:
            max_step = int(points[-1]["step"])
            for s in range(0, max_step + 1, max(1, save_every)):
                milestones.append({"step": s, "label": f"save@{s}", "kind": "save"})
            milestones.append({"step": 0, "label": "train_start", "kind": "phase"})
        return {"points": points, "milestones": milestones, "source": str(chosen), "tag": tag}
    except Exception as e:
        return {"points": points, "milestones": milestones, "source": str(chosen), "error": str(e)}


def _benchmark_for(gpu_name: str) -> dict[str, Any]:
    bench = _read_json(BENCH_PATH, {"gpus": {}})
    gpus = bench.get("gpus") or {}
    if gpu_name in gpus:
        return gpus[gpu_name]
    for k, v in gpus.items():
        if k != "default" and k.lower() in gpu_name.lower():
            return v
    return gpus.get("default") or {}


def _dataset_stats() -> dict[str, Any]:
    # updated: 2026-12-06T02:19:00-08:00 — feed ETA from real media counts
    exts_img = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    exts_vid = {".mp4", ".webm", ".mov", ".mkv"}
    images = videos = 0
    img_dir, vid_dir = DATASETS / "images", DATASETS / "videos"
    if img_dir.is_dir():
        images = sum(1 for f in img_dir.iterdir() if f.is_file() and f.suffix.lower() in exts_img)
    if vid_dir.is_dir():
        videos = sum(1 for f in vid_dir.iterdir() if f.is_file() and f.suffix.lower() in exts_vid)
    # musubi often has 1 image bucket + 2 video buckets → ~ images + 2*videos train units/epoch
    units_per_epoch = images + max(videos, 0) * 2
    return {
        "images": images,
        "videos": videos,
        "units_per_epoch": units_per_epoch,
        "media_total": images + videos,
    }


def _running_train_sessions() -> list[str]:
    """tmux sessions that look like active trains."""
    # updated: 2026-12-06T02:19:00-08:00
    out = []
    for s in _tmux_sessions():
        if s == "train" or s.startswith("train-"):
            out.append(s)
    return out


def _eta_burn(status: dict[str, Any], loginfo: dict[str, Any]) -> dict[str, Any]:
    # updated: 2026-12-06T02:19:00-08:00 — live rate + dataset-sized remaining work
    gpu = status.get("gpu") or {}
    b = _benchmark_for(gpu.get("name") or "")
    usd = float(os.environ.get("POD_USD_PER_HR") or b.get("usd_per_hr_hint") or 2.19)
    ds = _dataset_stats()
    live = loginfo.get("s_per_it")
    phase = loginfo.get("phase") or "idle"
    if live:
        rate = float(live)
        rate_source = "live"
    elif phase in ("caching_latents",):
        rate = float(b.get("cache_latent_s_per_it_short") or 3.0)
        rate_source = "benchmark_cache"
    elif phase in ("caching_text",):
        rate = float(b.get("cache_text_s_per_it") or 2.0)
        rate_source = "benchmark_text"
    else:
        rate = float(b.get("train_s_per_step") or 5.0)
        rate_source = "benchmark_train"
    cfg = _read_json(JOB / "config.json", {})
    try:
        max_epochs = int(cfg.get("max_epochs") or 20)
    except Exception:
        max_epochs = 20
    epoch = int(loginfo.get("epoch") or 0)
    steps_per_epoch = max(1, int(ds.get("units_per_epoch") or 50))
    remaining_epochs = max(0, max_epochs - epoch)
    # remaining train steps approx
    eta_s = remaining_epochs * steps_per_epoch * rate
    it_cur = loginfo.get("it_cur")
    it_total = loginfo.get("it_total")
    if phase in ("caching_latents", "caching_text"):
        if it_total and it_cur is not None:
            left = max(0, int(it_total) - int(it_cur))
        else:
            # dataset-sized cache remaining guess
            left = max(0, int(ds.get("media_total") or 50) - int(it_cur or 0))
        eta_s = left * rate
        # plus remaining train after cache
        eta_s += max_epochs * steps_per_epoch * float(b.get("train_s_per_step") or rate)
    progress = _read_json(JOB / "progress.json", {})
    started = progress.get("started_ts")
    elapsed_h = 0.0
    if started:
        try:
            elapsed_h = max(0.0, (time.time() - float(started)) / 3600.0)
        except Exception:
            pass
    return {
        "usd_per_hr": usd,
        "rate_s": round(rate, 3),
        "rate_source": rate_source,
        "eta_seconds": round(eta_s),
        "eta_human": f"{int(eta_s // 3600)}h {int((eta_s % 3600) // 60)}m",
        "elapsed_usd": round(elapsed_h * usd, 2),
        "projected_usd": round((elapsed_h + eta_s / 3600.0) * usd, 2),
        "gpu_benchmark": b,
        "dataset": ds,
        "steps_per_epoch_est": steps_per_epoch,
        "phase": phase,
        "gpu_util_pct": gpu.get("util_pct"),
        "gpu_name": gpu.get("name"),
    }


def _list_checkpoints() -> list[dict[str, Any]]:
    roots = [OUTPUTS, WORK / "outputs" / "resume_checkpoints", Path("/mnt/loras")]
    found: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.rglob("*.safetensors"):
            try:
                st = p.stat()
                found.append(
                    {
                        "path": str(p),
                        "name": p.name,
                        "size_mb": round(st.st_size / 1e6, 2),
                        "mtime": st.st_mtime,
                    }
                )
            except Exception:
                pass
    found.sort(key=lambda x: x["mtime"], reverse=True)
    return found[:100]


def _cache_status() -> list[dict[str, Any]]:
    rows = []
    for sub in ("images", "videos"):
        base = DATASETS / sub
        caches = []
        if base.is_dir():
            for c in base.glob("cache*"):
                if c.is_dir():
                    n = sum(1 for _ in c.rglob("*") if _.is_file())
                    caches.append({"path": str(c), "files": n})
        media = 0
        if base.is_dir():
            media = sum(
                1
                for f in base.iterdir()
                if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov"}
            )
        rows.append({"bucket": sub, "media_files": media, "caches": caches})
    return rows


class ConfigBody(BaseModel):
    config: dict[str, Any]


class YamlBody(BaseModel):
    yaml_text: str


class TomlBody(BaseModel):
    toml_text: str


class QueueEnqueue(BaseModel):
    expert: str | None = None
    dual: bool = False
    dual_order: list[str] | None = None


class TrainAction(BaseModel):
    expert: str = "solo"  # updated: 2026-12-09T16:06:00-08:00 — Qwen uses solo
    dual_job_id: str | None = None
    family: str | None = None


class CacheAction(BaseModel):
    action: str  # clear_latent | clear_text


@app.on_event("startup")
def _startup() -> None:
    # updated: 2026-12-06T02:04:00-08:00
    _ensure_job_files()


@app.get("/", response_class=HTMLResponse)
def index(token: str | None = None) -> HTMLResponse:
    _ = token
    index_path = STATIC / "index.html"
    if not index_path.is_file():
        return HTMLResponse(f"<h1>{PRODUCT}</h1><p>static/index.html missing</p>", status_code=500)
    html = index_path.read_text(encoding="utf-8")
    html = html.replace("{{PRODUCT}}", PRODUCT).replace("{{PRODUCT_SLUG}}", PRODUCT_SLUG)
    return HTMLResponse(html)


@app.get("/api/meta")
def meta(_: None = Depends(_auth)) -> dict[str, Any]:
    # updated: 2026-12-09T16:06:00-08:00
    cfg = _read_json(JOB / "config.json", {}) if (JOB / "config.json").is_file() else {}
    fam = _active_family(cfg)
    return {
        "product": PRODUCT,
        "slug": PRODUCT_SLUG,
        "port": 8675,
        "work": str(WORK),
        "family": fam,
        "families": _families(),
        "compile_off_ok": _compile_off_ok(fam),
        "qwen_runner": str(START_TRAIN_QWEN),
        "qwen_runner_present": START_TRAIN_QWEN.is_file(),
    }


@app.get("/api/families")
def families(_: None = Depends(_auth)) -> Any:
    # created: 2026-12-09T16:06:00-08:00
    return _families()


@app.get("/api/schema")
def schema(family: str | None = None, _: None = Depends(_auth)) -> Any:
    # updated: 2026-12-09T16:06:00-08:00
    fam = family or _active_family()
    data = _read_json(_schema_path_for(fam), {})
    data["_family"] = fam
    return data


@app.get("/api/config")
def get_config(_: None = Depends(_auth)) -> Any:
    _ensure_job_files()
    return _read_json(JOB / "config.json", _default_config())


@app.put("/api/config")
def put_config(body: ConfigBody, _: None = Depends(_auth)) -> Any:
    cfg = dict(body.config)
    cfg["torch_compile_disable"] = True
    cfg["_product"] = PRODUCT
    cfg["_updated"] = _now()
    if not cfg.get("family"):
        cfg["family"] = _families().get("default") or "wan22_i2v"
    _write_json(JOB / "config.json", cfg)
    # yaml mirror
    try:
        import yaml  # type: ignore

        (JOB / "config.override.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )
    except Exception:
        (JOB / "config.override.yaml").write_text(
            json.dumps(cfg, indent=2), encoding="utf-8"
        )
    return cfg


@app.get("/api/config/yaml")
def get_yaml(_: None = Depends(_auth)) -> dict[str, str]:
    p = JOB / "config.override.yaml"
    if p.is_file():
        return {"yaml_text": p.read_text(encoding="utf-8")}
    cfg = _read_json(JOB / "config.json", _default_config())
    try:
        import yaml  # type: ignore

        return {"yaml_text": yaml.safe_dump(cfg, sort_keys=False)}
    except Exception:
        return {"yaml_text": json.dumps(cfg, indent=2)}


@app.put("/api/config/yaml")
def put_yaml(body: YamlBody, _: None = Depends(_auth)) -> Any:
    text = body.yaml_text
    try:
        import yaml  # type: ignore

        cfg = yaml.safe_load(text) or {}
    except Exception:
        cfg = json.loads(text)
    if not isinstance(cfg, dict):
        raise HTTPException(400, "YAML/JSON must be a mapping")
    return put_config(ConfigBody(config=cfg))


@app.get("/api/dataset/toml")
def get_toml(_: None = Depends(_auth)) -> dict[str, str]:
    if DATASET_TOML.is_file():
        return {"toml_text": DATASET_TOML.read_text(encoding="utf-8")}
    example = TRAIN_DIR / "dataset-config.toml.example"
    if example.is_file():
        return {"toml_text": example.read_text(encoding="utf-8")}
    return {"toml_text": ""}


@app.put("/api/dataset/toml")
def put_toml(body: TomlBody, _: None = Depends(_auth)) -> dict[str, str]:
    DATASET_TOML.parent.mkdir(parents=True, exist_ok=True)
    DATASET_TOML.write_text(body.toml_text, encoding="utf-8")
    return {"ok": "true", "path": str(DATASET_TOML)}


@app.get("/api/status")
def status(_: None = Depends(_auth)) -> dict[str, Any]:
    _ensure_job_files()
    gpu = _gpu_info()
    cfg = _read_json(JOB / "config.json", {}) or {}
    fam = _active_family(cfg)
    expert = cfg.get("expert") or ("solo" if fam == "qwen_image_21" else "low")
    loginfo = _parse_log_tail(str(expert))
    st = {
        "product": PRODUCT,
        "ts": _now(),
        "family": fam,
        "gpu": gpu,
        "disk_workspace": _disk(WORK),
        "disk_mnt": _disk(Path("/mnt")) if Path("/mnt").exists() else None,
        "tmux": _tmux_sessions(),
        "train_sessions": _running_train_sessions(),
        "inductor_workers": _inductor_workers(),
        "compile_off_ok": _compile_off_ok(fam),
        "cache": _cache_status(),
        "dataset": _dataset_stats(),
        "log": loginfo,
        "eta": _eta_burn({"gpu": gpu}, loginfo),
        "progress": _read_json(JOB / "progress.json", {}),
        "family_meta": _family_meta(fam),
    }
    return st


@app.get("/api/log")
def log(expert: str = "low", n: int = 120, _: None = Depends(_auth)) -> dict[str, Any]:
    # updated: 2026-12-09T16:06:00-08:00
    if expert in ("", "auto"):
        expert = "solo" if _active_family() == "qwen_image_21" else "low"
    return _parse_log_tail(expert, n)


@app.post("/api/family")
def set_family(family: str = Query(...), _: None = Depends(_auth)) -> Any:
    # created: 2026-12-09T16:06:00-08:00 — switch schema + reset defaults for family
    ids = {f.get("id") for f in (_families().get("families") or [])}
    if family not in ids:
        raise HTTPException(400, f"unknown family {family}; want {sorted(ids)}")
    cfg = _default_config(family)
    _write_json(JOB / "config.json", cfg)
    try:
        import yaml  # type: ignore

        (JOB / "config.override.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )
    except Exception:
        (JOB / "config.override.yaml").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return {"ok": True, "family": family, "config": cfg, "schema": _read_json(_schema_path_for(family), {})}


@app.get("/api/loss")
def loss(_: None = Depends(_auth)) -> dict[str, Any]:
    return _loss_series()


@app.get("/api/progress")
def progress(_: None = Depends(_auth)) -> Any:
    """Canonical progress for agent poll → local rundrop progress.json."""
    _ensure_job_files()
    return _read_json(JOB / "progress.json", {})


@app.get("/api/checkpoints")
def checkpoints(_: None = Depends(_auth)) -> dict[str, Any]:
    return {"items": _list_checkpoints()}


@app.get("/api/queue")
def get_queue(_: None = Depends(_auth)) -> Any:
    _ensure_job_files()
    return _read_json(JOB / "queue.json", {"items": []})


@app.post("/api/queue/enqueue")
def enqueue(body: QueueEnqueue, _: None = Depends(_auth)) -> Any:
    _ensure_job_files()
    q = _read_json(JOB / "queue.json", {"items": []})
    items = q.get("items") or []
    cfg = _read_json(JOB / "config.json", _default_config())
    fam = _active_family(cfg)
    if body.dual and fam == "qwen_image_21":
        # created: 2026-12-09T16:06:00-08:00
        raise HTTPException(400, "Qwen-Image 2.1 has no high/low dual — enqueue solo only")
    if body.dual:
        dual_id = f"dual-{uuid.uuid4().hex[:8]}"
        order = body.dual_order or ["low", "high"]
        for ex in order:
            items.append(
                {
                    "id": f"{ex}-{uuid.uuid4().hex[:6]}",
                    "expert": ex,
                    "dual_job_id": dual_id,
                    "status": "queued",
                    "created": _now(),
                    "config_snapshot": {**cfg, "expert": ex},
                }
            )
        q["dual_job_id"] = dual_id
    else:
        ex = body.expert or cfg.get("expert") or ("solo" if fam == "qwen_image_21" else "low")
        items.append(
            {
                "id": f"{ex}-{uuid.uuid4().hex[:6]}",
                "expert": ex,
                "family": fam,
                "dual_job_id": None,
                "status": "queued",
                "created": _now(),
                "config_snapshot": {**cfg, "expert": ex, "family": fam},
            }
        )
    q["items"] = items
    q["_updated"] = _now()
    q["_product"] = PRODUCT
    _write_json(JOB / "queue.json", q)
    return q


@app.post("/api/train/start")
def train_start(body: TrainAction, _: None = Depends(_auth)) -> dict[str, Any]:
    # updated: 2026-12-09T16:06:00-08:00 — family branch Wan | Qwen
    cfg = _read_json(JOB / "config.json", {})
    fam = body.family or cfg.get("family") or _families().get("default") or "wan22_i2v"
    fmeta = _family_meta(fam)
    if not _compile_off_ok(fam):
        raise HTTPException(400, f"runner missing TORCH_COMPILE_DISABLE for family={fam}")
    live = _running_train_sessions()
    if live:
        raise HTTPException(
            409,
            f"refuse start: train already live ({', '.join(live)}). Stop it first.",
        )
    gpu = _gpu_info()
    try:
        min_vram = float(os.environ.get("MIN_VRAM_GB") or fmeta.get("min_vram_gb") or 60)
    except Exception:
        min_vram = float(fmeta.get("min_vram_gb") or 60)
    vram_gb = float(gpu.get("mem_total_mb") or 0) / 1024.0
    if vram_gb and vram_gb < min_vram:
        raise HTTPException(
            400,
            f"refuse start: GPU VRAM ≈{vram_gb:.0f}GB < min {min_vram:g} for family={fam}",
        )
    expert = body.expert if fam == "wan22_i2v" else "solo"
    cfg["family"] = fam
    cfg["expert"] = expert
    cfg["torch_compile_disable"] = True
    _write_json(JOB / "config.json", cfg)
    env = os.environ.copy()
    env["TORCH_COMPILE_DISABLE"] = "1"
    env["TORCHDYNAMO_DISABLE"] = "1"
    env["JOB_CONFIG"] = str(JOB / "config.json")
    env["WORK_ROOT"] = str(WORK)
    if cfg.get("cache_num_workers"):
        env["CACHE_NUM_WORKERS"] = str(cfg["cache_num_workers"])
    if cfg.get("omp_num_threads"):
        env["OMP_NUM_THREADS"] = str(cfg["omp_num_threads"])
        env["MKL_NUM_THREADS"] = str(cfg["omp_num_threads"])
    if fam == "wan22_i2v" and cfg.get("cache_mode") == "force_redo":
        _clear_caches(latent=True, text=False)
    log_path = OUTPUTS / f"train_{expert}.log"
    if fam == "qwen_image_21":
        runner = START_TRAIN_QWEN
        if not runner.is_file():
            raise HTTPException(400, f"missing {runner}")
        cwd = str(WORK / "ostris-qwen")
        Path(cwd).mkdir(parents=True, exist_ok=True)
        subprocess.Popen(
            ["bash", str(runner), expert],
            cwd=cwd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        if not START_TRAIN.is_file():
            raise HTTPException(400, f"missing {START_TRAIN}")
        subprocess.Popen(
            ["bash", str(START_TRAIN), expert],
            cwd=str(TRAIN_DIR),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    prog = {
        "_updated": _now(),
        "product": PRODUCT,
        "status": "running",
        "phase": "starting",
        "family": fam,
        "expert": expert,
        "dual_job_id": body.dual_job_id,
        "job_id": body.dual_job_id or f"{fam}-{expert}",
        "started_ts": time.time(),
        "log": str(log_path),
        "milestones": [{"ts": _now(), "label": "train_start", "kind": "phase"}],
        "recipe_status": fmeta.get("recipe_status") or "ok",
    }
    _mirror_progress(prog)
    q = _read_json(JOB / "queue.json", {"items": []})
    for it in q.get("items") or []:
        if it.get("expert") == expert and it.get("status") == "queued":
            it["status"] = "running"
            it["started"] = _now()
            it["family"] = fam
            break
    q["_updated"] = _now()
    _write_json(JOB / "queue.json", q)
    return {"ok": True, "expert": expert, "family": fam, "product": PRODUCT}


@app.post("/api/train/stop")
def train_stop(body: TrainAction, _: None = Depends(_auth)) -> dict[str, Any]:
    expert = body.expert
    _sh(["tmux", "kill-session", "-t", f"train-{expert}"])
    # legacy session name
    _sh(["tmux", "kill-session", "-t", "train"])
    prog = _read_json(JOB / "progress.json", {})
    prog.update(
        {
            "_updated": _now(),
            "status": "stopped",
            "phase": "stopped",
            "expert": expert,
        }
    )
    ms = prog.get("milestones") or []
    ms.append({"ts": _now(), "label": "stopped", "kind": "phase"})
    prog["milestones"] = ms
    _mirror_progress(prog)
    q = _read_json(JOB / "queue.json", {"items": []})
    for it in q.get("items") or []:
        if it.get("expert") == expert and it.get("status") == "running":
            it["status"] = "stopped"
            it["finished"] = _now()
    _write_json(JOB / "queue.json", q)
    return {"ok": True, "expert": expert}


def _clear_caches(latent: bool, text: bool) -> list[str]:
    removed = []
    if latent:
        for sub in ("images", "videos"):
            base = DATASETS / sub
            if base.is_dir():
                for c in base.glob("cache*"):
                    if c.is_dir():
                        shutil.rmtree(c, ignore_errors=True)
                        removed.append(str(c))
    if text:
        # text caches often sit beside dataset cache dirs as *.npz
        for p in DATASETS.rglob("*text*"):
            if p.is_dir() and "cache" in p.name.lower():
                shutil.rmtree(p, ignore_errors=True)
                removed.append(str(p))
    return removed


@app.post("/api/cache")
def cache_action(body: CacheAction, _: None = Depends(_auth)) -> dict[str, Any]:
    if body.action == "clear_latent":
        return {"removed": _clear_caches(True, False)}
    if body.action == "clear_text":
        return {"removed": _clear_caches(False, True)}
    raise HTTPException(400, "action must be clear_latent or clear_text")


@app.post("/api/upload")
async def upload(
    kind: str = Query("images"),
    file: UploadFile = File(...),
    _: None = Depends(_auth),
) -> dict[str, Any]:
    if kind not in ("images", "videos"):
        raise HTTPException(400, "kind=images|videos")
    dest_dir = DATASETS / kind
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = Path(file.filename or "upload.bin").name
    dest = dest_dir / name
    data = await file.read()
    dest.write_bytes(data)
    return {"ok": True, "path": str(dest), "bytes": len(data)}


@app.get("/api/samples")
def samples(_: None = Depends(_auth)) -> dict[str, Any]:
    imgs = []
    img_dir = DATASETS / "images"
    if img_dir.is_dir():
        for p in sorted(img_dir.iterdir())[:40]:
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                imgs.append({"path": str(p), "name": p.name, "url": f"/api/file?path={p}"})
    ckpts = _list_checkpoints()[:10]
    sample_dir_files = []
    for p in OUTPUTS.rglob("*"):
        if "samples" in p.parts and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            sample_dir_files.append({"path": str(p), "name": p.name, "url": f"/api/file?path={p}"})
            if len(sample_dir_files) >= 20:
                break
    return {"dataset_images": imgs, "checkpoints": ckpts, "train_samples": sample_dir_files}


@app.get("/api/file")
def get_file(path: str, _: None = Depends(_auth)) -> FileResponse:
    p = Path(path).resolve()
    allowed = [WORK.resolve(), Path("/mnt").resolve()]
    if not any(str(p).startswith(str(a)) for a in allowed):
        raise HTTPException(403, "path not allowed")
    if not p.is_file():
        raise HTTPException(404, "missing")
    return FileResponse(str(p))


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"product": PRODUCT, "ok": "true"}
