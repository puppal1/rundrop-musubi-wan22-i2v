# created: 2026-12-05T22:01:00-08:00
# updated: 2026-12-05T22:01:00-08:00
"""Rename + publish Wan 2.2 CU13 Trainer template. No secret values printed."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"
TID = "pvel73kzei"


def api(method: str, path: str, body: dict | None = None) -> dict:
    key = os.environ["RUNPOD_API_KEY"]
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        f"{API}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req) as resp:
            raw = resp.read()
            return {} if not raw else json.loads(raw)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path} -> {e.code}: {e.read().decode()[:2000]}") from e


def main() -> None:
    # Public clone — no GH_TOKEN required
    cmd = (
        "set -e; "
        "export DEBIAN_FRONTEND=noninteractive; "
        "apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null; "
        "git clone --depth 1 https://github.com/puppal1/rundrop-musubi-wan22-i2v.git /tmp/trainrepo; "
        "bash /tmp/trainrepo/boot.sh"
    )
    body = {
        "name": "Wan 2.2 CU13 Trainer",
        "public": True,
        "image": "runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404",
        "allowedCudaVersions": ["13.2", "13.3", "13.4"],
        "disk": 80,
        # updated: 2026-12-06T02:04:00-08:00 — Rundrop Deck :8675
        "ports": ["22/tcp", "8888/http", "6006/http", "8675/http"],
        "startSsh": True,
        "startJupyter": True,
        "env": {
            "HF_TOKEN": "{{ RUNPOD_SECRET_HF_TOKEN }}",
            "TRAIN_REPO": "https://github.com/puppal1/rundrop-musubi-wan22-i2v.git",
            "MUSUBI_REPO": "https://github.com/kohya-ss/musubi-tuner.git",
            "WORK_ROOT": "/workspace",
            "HF_HOME": "/workspace/hf-cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "GIT_NAME": "wan22-trainer",
            "GIT_EMAIL": "wan22-trainer@users.noreply.github.com",
        },
        "entrypoint": ["/bin/bash", "-lc"],
        "cmd": [cmd],
    }
    out = api("PATCH", f"/templates/{TID}", body)
    print("id", out.get("id") or TID)
    print("name", out.get("name"))
    print("public", out.get("public"))
    print("image", out.get("image"))
    print("deploy", f"https://console.runpod.io/deploy?template={TID}")
    print("explore", f"https://console.runpod.io/hub?template={TID}")


if __name__ == "__main__":
    main()
