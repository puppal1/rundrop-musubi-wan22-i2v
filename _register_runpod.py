# created: 2026-12-05T21:56:00-08:00
# updated: 2026-12-05T22:15:00-08:00
"""Register GH_TOKEN secret + Runpod Secure trainer template. Never prints secret values."""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request

API = "https://api.runpod.io/v2"


def api(method: str, path: str, body: dict | None = None) -> dict | None:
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
            if not raw:
                return {"status": resp.status}
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"{method} {path} -> {e.code}: {err[:2000]}") from e


def ensure_gh_secret() -> None:
    tok = subprocess.check_output(["gh", "auth", "token"], text=True).strip()
    if not tok:
        raise SystemExit("gh auth token empty")
    secrets = api("GET", "/account/secrets?limit=50")["secrets"]
    by_name = {s["name"]: s for s in secrets}
    if "GH_TOKEN" in by_name:
        sid = by_name["GH_TOKEN"]["id"]
        api(
            "PATCH",
            f"/account/secrets/{sid}",
            {
                "value": tok,
                "description": "GitHub for pod git/gh clones (puppal1)",
            },
        )
        print(f"GH_TOKEN updated id={sid}")
    else:
        out = api(
            "POST",
            "/account/secrets",
            {
                "name": "GH_TOKEN",
                "value": tok,
                "description": "GitHub for pod git/gh clones (puppal1)",
            },
        )
        print(f"GH_TOKEN created id={out.get('id')}")


def entrypoint_cmd() -> str:
    # updated: 2026-12-05T21:57:00-08:00 — gh auth + gh repo clone (OAuth-safe)
    return (
        "set -e; "
        "export DEBIAN_FRONTEND=noninteractive; "
        "apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null; "
        "if ! command -v gh >/dev/null 2>&1; then "
        "curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg "
        "| dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg status=none; "
        "chmod go+r /usr/share/keyrings/githubcli-archive-keyring.gpg; "
        "echo \"deb [arch=$(dpkg --print-architecture) "
        "signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] "
        "https://cli.github.com/packages stable main\" "
        "> /etc/apt/sources.list.d/github-cli.list; "
        "apt-get update -qq && apt-get install -y -qq gh >/dev/null; fi; "
        "if [ -z \"$GH_TOKEN\" ]; then echo 'GH_TOKEN missing'; exit 1; fi; "
        "printf '%s\\n' \"$GH_TOKEN\" | gh auth login --with-token; "
        "gh auth setup-git; "
        "gh repo clone puppal1/rundrop-musubi-wan22-i2v /tmp/trainrepo; "
        "bash /tmp/trainrepo/boot.sh"
    )


def create_template() -> None:
    tpl = {
        # updated: 2026-12-06T02:04:00-08:00 — Rundrop Deck :8675
        "name": "Wan 2.2 Trainer + Rundrop Deck",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "disk": 80,
        "ports": ["22/tcp", "8888/http", "6006/http", "8675/http"],
        "startSsh": True,
        "startJupyter": True,
        "public": False,
        "serverless": False,
        "allowedCudaVersions": ["12.4", "12.8", "13.0", "13.2"],
        "category": "NVIDIA",
        "env": {
            # updated: 2026-12-05T22:19:00-08:00 — /workspace defaults; no forced /mnt
            "HF_TOKEN": "{{ RUNPOD_SECRET_HF_TOKEN }}",
            "GH_TOKEN": "{{ RUNPOD_SECRET_GH_TOKEN }}",
            "TRAIN_REPO": "https://github.com/puppal1/rundrop-musubi-wan22-i2v.git",
            "MUSUBI_REPO": "https://github.com/kohya-ss/musubi-tuner.git",
            "GIT_NAME": "puppal1",
            "GIT_EMAIL": "prish.uppal@gmail.com",
            "WORK_ROOT": "/workspace",
            "HF_HOME": "/workspace/hf-cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            # updated: 2026-12-05T22:20:00-08:00 — no REQUIRE_GLOBAL_MNT in template env
            "MIN_VRAM_GB": "60",
        },
        "entrypoint": ["/bin/bash", "-lc"],
        "cmd": [entrypoint_cmd()],
    }
    # updated: 2026-12-06T02:04:00-08:00 — match known id / legacy names
    known_ids = {"oebsqy9sjw"}
    known_names = {
        "rundrop-musubi-wan22-i2v",
        "Wan 2.2 Trainer + Rundrop Deck",
        "Wan 2.2 Trainer Secure (>=60GB)",
    }
    listed = api("GET", "/templates?limit=100").get("templates") or []
    for t in listed:
        tid = t.get("id")
        if tid in known_ids or t.get("name") in known_names:
            api(
                "PATCH",
                f"/templates/{tid}",
                {
                    "name": tpl["name"],
                    "ports": tpl["ports"],
                    "entrypoint": tpl["entrypoint"],
                    "cmd": tpl["cmd"],
                    "env": tpl["env"],
                    "allowedCudaVersions": tpl["allowedCudaVersions"],
                },
            )
            print(f"TEMPLATE_UPDATED id={tid} name={tpl['name']} ports={tpl['ports']}")
            return
    out = api("POST", "/templates", tpl)
    print(
        "TEMPLATE",
        out.get("id"),
        out.get("name"),
        out.get("image"),
        "disk",
        out.get("disk"),
    )


def main() -> None:
    if not os.environ.get("RUNPOD_API_KEY"):
        raise SystemExit("RUNPOD_API_KEY unset")
    ensure_gh_secret()
    create_template()


if __name__ == "__main__":
    main()
