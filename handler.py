# created: 2026-12-06T09:30:00-08:00
# updated: 2026-12-06T09:30:00-08:00
"""Hub / Serverless smoke handler for wamuStudio.

Real Wan 2.2 training runs on a Pod via boot.sh + wamuStudio (:8675).
This handler exists so Runpod Hub can build/test the listing (200 OK).
"""
from __future__ import annotations

import runpod

PRODUCT = "wamuStudio"


def handler(event: dict) -> dict:
    # updated: 2026-12-06T09:30:00-08:00
    inp = event.get("input") or {}
    action = str(inp.get("action") or "ping")
    if action == "ping":
        return {
            "ok": True,
            "product": PRODUCT,
            "action": "ping",
            "hint": "Deploy as Pod for training; open Connect :8675 (token=JUPYTER_PASSWORD)",
        }
    return {"ok": True, "product": PRODUCT, "action": action, "echo": inp}


runpod.serverless.start({"handler": handler})
