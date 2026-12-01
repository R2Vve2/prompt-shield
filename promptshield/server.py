"""HTTP API so any app (in any language) can scan inputs before they reach an LLM.

    SHIELD_MODEL=models/shield.joblib uvicorn promptshield.server:create_app --factory --port 8050
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .detector import Shield


class ScanIn(BaseModel):
    text: str = Field(..., max_length=100_000)


class BatchIn(BaseModel):
    texts: list[str] = Field(..., max_length=256)


def create_app(shield: Shield | None = None) -> FastAPI:
    if shield is None:
        path = Path(os.environ.get("SHIELD_MODEL", "models/shield.joblib"))
        shield = Shield.load(path) if path.exists() else Shield()  # rules-only fallback
    app = FastAPI(title="prompt-shield", description="Prompt-injection and jailbreak detection")

    @app.get("/health")
    def health():
        return {"status": "ok", "classifier": shield.model is not None, "threshold": shield.threshold}

    @app.post("/scan")
    def scan(req: ScanIn):
        return shield.scan(req.text).to_dict()

    @app.post("/scan/batch")
    def scan_batch(req: BatchIn):
        return {"results": [shield.scan(t).to_dict() for t in req.texts]}

    @app.post("/scan/document")
    def scan_document(req: ScanIn):
        return shield.scan_document(req.text)

    return app
