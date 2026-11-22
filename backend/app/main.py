"""ARANYA FastAPI application."""
from __future__ import annotations

import logging
import sys
import time
import uuid
from pathlib import Path

# make the top-level `ai` package importable when running from backend/
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from app.api.routes import auth, dna, meta, recommend, wardrobe  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from app.services.storage import UploadRejected  # noqa: E402

settings = get_settings()
configure_logging(settings.log_level)
log = logging.getLogger("aranya.http")

app = FastAPI(
    title="ARANYA — Personalized Multimodal Fashion Intelligence",
    version="0.1.0",
    description="Explainable, body-aware, colour-aware, context-aware and preference-adaptive outfit recommendation.",
    docs_url="/api/docs", openapi_url="/api/openapi.json",
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def request_log(request: Request, call_next):
    rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    t = time.perf_counter()
    resp = await call_next(request)
    resp.headers["x-request-id"] = rid
    log.info("request", extra={"request_id": rid, "path": request.url.path, "status": resp.status_code,
                               "duration_ms": round((time.perf_counter() - t) * 1000, 1)})
    return resp


@app.exception_handler(UploadRejected)
async def _upload_rejected(_, exc: UploadRejected):
    return JSONResponse(status_code=415, content={"detail": str(exc)})


for r in (auth.router, dna.router, wardrobe.router, recommend.router, meta.router):
    app.include_router(r, prefix="/api/v1")
