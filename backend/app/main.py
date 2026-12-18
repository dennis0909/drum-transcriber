"""FastAPI entry point for Drum Transcriber Studio Web App."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.job_manager import job_manager
from app.api.jobs import router as jobs_router
from app.api.library import router as library_router
from app.api.songs import router as songs_router
from app.pipeline.orchestrator import PROJECT_ROOT

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        n = job_manager.recover()
        if n:
            logging.getLogger(__name__).info("Re-enqueued %d unfinished job(s) from the persisted queue", n)
    except Exception:
        logging.getLogger(__name__).exception("Job queue recovery failed")
    yield


app = FastAPI(
    title="Drum Transcriber Studio API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Local-Learning", "X-Score-Editions", "ETag", "X-Score-Version", "X-Export-Status"],
)

app.include_router(jobs_router, prefix="/api")
app.include_router(library_router, prefix="/api")
app.include_router(songs_router, prefix="/api")


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "mps": bool(torch.backends.mps.is_available()),
    }


if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API endpoint not found")
        cand = FRONTEND_DIST / full_path
        if full_path and cand.exists() and cand.is_file():
            return FileResponse(cand)
        return FileResponse(FRONTEND_DIST / "index.html")
