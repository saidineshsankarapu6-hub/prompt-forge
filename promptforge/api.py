"""
FastAPI application.

Serves the generator at /api/generate and the web UI at /.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .engine import build_prompt
from .model import get_model
from .spec import (
    DEPTHS, FORMATS, INTENTS, LEVELS, TONES, PromptSpec, detect_intent,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(HERE, "web")

app = FastAPI(
    title="PromptForge",
    description="Turns a rough request into an engineered prompt.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_cache_static(request, call_next):
    """
    Stop the browser caching the UI.

    StaticFiles sends an ETag, and browsers will happily serve a stale copy from
    memory cache without revalidating - so an edited stylesheet appears to have
    changed nothing until a hard refresh. This is a local dev tool; always
    serving fresh assets is worth more than the caching.
    """
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".css", ".js", ".html")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

_THREADS = int(os.environ.get("PROMPTFORGE_THREADS", "0"))
_model = get_model(threads=_THREADS)

# On a deployed server there is no local checkpoint, so try the Hub once at
# start-up. Failure is fine: the engine still answers every request, which is
# what keeps the app usable while a model is still being trained.
if not _model.available:
    _model.fetch_from_hub()


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------

class GenerateRequest(BaseModel):
    request: str = Field(..., description="What the user wants from an AI")
    intent: str = "auto"
    level: str = "intermediate"
    depth: str = "balanced"
    fmt: str = "auto"
    tone: str = "neutral"
    audience: str = ""
    include: str = ""
    avoid: str = ""
    flags: List[str] = Field(default_factory=lambda: ["examples", "sources", "selfcheck"])
    engine: Optional[str] = Field(
        default="engine",
        description=(
            "Which generator to use. 'engine' is instant (~5ms). 'model' runs "
            "the fine-tuned network, which costs ~20s per prompt on CPU."
        ),
    )
    variants: int = Field(default=1, ge=1, le=3)


class GenerateResponse(BaseModel):
    prompt: str
    variants: List[str]
    source: str
    intent: str
    format: str
    words: int
    ms: int


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "model": _model.info(),
        "threads": _THREADS,
    }


@app.get("/api/options")
def options() -> dict:
    """Everything the UI needs to build its controls."""
    return {
        "intents": INTENTS,
        "levels": LEVELS,
        "depths": DEPTHS,
        "formats": FORMATS,
        "tones": TONES,
        "flags": list(PromptSpec.VALID_FLAGS),
    }


@app.get("/api/detect")
def detect(q: str = "") -> dict:
    return {"request": q, "intent": detect_intent(q)}


@app.post("/api/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    started = time.time()
    spec = PromptSpec(
        request=req.request,
        intent=req.intent,
        level=req.level,
        depth=req.depth,
        fmt=req.fmt,
        tone=req.tone,
        audience=req.audience,
        include=req.include,
        avoid=req.avoid,
        flags=req.flags,
    )

    if not spec.request:
        return GenerateResponse(
            prompt="", variants=[], source="none", intent=spec.intent,
            format=spec.resolved_format, words=0,
            ms=int((time.time() - started) * 1000),
        )

    outputs: List[str] = []
    source = "engine"

    if req.engine != "model":
        outputs = [build_prompt(spec) for _ in range(req.variants)]
    else:
        # First variant greedy for stability; extras sampled for diversity.
        text, source = _model.generate(spec, temperature=0.0)
        outputs.append(text)
        for _ in range(req.variants - 1):
            extra, _src = _model.generate(spec, temperature=0.9)
            outputs.append(extra)

    return GenerateResponse(
        prompt=outputs[0],
        variants=outputs,
        source=source,
        intent=spec.intent,
        format=spec.resolved_format,
        words=len(outputs[0].split()),
        ms=int((time.time() - started) * 1000),
    )


# ----------------------------------------------------------------------
# Static UI - mounted last so it does not shadow the API routes
# ----------------------------------------------------------------------

if os.path.isdir(WEB_DIR):
    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(os.path.join(WEB_DIR, "index.html"))

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
