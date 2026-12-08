"""LogPulse Day 2 dashboard server (read-only).

    cd day2 && ../.venv/Scripts/python.exe -m uvicorn app.server:app --port 8802

All routes are GET and read-only. Time parameters are epoch seconds (UTC). `asof` is the replay cursor; when it is
given, every answer uses only what had been observed before it.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app import store  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
@asynccontextmanager
async def _lifespan(_app):
    import threading
    threading.Thread(target=_warm_all, daemon=True).start()   # load tables and run the agents once, off the request path
    yield


app = FastAPI(title="LogPulse Day 2", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=_lifespan)


def _snap(t: int | None) -> int | None:
    return None if t is None else int(t) // store.BIN * store.BIN


def _guard(fn, *a, **k):
    try:
        out = fn(*a, **k)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    except FileNotFoundError as e:
        raise HTTPException(503, f"artifact not built yet: {Path(str(e.filename or e)).name}")
    if out is None:
        raise HTTPException(404, "not found in this context")
    return out




def _warm_all():
    store.warm()
    try:  # run the agent pipeline once per system so the first Agents view is fast
        from app.agents.base import Ctx
        from app.agents.pipeline import run_pipeline
        for s in store.SYSTEMS:
            _, m = store.replay(s, 120)
            c = m["cases"]["warned"]
            t = (max(c, key=lambda x: x["lead_min"])["onset"] - 160 * 60) // store.BIN * store.BIN if c else m["window"][0] + 86400
            run_pipeline(Ctx(system=s, asof=int(t)))
    except Exception:  # warming is best effort
        pass


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/meta")
def meta():
    return _guard(store.meta)


@app.get("/api/activity")
def activity(system: str, start: int, end: int, asof: int | None = None,
             series: str = "total,err", points: int = Query(900, ge=50, le=3000)):
    return _guard(store.activity, system, start, end, _snap(asof), series.split(","), points)


@app.get("/api/groups")
def groups(system: str, start: int, end: int, asof: int | None = None, limit: int = Query(40, ge=1, le=500),
           min_lines: int = 1):
    return _guard(store.group_list, system, start, end, _snap(asof), limit, min_lines)


@app.get("/api/group")
def group(system: str, start: int, end: int, key: str, asof: int | None = None):
    return _guard(store.group_detail, system, start, end, _snap(asof), key)


@app.get("/api/risk_series")
def risk_series(system: str, horizon: int, start: int, end: int, asof: int | None = None):
    return _guard(store.risk_series, system, horizon, start, end, _snap(asof))


@app.get("/api/risk_at")
def risk_at(system: str, horizon: int, t: int):
    return _guard(store.risk_at, system, horizon, int(t))


@app.get("/api/template_series")
def template_series(system: str, tpl: str, t: int, hours: int = Query(24, ge=2, le=72)):
    return _guard(store.template_series, system, tpl, int(t), hours)


@app.get("/api/line")
def line(system: str, line_no: int, mode: str = "replay"):
    return _guard(store.raw_line, system, line_no, mode == "retro")


@app.get("/api/actions")
def actions(system: str, horizon: int, asof: int):
    return _guard(store.actions, system, horizon, _snap(asof))


@app.get("/api/evidence_graph")
def evidence_graph(system: str, start: int, end: int, key: str, asof: int | None = None):
    return _guard(store.evidence_graph, system, start, end, _snap(asof), key)


@app.get("/api/risk_brief")
def risk_brief(system: str, t: int):
    return _guard(store.risk_brief, system, _snap(t))


@app.get("/api/service_health")
def service_health(system: str, asof: int):
    return _guard(store.service_health, system, _snap(asof))


@app.get("/api/agents")
def agents_catalog():
    from app.agents.pipeline import catalog
    return {"agents": catalog(), "pipeline": ["correlation", "prediction", "recommendation", "coordinator"],
            "framework": "LangGraph StateGraph"}


@app.get("/api/agents/run")
def agents_run(agent: str, system: str, asof: int, horizon: int = 120, start: int | None = None):
    """Run one standalone agent, or the whole pipeline (agent=pipeline), on [start, asof] (default: 6 h before asof)."""
    from app.agents.base import Ctx
    from app.agents.pipeline import run_agent, run_pipeline
    if system not in store.SYSTEMS:
        raise HTTPException(404, f"unknown system {system}")
    if horizon not in store.available_horizons(system):
        raise HTTPException(404, f"no forecast for horizon {horizon}")
    ctx = Ctx(system=system, asof=_snap(asof), horizon=horizon, start=_snap(start))
    return _guard(run_pipeline, ctx) if agent == "pipeline" else _guard(run_agent, agent, ctx)


@app.get("/api/anomaly_models")
def anomaly_models(system: str):
    return _guard(store.anomaly_models, system)


@app.get("/api/anomalies")
def anomalies(system: str, model: str, start: int, end: int, asof: int | None = None, horizon: int = 120):
    from app import skeptic   # Day 1 Skeptic: a verdict and its reasons on every detector region
    return _guard(skeptic.review, system, _guard(store.anomalies, system, model, start, end, _snap(asof), horizon), _snap(asof))


@app.get("/api/hadoop")
def hadoop():
    return _guard(store.hadoop)


@app.get("/api/evaluation")
def evaluation():
    return _guard(store.evaluation)


@app.get("/api/folds")
def folds(system: str, horizon: int = 120):
    """Train / validation / test windows of the rolling-origin folds (as used by the forecast replay)."""
    _, m = _guard(store.replay, system, horizon)
    return [{"fold": f["fold"], "train": f["train"], "val": f["val"], "test": f["test"]} for f in m["folds"]]


@app.get("/api/pr_curve")
def pr_curve(system: str, horizon: int, model: str):
    return _guard(store.pr_curve, system, horizon, model)


@app.exception_handler(Exception)
async def _err(request, exc):  # never leak a traceback page to the browser
    return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/node_watchlist")
def node_watchlist(system: str, asof: int, top: int = Query(10, ge=1, le=20)):
    """Nodes most likely to raise an alert in the next 24 h, ranked at the last full hour before asof (BGL)."""
    return _guard(store.node_watchlist, system, int(asof), top)


@app.get("/api/pattern_warnings")
def pattern_warnings(system: str, asof: int):
    """Error-then-alert pattern warnings active at asof: nodes where a kept error category appeared in the last 30 min (BGL)."""
    return _guard(store.pattern_warnings, system, int(asof))
