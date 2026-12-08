"""Paths and process setup shared by every Day 2 module.

C: is nearly full on the build machine, so temp files, the Hugging Face cache and DuckDB spill files all
go to E:. Import this module before torch / sentence-transformers / duckdb.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
OUT = Path(os.environ.get("LP2_DATA", REPO / "data" / "day2"))   # LP2_DATA: run from a data bundle
EVENTS = OUT / "events"          # per-line parquet parts, one folder per system
TEMPLATES = OUT / "templates"    # one parquet per system: tpl id, template text, counts, severity, category
BINS = OUT / "bins"              # 5-minute aggregates
FEATURES = OUT / "features"
MODELS = REPO / "day2" / "models"   # trained models (LightGBM boosters, fold models, saved scores), committed
REPORTS = REPO / "day2" / "reports"   # small JSON results, committed
TMP = Path(os.environ.get("LP2_TMP", "E:/BOASH/.tmp"))

for _d in (OUT, EVENTS, TEMPLATES, BINS, FEATURES, MODELS, REPORTS, TMP):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:   # read-only data mount (the Docker image serves the dashboard from a read-only volume)
        pass

os.environ.setdefault("TMP", str(TMP))
os.environ.setdefault("TEMP", str(TMP))
os.environ.setdefault("HF_HOME", str(REPO / "data" / "cache" / "hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BIN_S = 300          # 5-minute bins
SYSTEMS = ("bgl", "thunderbird")


def duck(memory_gb: float = 3.0):
    """DuckDB connection with a memory cap and spill directory on E:."""
    import duckdb
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_gb}GB'")
    con.execute(f"SET temp_directory='{(TMP / 'duckdb').as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def events_glob(system: str) -> str:
    return (EVENTS / system / "*.parquet").as_posix()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_jsonable))
    tmp.replace(path)


def _jsonable(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(type(o))


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)
