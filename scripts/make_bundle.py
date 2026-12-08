"""Copy only the data files the dashboard and agents read into one folder (about 260 MB), so the Docker image can
run on another machine without the full Day 2 data (raw logs, per-line events, training artefacts).

    ../.venv/Scripts/python.exe scripts/make_bundle.py E:/BOASH/logpulse_bundle
    LP_DATA=E:/BOASH/logpulse_bundle docker compose up --build

The bundle keeps the data/day2 layout: ui/, templates/, bins/*_tpl and *_stats, features/<system>_samples|semvec|
onsets. The trained models are in the repo (day2/models/) and baked into the Docker image.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lp2 import common as C  # noqa: E402

PATTERNS = [
    "ui/*",
    "templates/*.parquet",
    "templates/*_emb.npy",
    "bins/*_tpl.parquet",
    "bins/*_stats.parquet",
    "features/bgl_samples.parquet", "features/bgl_semvec.npz", "features/bgl_onsets.npy",
    "features/thunderbird_samples.parquet", "features/thunderbird_semvec.npz", "features/thunderbird_onsets.npy",
]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    dst = Path(sys.argv[1])
    total = 0
    for pat in PATTERNS:
        for f in sorted(C.OUT.glob(pat)):
            if not f.is_file():
                continue
            t = dst / f.relative_to(C.OUT)
            t.parent.mkdir(parents=True, exist_ok=True)
            if not t.exists() or t.stat().st_size != f.stat().st_size:
                shutil.copy2(f, t)
            total += f.stat().st_size
    print(f"bundle: {total / 1e6:,.0f} MB in {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
