# Running LogPulse Day 2 in Docker

The image holds the code (dashboard, agents, report JSONs) and the trained models (`models/`, 50 MB). The dashboard's data tables are committed in this repo as `bundle/` (about 250 MB) and mounted read-only at run time, so the image stays small and the tables can be updated without a rebuild.

## Run

From a clone of this repo (the data bundle comes with it):

```bash
docker compose up --build
# open http://localhost:8802
```

Without Docker, from the repo folder:

```bash
pip install -r requirements-serve.txt
python -m uvicorn app.server:app --port 8802
```

The code uses `../data/day2` when the full Day 2 data is next to the repo. Otherwise it uses `bundle/`. `LP2_DATA` (or `LP_DATA` for compose) points it at any other copy.

To rebuild the bundle after the data changes, run `python scripts/make_bundle.py bundle`.

The first page needs about 5 s after start-up while the server loads its tables and runs the agent pipeline once. The container reports healthy once `/api/health` answers.

## What is inside

- `python:3.12-slim`, plus `libgomp1` (needed by LightGBM).
- The libraries in `requirements-serve.txt`, pinned to the versions that wrote the saved models (scikit-learn and LightGBM objects are pickled).
- `app/` (FastAPI server, static UI, agents), `lp2/` (shared code), `reports/` (evaluation JSONs read by the Evaluation page), and `models/` (trained models: fold models for explanations, saved scores for PR curves).
- The container runs as a non-root user, on port 8802.
- It has no secrets. The Advisor (next build) will read `GEMINI_API_KEY` from the environment at run time: `docker compose run -e GEMINI_API_KEY ...`. The key is never written into the image.

## Data the server reads

| Path under `data/day2` | Size | Used for |
|---|---|---|
| `ui/` | 95 MB | activity, streams, replay, detector scores, raw lines |
| `templates/*.parquet` | 35 MB | message templates |
| `bins/*_tpl.parquet`, `bins/*_stats.parquet` | 26 MB | evidence and service health |
| `features/<system>_samples/semvec/onsets` | 130 MB | feature rows for explanations |

`bundle/` holds exactly these files (246 MB, made by `scripts/make_bundle.py`). The trained models come with the repo in `models/`. On this machine, a server started with `LP2_DATA=<bundle>` answered every route, including the full agent pipeline, from the bundle alone.

## Status on the build machine

The image was not built on this machine. Docker Desktop keeps its disk image (`docker_data.vhdx`, 10.7 GB) on C:, which has about 4 GB free, and the engine did not respond. To build here, move the disk image to E: first:

1. Open Docker Desktop.
2. Go to Settings, then Resources, then Advanced.
3. Change "Disk image location" to `E:\Docker`.
4. Apply and restart.
5. Run `docker compose up --build` in `day2`.
