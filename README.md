# LogPulse Day 2: incident prediction, correlation, root cause

Fresh pipeline, separate from the Day 1 code in `src/logpulse`. Read in this order:
1. `docs/FINDINGS.md`: what we found, what we can claim, the 5-minute story, charts.
2. `docs/STUDY_NOTES.md`: how everything works (data, features, models, training, metrics).
3. `docs/RESULTS.md`: every measured number (generated).
`STATUS.md` is the overnight build log.

**Dashboard and agents** (`docs/DASHBOARD.md`).
- **Home:** one plot of the logs with the anomalies of a chosen model (detectors D0–D6, forecast alarms, or correlated groups). Click an anomaly or drag a region to open an agent on it.
- **Agents:** the **Correlation**, **Prediction** and **Recommendation** agents, standalone or chained as a LangGraph pipeline, each with its evidence and tool trace.
- **Evaluation:** the saved evaluation results.

Run `../.venv/Scripts/python.exe -m uvicorn app.server:app --port 8802` from `day2/` and open http://127.0.0.1:8802. A fresh clone runs it as is: the trained models are in `models/` and the dashboard data in `bundle/` (246 MB, used automatically when `../data/day2` is absent). Docker: `docker compose up --build` (`docs/DEPLOY.md`).

The natural-language Advisor is the next build.

Precompute for the UI: `bash scripts/ui_chain.sh`, then `$PY -m lp2.uidata activity bgl thunderbird` and `$PY -m lp2.uidata detectors bgl thunderbird`.

Serving for tomorrow's agents: `lp2/serve.py` (`risk(system, at, horizon)`), `lp2/tools.py` (read-only tools),
`reports/replay_*.json` (risk over the test period), `reports/demo_cases.json` (warned / missed / false alarm),
`reports/incidents_*.json` (correlated incident timelines), `reports/rootcause_hadoop.json`.

## Run everything (from `day2/`, Windows, Git Bash)
```bash
export TMP=E:/BOASH/.tmp TEMP=E:/BOASH/.tmp PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
PY=../.venv/Scripts/python.exe
$PY -m lp2.ingest bgl                     # 4.7 M lines, ~30 s
$PY -m lp2.ingest thunderbird             # 211 M lines streamed from the .tar.gz, ~35 min
$PY -m lp2.semantic bgl thunderbird       # MiniLM embeddings + categories (GPU, ~1 min)
$PY -m lp2.bins bgl thunderbird           # 5-minute aggregates (DuckDB)
$PY -m lp2.features bgl thunderbird       # samples, U/S/P features, targets, splits
$PY -m lp2.experiments rolling bgl thunderbird --horizons 30 60 120 360   # main benchmark (LightGBM etc.)
$PY -m lp2.neural bgl thunderbird         # GRU + cross-attention, rolling (GPU)
$PY -m lp2.experiments cross bgl thunderbird --horizons 30 60 120 360     # train BGL, test Thunderbird
$PY -m lp2.experiments cross thunderbird bgl --horizons 30 60 120 360
$PY -m lp2.experiments l3 bgl --horizons 120                              # unseen templates
$PY -m lp2.correlate bgl; $PY -m lp2.correlate thunderbird --last-days 48
$PY -m lp2.rootcause                      # Hadoop root cause (55 applications)
$PY -m lp2.experiments rolling_ens bgl thunderbird --horizons 30 60 120  # all models + neural + ensembles, one run
$PY -m lp2.experiments rolling_aux thunderbird bgl --horizons 60 120 360  # pooled training (target + other system)
$PY -m lp2.significance bgl thunderbird; $PY -m lp2.significance bgl thunderbird --tag _ens
$PY -m lp2.neural bgl thunderbird --seeds 2 3 --tag _neural_s23         # seed stability
$PY -m lp2.detect                         # anomaly detection per 5-minute bin
$PY -m lp2.serve train                    # final deployable models (+ BGL->Thunderbird transfer)
$PY -m lp2.replay; $PY -m lp2.bytype; $PY -m lp2.demo_cases; $PY -m lp2.charts
$PY -m lp2.report                         # docs/RESULTS.md
$PY -m pytest tests -p no:cacheprovider --basetemp=E:/BOASH/.tmp/pytest
```

Large outputs go to `data/day2/` (git-ignored); small JSON results to `day2/reports/`; trained LightGBM boosters
to `data/day2/models/`.
