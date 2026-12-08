# LogPulse

LogPulse replays a supercomputer's system logs as if they were live, and explains what it sees. At any replay
moment, detectors flag unusual 5-minute bins and a Skeptic removes the ordinary spikes. Three agents then run in
order as one LangGraph graph: Correlation (what happened and its likely cause), Prediction (will a new incident
start soon) and Recommendation (what to check or do). An Advisor answers plain-language questions about that
moment, and a checker verifies every claim before it is shown.

**Scope for this review: BGL (Blue Gene/L) only.** Thunderbird data is in the bundle and its views work, but
nothing new was built or evaluated for it. The dataset menu also lists Hadoop, which shows only a saved root-cause
evaluation (`docs/RESULTS.md`, section 3). HDFS and OpenStack are not included.

**Full report:** [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) brings every part, route, artifact and reviewer
question together in one document, with a map of every file in the repo.

Three rules hold everywhere:
- **Replay never sees the future.** Every view, agent and answer uses only what was logged before the replay time `asof`.
- **Labels are for scoring only.** The benchmark alert labels are never a model input; they are used only to measure.
- **Numbers come from files.** Every number on the dashboard and in the docs is read from `reports/*.json` or the data bundle, never typed in.

## Quick start (Linux)

Needs Python 3.12 (the version the `Dockerfile` uses). From the repo root:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements-serve.txt
LP2_DATA=$PWD/bundle python -m uvicorn app.server:app --port 8802
```

Open http://127.0.0.1:8802. The dashboard opens on Thunderbird: pick **BGL** in the Dataset menu, or use the
[demo links](#demo). The first page needs about 5 s after start-up while the server loads its tables and runs the
agents once (`docs/DEPLOY.md`). `/api/health` answers once the server is up, and `/api/docs` lists every route.
All routes are GET and read-only. No language-model key is needed ([details](#language-model-optional)).

What you see:
- **Overview (Home):** log volume per 5 minutes with the anomalies of the chosen detector shaded; each anomaly carries its Skeptic verdict.
- **Agents:** Correlation, Prediction and Recommendation tabs for the replay moment, each with "How the agent worked" (every tool call), plus the agent catalog.
- **Evaluation:** the saved results (prediction, detection, correlation, transfer, root cause).
- **Advisor:** a chat drawer on every page.

### Docker

```bash
docker compose up --build        # then open http://localhost:8802
```

The image holds the code, `reports/`, `playbook/` and the trained models (`models/`, 50 MB). `bundle/` is mounted
read-only at `/app/data/day2`, so the image stays small (`docker-compose.yml`). To mount the full pipeline output
instead: `LP_DATA=../data/day2 docker compose up --build`. The container runs as a non-root user, holds no
secrets, and reports healthy once `/api/health` answers. Details: [docs/DEPLOY.md](docs/DEPLOY.md).

## The data bundle

`bundle/` holds every table the dashboard and the agents read: about 250 MB, committed with the repo
(`docs/DEPLOY.md`). It keeps the layout of the full pipeline output:

| Folder | What is in it |
|---|---|
| `bundle/ui/` | forecast replay tables per horizon, activity per bin, detector scores, log streams, raw-line index; for BGL also the node watchlist and pattern-warning triggers |
| `bundle/templates/` | message templates per system, and the BGL template embeddings (`bgl_emb.npy`) |
| `bundle/bins/` | 5-minute counts per template (`*_tpl`) and per-bin statistics (`*_stats`) |
| `bundle/features/` | feature rows, semantic vectors and incident onsets per system, used to explain forecasts |

`LP2_DATA` tells the code where the data is (`lp2/common.py`). Without it, the code uses `../data/day2` when the
full pipeline output sits next to the repo, else `bundle/`; setting it makes the choice explicit.

`scripts/make_bundle.py` made the bundle by copying only the files the dashboard reads out of the full data
(`python scripts/make_bundle.py bundle`). The full data comes from the raw BGL log (`../data/raw/bgl/BGL.log`, not
in the repo) through the `lp2` modules: `ingest`, `semantic`, `bins`, `features`, `detect`, then `uidata` for the
dashboard tables. Those steps need libraries that `requirements-serve.txt` leaves out (duckdb, torch,
sentence-transformers). Running the dashboard does not.

## The agents

`GET /api/agents` lists all six agents with their role and tools; the Agents page shows them as a catalog.

| Agent | What it does | Main code | Doc |
|---|---|---|---|
| Detector | Scores every 5-minute bin with seven label-free detectors (D0–D6) and turns runs of flagged bins into anomaly regions | `lp2/detect.py`, `app/store.py` (`anomalies`) | [DAY1](docs/DAY1.md) |
| Skeptic | Gives each region a verdict (confirmed, downgraded, rejected) from four checks: persistence, agreement, daily rhythm, noise | `app/skeptic.py` | [DAY1](docs/DAY1.md) |
| Correlation | Investigates the errors before the replay time, groups them into incidents and names a likely root cause with evidence for and against; a rule controller or a language-model controller picks each step | `app/agents/investigation/` | [explain/correlation](docs/explain/correlation.md) |
| Prediction | System forecast from 30 min to 6 h as High / Medium / Low with measured confidence, plus a node watchlist and pattern warnings (both experimental) | `app/agents/prediction.py`, `app/store.py`, `lp2/noderisk.py`, `lp2/patterns.py` | [explain/prediction](docs/explain/prediction.md), [PREDICTION](docs/PREDICTION.md) |
| Recommendation | Action cards whose steps come only from a matched playbook entry; state-changing steps are tagged "needs approval", and nothing is ever executed | `app/agents/recommendation.py`, `app/recommend/`, `playbook/playbook.yaml` | [explain/recommendation](docs/explain/recommendation.md) |
| Advisor | Answers questions from a case file of evidence items with stable IDs; every sentence cites them and a checker verifies each claim | `app/advisor/` | [explain/advisor](docs/explain/advisor.md), [ADVISOR_ARCHITECTURE](docs/ADVISOR_ARCHITECTURE.md) |

Correlation, Prediction and Recommendation run as one LangGraph pipeline (`app/agents/pipeline.py`); a coordinator
node writes the end-to-end brief. Each agent can also run alone (`/api/agents/run`).

## How the pieces fit

From a raw log line to an answer (details and counts in [docs/DAY1.md](docs/DAY1.md) and
[docs/ADVISOR_ARCHITECTURE.md](docs/ADVISOR_ARCHITECTURE.md)):

1. **Read** (`lp2/ingest.py`, `lp2/textnorm.py`). Each line is split into time, node and message; the benchmark label is set aside. The message becomes a *template*: every token that contains a digit becomes `<*>`.
2. **Understand** (`lp2/semantic.py`). Each template gets one of 16 categories (keyword rules first, else the nearest MiniLM embedding) and a severity.
3. **Count** (`lp2/bins.py`, `lp2/features.py`). Lines per template and node in 5-minute bins, then 60 statistics per bin plus its mean embeddings.
4. **Detect** (`lp2/detect.py`). Detectors D0–D6 score every bin; a run of flagged bins is one anomaly region.
5. **Check** (`app/skeptic.py`). The Skeptic's four checks give each region its verdict.
6. **Agents** (`app/agents/pipeline.py`). Correlation → Prediction → Recommendation → coordinator, at the replay time.
7. **Advisor** (`app/advisor/`). Builds the case file from all of the above, answers the question, checks the answer.
8. **Show** (`app/server.py`, `app/static/`). FastAPI serves read-only JSON; the browser draws the pages and the Advisor drawer.

The two LangGraph graphs below are exported by LangGraph itself from the compiled code
(`python scripts/export_graphs.py`) and copied from [docs/graphs.md](docs/graphs.md).

**Batch pipeline** (`app/agents/pipeline.py`): run once per replay moment; each agent's result is passed to the
next, and the coordinator writes the brief.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	correlation(correlation)
	prediction(prediction)
	recommendation(recommendation)
	coordinator(coordinator)
	__end__([<p>__end__</p>]):::last
	__start__ --> correlation;
	correlation --> prediction;
	prediction --> recommendation;
	recommendation --> coordinator;
	coordinator --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

**Advisor** (`app/advisor/graph.py`): run once per question. A failed model answer is composed again once; after
that, or when the rules wrote it, the fallback keeps the template sentences that pass the checker.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	route(route)
	gather(gather)
	retrieve(retrieve)
	compose(compose)
	verify(verify)
	fallback(fallback)
	__end__([<p>__end__</p>]):::last
	__start__ --> route;
	compose --> verify;
	gather --> retrieve;
	retrieve --> compose;
	route --> gather;
	verify -. &nbsp;done&nbsp; .-> __end__;
	verify -.-> compose;
	verify -.-> fallback;
	fallback --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

The Correlation Agent's investigation is a third LangGraph graph (intake, investigator, tools, ranking, evidence);
its steps are described in [docs/explain/correlation.md](docs/explain/correlation.md).

## Key results (BGL)

| What | Result | Source |
|---|---|---|
| Default detector D6, test period | Average precision 0.857 against a base rate of 6.9%; the error-ratio rule D0 reaches 0.511 | `reports/detect_bgl.json` |
| Skeptic: share of flagged bins that hold an alert | 74.4% before, 90.8% after (confirmed + downgraded kept) | `reports/day1_skeptic_bgl.json` |
| Skeptic: regions kept | 108 before, 44 after (14 confirmed, 30 downgraded, 64 rejected) | `reports/day1_skeptic_bgl.json` |
| Skeptic: incidents caught | 64 of 69 before, 37 of 69 after | `reports/day1_skeptic_bgl.json` |
| System forecast, 2 h | Average precision 0.103 against a base rate of 0.074 | `reports/pred_rolling_bgl.json` |
| System forecast, 2 h, at 1 false alarm/day | 22 of 117 incidents warned, 0.788 false alarms/day | `reports/pred_rolling_bgl.json` |
| Forecast tiers, 2 h | Followed by an incident: High 11.57%, Medium 11.76%, all moments 7.43% | `docs/PREDICTION.md` (`store.tier_stats` on `bundle/ui/bgl_replay_H120.parquet`) |
| Node watchlist, validation | 6.7% of the top 10 nodes alerted within 24 h, against 2.1% for a random node | `reports/noderisk_bgl.json` |
| Pattern warnings | 2 of 24 pairs kept; on test, 48 of 49 and 48 of 48 were followed by the alert | `reports/patterns_bgl.json` |
| Correlation root cause | No accuracy: BGL has no root-cause labels. Hand-check of 5 incidents (drafts): three plausible (one only weakly), one doubtful, one about a different incident | `docs/explain/correlation.md`, `reports/correlation_handcheck.json` |
| Recommendation cards | 277 cards over 80 replay moments: 272 matched on category and component, 5 on category alone, none fell back. Agreement with a person: not measured yet | `docs/explain/recommendation.md` |
| Advisor, 24 questions at 4 moments | Routing accuracy 0.875 (rules) and 0.958 (model); claims backed 97 of 97 and 109 of 109; 0 answers cite anything after `asof` | `reports/advisor_eval.json` |

The detector and Skeptic rows use the detector test period (2,121 bins, 69 incidents); the forecast rows use the
pooled rolling test (117 incidents over 106.6 days). Limits, in the docs' own words:
- **Forecast:** "Weak on BGL. Average precision is only a little above the base rate at every horizon." "No better than a simple baseline on recall": counting new message types (`B2_novelty`) reaches recall 0.222 at 2 h against the model's 0.188 (`docs/PREDICTION.md`, `reports/significance_bgl.json`). "Tiers barely separate."
- **Skeptic:** keeping confirmed + downgraded raises the alert share of flagged bins and lowers incidents caught from 64 to 37 of 69 (`docs/DAY1.md`).
- **Node watchlist:** the test period holds two large alert waves that flatter the test numbers; "Validation is the fair yardstick" (`docs/explain/prediction.md`).
- **Pattern warnings:** they "confirm a failure as it happens rather than giving notice" (`docs/explain/prediction.md`).
- **Root cause:** "association in time and place, not proven cause"; its confidence thresholds are "rule of thumb, not calibrated" (`docs/explain/correlation.md`).
- **Playbook:** "The playbook has not been reviewed. Every entry says `reviewed: false`." (`docs/explain/recommendation.md`)
- **Advisor:** "The checker checks tokens, not meaning." (`docs/explain/advisor.md`)
- **Data:** the logs carry no CPU, memory, latency or version readings, and the Advisor says so (`docs/ADVISOR_ARCHITECTURE.md`).

## Demo

The five-minute route, with what to click and what to say, is [docs/DEMO.md](docs/DEMO.md); it ends with the
Advisor. Two direct links on BGL (server running on port 8802):

- **Overview, the APPSEV incident of 2005-11-25** (onset 09:47 UTC, `docs/DEMO.md`):
  http://127.0.0.1:8802/#/overview?sys=bgl&t=1132915800&from=1132872600&to=1132926600.
  Click a shaded anomaly to see its Skeptic verdict and the four notes behind it.
- **Agents, Correlation tab, before that incident** (07:05 UTC, 2 h 40 min before the onset, `docs/COVERAGE.md`):
  http://127.0.0.1:8802/#/agents?sys=bgl&t=1132902300&tab=correlation.
  Then open the Prediction and Recommendation tabs for the same moment.

Before a demo, open each moment once so the Advisor's case file is built (about 3 s the first time, `docs/DEMO.md`).
`python -m app.advisor.precompute` stores checked Advisor answers for the DEMO.md moments, so the demo does not wait
on the model. `python scripts/ui_smoke.py --url http://127.0.0.1:8802` walks the route in Chrome and fails on any
error (needs Playwright, which is not in `requirements-serve.txt`).

## Language model (optional)

Every feature works without a language model. With no key, the Correlation Agent's rule controller picks each step
and the Advisor's templates write the answers; every result records which path answered.

| Setting | Effect |
|---|---|
| `GROQ_API_KEY` | Use Groq. Wins when both keys are set. |
| `GEMINI_API_KEY` | Use Gemini when no Groq key is set. |
| `LLM_MODEL` | Optional model name (Groq default: `openai/gpt-oss-120b`). |
| `LLM_MAX_CALLS` | Optional call cap per server start (default 200). |

Set them in the shell, or in a `.env` file at the repo root. `.env` is git-ignored, and the key is never printed
or logged. `app/llm.py` is the only code that calls a model.

- **Correlation Agent:** the model chooses the tools, how far back to look and when to stop. It never writes the report, an invalid decision is replaced by the rule controller's, and the trace marks each step `groq` or `rule` (`docs/explain/correlation.md`).
- **Advisor:** the model routes questions that no keyword rule matched and writes the answer from the evidence package only. The same checker decides whether it is shown, and a failed answer falls back to the template. The panel marks each answer "by rules" or "by model" (`docs/explain/advisor.md`).
- Prediction and Recommendation never call a model.

## Tests

```bash
pip install pytest httpx duckdb
LP2_DATA=$PWD/bundle python -m pytest tests
```

They cover the replay rule (nothing after `asof`), labels never used as inputs, the detectors and the Skeptic, the
agents and the pipeline end to end, the Correlation investigation, the node watchlist and pattern warnings, the
playbook and cards, the Advisor's checker and routes, and the language-model client with fake providers.
`tests/test_models_splits.py` is skipped when torch is not installed. `tests/conftest.py` removes both keys, so no
test calls a provider.

## Repository layout

| Folder | What it holds |
|---|---|
| `app/` | FastAPI server (`server.py`), data access (`store.py`), Skeptic (`skeptic.py`), language-model client (`llm.py`), browser UI (`static/`) |
| `app/agents/` | the LangGraph pipeline, the Prediction and Recommendation agents, the Correlation investigation (`investigation/`) and its fallback (`correlation.py`); `correlation_langgraph/` is alternative reference code the app does not import |
| `app/advisor/` | the Advisor: graph, case file, routing, retrieval, templates, model path, checker, evaluation |
| `app/recommend/` | recommendation cards, playbook matching, first warning |
| `lp2/` | offline pipeline and shared code: ingest, templates, bins, features, detectors, forecast models, evaluation, node watchlist, patterns, dashboard tables |
| `playbook/` | `playbook.yaml`, its embeddings, and `validation.csv` (20 cases waiting for the team's answers) |
| `bundle/` | the data tables the dashboard reads ([above](#the-data-bundle)) |
| `models/` | trained models (fold models, final models, detector scores); see [models/README.md](models/README.md) |
| `reports/` | every measured result as JSON; the docs and the Evaluation page read these |
| `scripts/` | bundle and playbook builders, graph export, browser smoke test, snapshot checks |
| `tests/` | the pytest suite |
| `docs/` | the documentation below; `docs/img/` holds charts made by `python -m lp2.charts` |

## Documentation

| Doc | What it covers |
|---|---|
| [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) | The full report: every part, the dashboard and its routes, data and artifacts, a code map, limits and reviewer questions |
| [docs/DAY1.md](docs/DAY1.md) | From a raw line to a checked anomaly: parsing, detectors D0–D6, the Skeptic, before/after numbers (generated by `python -m app.day1_doc`) |
| [docs/DEMO.md](docs/DEMO.md) | The five-minute BGL demo route, ending with the Advisor |
| [docs/DASHBOARD.md](docs/DASHBOARD.md) | The dashboard pages, the honesty rules and their tests (written before the Advisor; its run commands are for Windows) |
| [docs/DEPLOY.md](docs/DEPLOY.md) | Docker, the data the server reads, the bundle |
| [docs/PREDICTION.md](docs/PREDICTION.md) | Forecast, risk patterns and tiers mapped to code, with BGL numbers and known weaknesses |
| [docs/explain/correlation.md](docs/explain/correlation.md) | Correlation Agent: flow, inputs, numbers, limits, reviewer questions |
| [docs/explain/prediction.md](docs/explain/prediction.md) | Prediction Agent: system forecast, node watchlist, pattern warnings |
| [docs/explain/recommendation.md](docs/explain/recommendation.md) | Recommendation Agent: playbook, matcher, cards |
| [docs/explain/advisor.md](docs/explain/advisor.md) | Advisor Agent: flow, evaluation, limits, reviewer questions |
| [docs/ADVISOR_ARCHITECTURE.md](docs/ADVISOR_ARCHITECTURE.md) | The whole system from log line to Advisor answer, tools and why, code locations |
| [docs/graphs.md](docs/graphs.md) | The two LangGraph drawings (generated by `python scripts/export_graphs.py`) |
| [docs/RESULTS.md](docs/RESULTS.md) | Every measured number (generated by `python -m lp2.report`); also holds earlier Thunderbird and Hadoop results |
| [docs/COVERAGE.md](docs/COVERAGE.md) | The brief's checklist checked against the dashboard before integration; some gaps listed there are closed since |
| [models/README.md](models/README.md) | What each trained model file is and which command wrote it |
