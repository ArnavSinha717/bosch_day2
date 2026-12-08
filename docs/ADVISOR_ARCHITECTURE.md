# How LogPulse and its Advisor work: architecture, workflow and tools

This document explains the whole path from a raw log line to an Advisor answer. It covers each layer, how the
Advisor plugs into the work of the other builds, what one question does end to end, and every tool used, with the
reason it was chosen. Scope: BGL (Blue Gene/L) logs. Thunderbird runs through the same dashboard, but the Advisor
answers for BGL only.

## 1. In one paragraph

LogPulse replays a supercomputer's logs as if they were live. At any replay moment (`asof`), detectors flag unusual
5-minute bins, and a Skeptic removes the ordinary spikes. Three agents then run in order, as one LangGraph graph:
Correlation (what happened and the likely cause), Prediction (will a new incident start soon) and Recommendation
(what to check or do). The **Advisor** sits on top. It collects everything those agents produced at that moment
into a **case file** of evidence items with stable IDs, and answers plain-language questions about it. Every
sentence cites the IDs it rests on, and a plain-code **checker** verifies each answer before it is shown. A
language model (Groq) may write the answer, but it is optional: without a key, templates write it, and the same
checker applies.

## 2. The big picture

```
 raw BGL log lines
      │  lp2/ingest.py, textnorm.py      label set aside, message -> template (digits -> <*>), severity
      ▼
 templates + 16 event types              lp2/semantic.py: keyword rules, else nearest MiniLM embedding
      │  lp2/bins.py, features.py        counts per 5-minute bin, 60 statistics + mean embeddings per bin
      ▼
 detectors D0–D6  ──►  Skeptic           app/skeptic.py: persistence, agreement, daily rhythm, noise
      │                                  -> confirmed / downgraded / rejected
      ▼
 precomputed tables (bundle/)            read by app/store.py, always cut at the replay time
      │
      ▼
 FastAPI server (app/server.py, GET only)
      │
      ├── batch pipeline (LangGraph, app/agents/pipeline.py)
      │      START → correlation → prediction → recommendation → coordinator → END
      │
      └── Advisor (LangGraph, app/advisor/graph.py)
             case file (casefile.py) ← pipeline result + anomalies/Skeptic + service health
             START → route → gather → retrieve → compose → verify → END
                                                   ▲          │ failed model answer: once more
                                                   └──────────┘ then the template fallback
      ▼
 browser (app/static: index.html, app.js, js/*.js, ECharts)
      Overview · Agents (Correlation / Prediction / Recommendation tabs) · Evaluation · Advisor drawer
```

The two graph drawings that LangGraph itself exports are in `docs/graphs.md` (`python scripts/export_graphs.py`).

## 3. The replay rule: nothing from the future

Everything is computed **as known at `asof`**. The store cuts every table at the replay time, the Skeptic's tables
are cut with `Tables.until(asof)`, and the agents receive a `Ctx(system, asof, horizon, lookback_h=6, start)`. The
Advisor adds three checks of its own:

- every evidence item carries a `time`, and the checker fails an answer that cites an item dated after `asof`;
- a past incident's passage is retrievable only once that incident **ended before** `asof` (`index.visible`);
- "has this happened before?" counts only incidents that ended before the current one began.

Benchmark labels are never an input. They are used only in the evaluation reports.

## 4. The layers the Advisor stands on (other builds)

| Layer | Build | Files | What the Advisor takes from it |
|---|---|---|---|
| Detectors and Skeptic | Day 1, Build 0 | `app/store.py` (`anomalies`, `anomaly_models`), `app/skeptic.py` (`review`, `tables`, `rhythm_thresholds`) | Anomalies A1..An with verdicts and notes. The daily-rhythm calculation behind the `compare_to_normal` tool. |
| Correlation Agent (investigation) | Build 1 | `app/agents/investigation/` (graph, controller, `llm_controller`, ranking, report) | Incidents I1.. (main first), root cause RC, evidence for and against E1.., limitations LIM1... |
| Prediction Agent | Build 2 | `app/agents/prediction.py` | Forecasts R30/R60/R120/R360 with tier, probability, measured confidence, patterns, drivers; time to incident TTI; node watchlist NW, N1..N5. |
| Recommendation Agent | Build 3 | `app/agents/recommendation.py`, `app/recommend/` (card, match, first_warning), `playbook/playbook.yaml` | Cards C1.. with ordered steps, approval tags, priority, playbook entry. |
| Shared language-model client | Build 1 | `app/llm.py` | `available()`, `complete()`, `LLMUnavailable`: the only way any part of LogPulse calls a model. |
| Batch pipeline | Integration | `app/agents/pipeline.py` (`run_pipeline`, `catalog`) | One call returns every agent's result for a `Ctx`. |
| Data access | Integration | `app/store.py` | `service_health`, `window`, `streams`, `raw_line`, `available_horizons`. |

The Advisor **re-implements no agent**. `casefile.py` only renames what the agents returned into evidence items.
If an agent changes its wording, the Advisor's answers follow; if an agent returns nothing (no incident, no card,
no forecast), the case file holds an item that says so, and the templates handle it.

## 5. The Advisor in depth

### 5.1 Files

| File | Role |
|---|---|
| `app/advisor/__init__.py` | Name, role and tools for the agents catalog (`catalog_entry`). |
| `casefile.py` | `case_file(system, asof, horizon, start)`: the evidence items for one moment, cached (32 moments). |
| `evidence.py` | The item shape (`make_item`), the common High/Medium/Low confidence scale, and time and number formatting. |
| `intents.py` | Keyword routing to the 8 intents, and the target item for each. |
| `tools.py` | The Advisor's read-only tools and the items they produce (CMP, SIM, LOG, passages). |
| `index.py`, `search.py`, `passages.json` | The retrieval store (373 passages) and a hand-written BM25 ranking. |
| `templates.py` | The rules path of `compose`: one writer per intent, filled only from evidence. |
| `model.py` | The language-model path of `route` and `compose`, through `app/llm.py`. |
| `checker.py` | Decides whether an answer may be shown. |
| `graph.py` | The LangGraph graph, `ask()`, `suggest()` and the answer shape. |
| `suggest.py` | 3–5 suggested questions, computed from the case file. |
| `eval.py`, `eval_questions.yaml` | The evaluation: 24 questions at 4 BGL moments, writing `reports/advisor_eval.json`. |
| `precompute.py` | Stores checked answers for the demo moments in `precomputed.json`. |
| `app/server.py` (Advisor block) | `GET /api/advisor/ask`, `GET /api/advisor/suggest`. |
| `app/static/js/advisor.js` | The chat drawer, reachable from every page. |

### 5.2 The case file: evidence with stable IDs

One case file per (system, asof, horizon, region start), built from **one** `run_pipeline` call (about 3 s). It is
then cached, so later questions at that moment take milliseconds.

| ID | Item | Source |
|---|---|---|
| `A` | Summary: N anomalies in the 6 h window, how many confirmed / downgraded / rejected | detector + Skeptic |
| `A1..An` | One anomaly: window, peak strength, bins, verdict; the Skeptic's notes as details | detector + Skeptic |
| `I1..` | Incidents (main first): name, nodes, lines, impact, active or ended | Correlation |
| `RC` | Root cause candidate: category, confidence, score, first node and time, first line | Correlation |
| `E1..` | Evidence for, then against, the root cause, with their log lines | Correlation |
| `LIM1..` | The investigation's stated limitations | Correlation |
| `R30 R60 R120 R360` | Forecast per horizon: tier, probability, measured confidence, patterns, drivers | Prediction |
| `TTI` | Time-to-incident estimate ("Estimate, not a countdown") | Prediction |
| `NW`, `N1..N5` | Node watchlist (experimental) and its top nodes | Prediction |
| `C1..` | Recommendation cards: steps with approval, priority, why, playbook entry | Recommendation |
| `S`, `S1..` | Service health summary and each unhealthy service | store |
| `L:<line>` | A raw-line reference: what the line is, **never its text** | any of the above |

During a question, the tools add `CMP` (compared with normal), `SIM` (similar incidents) and `LOG` (log search),
and retrieval adds passages: `P:<playbook id>`, `H:<incident>`, `G:<glossary key>`, `D:<doc>#<n>`, `D:limits#1..6`.

Each item has `id, kind, title, text, details, facts, time, link, confidence`. `link` says where the dashboard
shows it: a page and tab, a raw line, or a passage. This is how a citation in the panel opens the right place.

### 5.3 The graph, node by node

| Node | Function | What it does |
|---|---|---|
| route | `route_node` → `route_question` → `intents.route` | Loads the case file through the `get_case` tool, then picks the intent and target. Keyword rules first. A focus ID (from a chip or an "ask why" button) decides when no rule matches. The model routes only when neither did. |
| gather | `gather_node` | Calls only the tool the intent needs: `compare_to_normal` for is_normal, `search_logs` for why, `similar_incidents` for seen_before. |
| retrieve | `retrieve_node` | BM25 over the intent's collections (question + hint words + the subject's event type), at most 4 passages, weak matches dropped (score < 1.0 or < 35% of the best); plus pinned passages the intent always quotes. |
| compose | `compose_node` | The model writes the draft when a key is set and the intent is not out of scope; otherwise the intent's template does. The next step always comes from the template. |
| verify | `verify_node` → `checker.check` | Runs the checker on the draft. |
| (edge) | `after_verify` | Passed → END. A failed model draft → compose again once, with the checker's failures in the prompt. Otherwise → fallback. |
| fallback | `fallback_node` | The template answer, keeping only the sentences and actions that pass. |

Every node appends to `trace` (tool calls through `app.agents.base.Run`, plus one step per node with its time),
and the panel shows it under "How the Advisor worked".

### 5.4 The eight intents

| Intent | Example | Answer built from |
|---|---|---|
| summary | "What's with your logs?" | A, latest confirmed anomaly, I1 + RC, R120, C1 |
| is_normal | "Is this a normal spike?", "Why was this rejected?" | the anomaly, CMP, a failed Skeptic check, the Skeptic's verdict rule |
| why | "Why did this happen?", "Why is risk medium?" | RC, one piece of evidence for and one against, LOG, the "not proven cause" limit; or R + patterns + drivers |
| what_next | "What happens next?", "How long do we have?" | R120, measured confidence, TTI, other horizons, watchlist |
| what_to_do | "What should I do first?" | C1, its steps, why it was chosen, playbook checks, "LogPulse never executes" |
| seen_before | "Has this happened before?" | SIM and the latest similar incidents' passages |
| how_sure | "How reliable is this?" | RC's rule-based confidence, what would change it, the measured forecast confidence |
| out_of_scope | "Why is CPU high?", "Restart the node" | a fixed honest answer: the logs have no such readings, what they can say instead, LogPulse never acts |

### 5.5 The checker

A draft passes only when:

1. every cited ID exists in the evidence for this question;
2. every number, node name, clock time, date and line reference in a sentence appears in the items **that sentence**
   cites; a raw float may back a rounded number, and a 0–1 share may back a percent;
3. every action is word for word an action on a recommendation card in the evidence;
4. no cited item is dated after `asof`, and a date-time after `asof` in the text is labelled as a forecast;
5. a sentence quoting a passage marked "measured" says "measured in evaluation";
6. a sentence citing RC does not state the cause as proven ("caused by" needs "likely", "candidate" and so on);
7. the answer is 1–5 sentences, each at most 400 characters, 1,400 characters in all;
8. the answer cites every ID its intent requires: the summary must cite the top recommendation card C1. A model
   summary that leaves it out goes straight to the template answer, with no retry.

It reports `checked: k of n claims backed`, shown under every answer. The checker applies to template answers too,
so a template bug shows up as a failed check rather than a wrong answer.

### 5.6 The answer

`GET /api/advisor/ask?system=bgl&asof=…&question=…[&horizon=120&start=…&focus=…&live=true]` returns:
`answer` (with `[IDs]` before each full stop), `sentences`, `cited`, `evidence` (the cited items' public fields),
`next_step`, `actions` (from a card, with approval tags), `confidence` (the weakest cited source), `limits`,
`suggestions`, `decided_by` (`rules` or `model`), `route_by`, `model_attempts`, `checked`, `trace`, `ms`. The server
keeps no conversation state: each question carries its moment, and a follow-up chip carries its focus ID.

### 5.7 One question end to end

"What's with your logs?" at 2005-11-25 09:55 UTC (`asof=1132912500`), with no key:

1. The browser sends the question with the replay moment from the URL.
2. route: `case_file` runs the pipeline once (cached afterwards). The keyword rule for summary matches.
3. gather: no tool needed. retrieve: the summary searches nothing and pins nothing.
4. compose: the summary template writes 5 sentences: 3 anomalies (1 confirmed, 2 rejected) [A]; the latest
   confirmed one [A3]; network errors on 128 midplanes since 09:47, likely root cause network errors [I1, RC];
   Medium risk (0.14) within 2 h [R120]; the first card [C1].
5. verify: `checked: 5 of 5 claims backed`, so it goes to END.
6. The panel shows the sentences with citation buttons. R120 opens the Prediction tab, and `L:4282423` opens the
   raw line.

### 5.8 Entry points in the dashboard

- The **Advisor drawer**, on every page.
- **Ask why buttons** on:
  - each anomaly of the default detector (Overview popup);
  - the root cause (Correlation tab);
  - the risk tier (Prediction tab);
  - each recommendation card.

  Each button opens the drawer with a question and a focus ID. An anomaly is named by its start time, `t:<epoch>`,
  and `intents.resolve_focus` maps that time to its `A<n>`.
- The **Agent catalog** panel on the Agents page, which shows all six agents (Detector, Skeptic, Correlation,
  Prediction, Recommendation, Advisor) from `/api/agents`.
- The **Service health** panel next to the risk on the Prediction tab, from `/api/service_health`.

## 6. The language model

- **One client for the whole project:** `app/llm.py` (Build 1). Groq when `GROQ_API_KEY` is set, Gemini when only
  `GEMINI_API_KEY` is set. Model `LLM_MODEL` (default `openai/gpt-oss-120b`), at most `LLM_MAX_CALLS` (default
  200) calls per server start. The key comes from the environment or a git-ignored `.env`; it is never printed,
  logged or committed.
- **Where the Advisor uses it:** `model.route` (only for questions no rule or focus decided) and `model.compose`.
  Both ask for JSON; anything that is not the expected shape counts as a failure.
- **What it sees:** the evidence package only (item IDs, titles and sentences; passages; card actions). Quoted
  message templates are masked, and no raw log line is ever included (tested).
- **What it can never do:** answer an out-of-scope question, overrule a keyword rule, or get an answer shown without
  passing the checker.
- **When it fails:** no key, rate limit (HTTP 429), timeout or a bad reply → the template answers, the trace says
  why ("model failed: provider answered HTTP 429"), and the error is cut at its first colon so no account detail
  reaches the browser.
- **Recorded path:** `decided_by` and `route_by` on every answer, and "by rules" or "by model" in the panel.
- **Precomputed answers:** `python -m app.advisor.precompute` stores checked answers for the demo moments, so a
  demo does not depend on the model's rate limit. They are marked "precomputed" and skipped with `live=true`.

## 7. Tools and technology, and why

| Tool | Used for | Why |
|---|---|---|
| Python 3.12 | everything server-side | The Day 1 pipeline, models and agents are Python. |
| FastAPI + uvicorn | `app/server.py`, GET-only JSON API | Small, typed query validation (the 300-character limit, 422 on bad input), serves the static UI too. |
| LangGraph (`StateGraph`) | the batch pipeline, Build 1's investigation, the Advisor graph | Explicit nodes and edges that can be drawn and traced. The Advisor's retry-once-then-fallback is a conditional edge, not hidden control flow. |
| polars + pyarrow | the precomputed tables in `bundle/` | Fast column scans over millions of log lines with a replay cut. |
| numpy | windows, streams, the Skeptic's rhythm, `search_logs` | Vector filters by node and event type without loading text. |
| scikit-learn, LightGBM | detectors (isolation forest, kNN) and the forecast models | Pinned versions, because the saved models are pickled. |
| MiniLM sentence embeddings (all-MiniLM-L6-v2) | event types of templates, playbook matching | Computed offline once; the server loads no model, it only takes dot products. |
| BM25, written by hand (`search.py`) | the Advisor's retrieval | 373 short passages need no vector database or new dependency. Keyword matches are explainable, and the scores are in the trace. |
| PyYAML | playbook and eval question set | Already a pinned dependency (the playbook is YAML). |
| Groq (through `app/llm.py`) | optional model path | Fast hosted inference for open models; one shared, capped client for the whole project. |
| Vanilla JS modules + ECharts | the dashboard and the Advisor drawer | No build step. The drawer is one module (`js/advisor.js`) added to the existing app. |
| pytest | 24 Advisor tests in the project suite (164 passed, 1 skipped) | Covers the replay rule, the checker's failures, routing, the fixed out-of-scope answer, the model path with a mocked client, and the routes with no key. |
| Playwright (Chrome) | `scripts/ui_smoke.py` | Walks the demo route in a real browser and fails on any JavaScript error, failed API call or missing element. |
| Docker | `Dockerfile`, `docker-compose.yml` | One container with code and models; data mounted read-only. |

## 8. How it is tested and measured

- **Unit and route tests:** `tests/test_advisor.py`. They cover:
  - no citation after `asof`, and every cited ID resolves;
  - the checker failing on an unknown ID, a number not in the evidence, an action not on a card, an uncited fact, a
    future date, and a cause stated as proven;
  - CPU questions getting the out-of-scope answer;
  - routes working with no key;
  - the model path, with a fake client: shown when checked, retried once, falling back after two failures, never
    overruling a rule, never seeing raw log lines;
  - precomputed answers served unless `live`.
- **Evaluation:** `python -m app.advisor.eval` writes `reports/advisor_eval.json`. Last run:

  | Path | Routing | Claims backed | After asof | Median time |
  |---|---|---|---|---|
  | rules | 0.875 | 97 of 97 | 0 | 2.7 ms |
  | model | 0.958 | 109 of 109 | 0 | 3.3 s |

  The model wrote 18 of 24 answers; 16 first drafts passed.
- **No-change proof:** `scripts/snapshot_advisor.py` saves the routes, case files and passages at 3 BGL moments
  with no key. Before and after the readability pass, the files were byte-identical.
- **Browser:** `scripts/ui_smoke.py` ends with the Advisor: a suggested question, the out-of-scope question, and a
  citation opening the Prediction tab.

## 9. Running it

```bash
python -m uvicorn app.server:app --port 8802                  # dashboard + Advisor (BGL)
python -m app.advisor.index                                   # rebuild passages after docs change
python -m app.advisor.eval                                    # evaluation report
python -m app.advisor.precompute                              # store demo answers (uses the model if a key is set)
python scripts/snapshot_advisor.py OUT.json                   # snapshot for a no-change proof
python scripts/ui_smoke.py --url http://127.0.0.1:8802        # browser smoke test
pytest tests                                                  # test suite
```

## 10. Limits

- BGL only for the Advisor.
- The checker verifies tokens (numbers, nodes, times, IDs, actions), not meaning. A sentence can cite the right
  facts and still be misleading.
- The root cause is an association in time and place; its confidence levels are rules of thumb, not measured.
- The forecast is system-level; the node watchlist is experimental.
- The logs carry no CPU, memory, latency or version readings, and the Advisor says so rather than guessing.
- The summary must cite the top recommendation card C1 (checker rule 8); a model summary without it is replaced by the template answer.

## 11. Where the code is (file:line)

Line numbers are for commit `feat/advisor` at the time of writing; the function names stay the same if lines move.

### Shared language-model client (Build 1)

| What | Where |
|---|---|
| `available()` — is a key set | `app/llm.py:90` |
| `complete()` — one model call, JSON mode, call cap | `app/llm.py:95` |
| `LLMUnavailable` — the error every fallback catches | `app/llm.py:38` |

### Batch pipeline (integration)

| What | Where |
|---|---|
| `_CHAIN` — correlation → prediction → recommendation → coordinator | `app/agents/pipeline.py:31` |
| `run_pipeline()` — one call, all agents | `app/agents/pipeline.py:92` |
| `catalog()` — the pipeline agents' catalog entries | `app/agents/pipeline.py:108` |
| `Ctx` — system, asof, horizon, lookback, start | `app/agents/base.py:22` |
| `Run` — tool-call trace | `app/agents/base.py:44` |

### Skeptic (Day 1 / Build 0)

| What | Where |
|---|---|
| `review()` — confirmed / downgraded / rejected | `app/skeptic.py:262` |
| `rhythm_thresholds()` — 95th percentile per hour of day | `app/skeptic.py:117` |

### Advisor: case file and evidence

| What | Where |
|---|---|
| `case_file()` — evidence items for one moment (cached) | `app/advisor/casefile.py:29` |
| detector used for anomalies (the default) | `app/advisor/casefile.py:76` |
| `make_item()` — the item shape | `app/advisor/evidence.py:21` |
| `citable_text()` — what the checker may match | `app/advisor/evidence.py:82` |

### Advisor: routing

| What | Where |
|---|---|
| `route()` — keyword rules to 8 intents | `app/advisor/intents.py:86` |
| `resolve_focus()` — `t:<epoch>` to an anomaly ID | `app/advisor/intents.py:56` |
| `pick_target()` | `app/advisor/intents.py:107` |
| `out_of_scope_variant()` — the fixed honest answer | `app/advisor/intents.py:100` |

### Advisor: graph (`app/advisor/graph.py`)

| What | Where |
|---|---|
| `REQUIRED` — summary must cite C1 | `app/advisor/graph.py:55` |
| `AdvisorState` | `app/advisor/graph.py:62` |
| `route_node` | `app/advisor/graph.py:78` |
| `route_question` — rules first, model last | `app/advisor/graph.py:92` |
| `gather_node` | `app/advisor/graph.py:104` |
| `retrieve_node` | `app/advisor/graph.py:166` |
| `compose_node` | `app/advisor/graph.py:206` |
| `verify_node` | `app/advisor/graph.py:238` |
| `fallback_node` | `app/advisor/graph.py:246` |
| `required_ids` | `app/advisor/graph.py:259` |
| `after_verify` — retry once / fallback edge | `app/advisor/graph.py:265` |
| `graph()` — builds the StateGraph | `app/advisor/graph.py:278` |
| `ask()` — public entry point | `app/advisor/graph.py:295` |
| `suggest()` | `app/advisor/graph.py:307` |

### Advisor: tools and retrieval

| What | Where |
|---|---|
| `compare_to_normal()` | `app/advisor/tools.py:31` |
| `similar_incidents()` | `app/advisor/tools.py:84` |
| `search_logs()` | `app/advisor/tools.py:115` |
| `build()` — passage store | `app/advisor/index.py:66` |
| `visible()` — no future incidents | `app/advisor/index.py:277` |
| BM25 constants K1, B | `app/advisor/search.py:11` |
| `Bm25` — BM25 ranking | `app/advisor/search.py:36` |

### Advisor: writing and checking

| What | Where |
|---|---|
| `Composer` (templates) — one writer per intent; `draft()` at line 62, `_summary()` at line 94 | `app/advisor/templates.py:52` |
| `route()` (model) | `app/advisor/model.py:90` |
| `compose()` (model) | `app/advisor/model.py:107` |
| `evidence_package()` — what the model sees | `app/advisor/model.py:123` |
| `short_reason()` — strips account details from errors | `app/advisor/model.py:165` |
| ROUTE_PROMPT | `app/advisor/model.py:23` |
| COMPOSE_PROMPT | `app/advisor/model.py:32` |
| `check()` — the checker | `app/advisor/checker.py:45` |
| `missing_required()` (rule 8) | `app/advisor/checker.py:67` |
| `sentence_problems()` (rules 1, 2, 4, 5, 6) | `app/advisor/checker.py:73` |
| `action_problem()` (rule 3) | `app/advisor/checker.py:169` |
| `length_problems()` (rule 7) | `app/advisor/checker.py:178` |
| PROVEN_CAUSE / HEDGE patterns | `app/advisor/checker.py:41` |

### Advisor: evaluation and demo

| What | Where |
|---|---|
| `main()` — eval runner | `app/advisor/eval.py:128` |
| `run_model()` — pauses, 429 retry | `app/advisor/eval.py:83` |
| `ask_with_retry()` — precompute with pauses | `app/advisor/precompute.py:54` |
| `lookup()` — serve a stored answer | `app/advisor/precompute.py:40` |
| `catalog_entry()` | `app/advisor/__init__.py:16` |

### Server routes (`app/server.py`)

| What | Where |
|---|---|
| `DAY1_AGENTS` — Detector and Skeptic in the catalog | `app/server.py:138` |
| `GET /api/agents` | `app/server.py:151` |
| `GET /api/advisor/ask` | `app/server.py:242` |
| `GET /api/advisor/suggest` | `app/server.py:258` |
| `GET /api/service_health` | `app/server.py:132` |

### Browser

| What | Where |
|---|---|
| Advisor drawer — `askWhy()` button helper | `app/static/js/advisor.js:27` |
| Advisor drawer — document-level `data-ask` handler | `app/static/js/advisor.js:33` |
| Ask why on an anomaly — `anomalyAskWhy()` | `app/static/js/home.js:77` |
| Ask why on the root cause | `app/static/js/investigation.js:46` |
| Ask why on the risk tier | `app/static/js/agents.js:252` |
| Ask why on each card | `app/static/js/cards.js:27` |
| Agent catalog panel — `drawCatalog()` | `app/static/js/catalog.js:14` |
| Service health panel — `drawServiceHealth()` | `app/static/js/health.js:7` |
| Advisor / catalog / health CSS | `app/static/style.css:326` |

### Tests and scripts

| What | Where |
|---|---|
| Advisor tests | `tests/test_advisor.py:36` |
| Fake model fixture | `tests/test_advisor.py:244` |
| Snapshot (no-change proof) | `scripts/snapshot_advisor.py:67` |
| Browser smoke — Advisor steps | `scripts/ui_smoke.py:9` |

