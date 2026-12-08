# LogPulse: final report (BGL)

One document that brings together everything in `docs/`, plus a map of every file in the repository. Every number
is copied from a doc or a `reports/*.json` file, and its source is named next to it. Two checks were run by the
integrator and are not in any report file; they are marked "integrator check".

**Scope for this review: BGL (Blue Gene/L) only.** Thunderbird data is in the bundle and its views work, but
nothing new was built or evaluated for it. The dataset menu also lists Hadoop, which shows only a saved root-cause
evaluation (`docs/RESULTS.md`, section 3). HDFS and OpenStack are not included.

## 1. Summary

LogPulse replays a supercomputer's logs as if they were live. At any replay moment (`asof`), seven detectors flag
unusual 5-minute bins and a Skeptic gives each flagged region a verdict: confirmed, downgraded or rejected. Three
agents then run in order as one LangGraph graph: Correlation (what happened and its likely cause), Prediction (will
a new incident start within 30 minutes to 6 hours, which nodes to watch) and Recommendation (playbook-backed action
cards that never execute anything). An Advisor answers plain-language questions from a case file of everything
those agents produced; every sentence cites evidence IDs, and a plain-code checker verifies each claim before the
answer is shown. A language model is optional: without a key, rules and templates answer, and every result records
which path answered. Nothing after the replay time is ever used, and the benchmark labels are used only for scoring.

## 2. End-to-end flow

| # | Step | File: main function | Doc |
|---|---|---|---|
| 1 | **Read.** Split each raw line into label (set aside), time, node and message; mask every token with a digit to make the template; read severity from the words | `lp2/textnorm.py`: `parse_bgl`, `normalize`, `tpl_id`, `lexical_severity`; `lp2/ingest.py`: `run` | DAY1.md |
| 2 | **Understand.** One of 16 categories per template (keyword rules, else nearest MiniLM embedding) and a 384-number embedding | `lp2/semantic.py`: `rule_category`, `embed`, `run` | DAY1.md |
| 3 | **Count.** Lines per template, nodes and error nodes per 5-minute bin | `lp2/bins.py`: `run` | DAY1.md |
| 4 | **Features.** 60 statistics per bin plus mean embeddings; prediction samples, incidents and targets | `lp2/features.py`: `build`, `incidents` | DAY1.md, PREDICTION.md |
| 5 | **Detect.** D0–D6 score every bin; a bin is flagged at or above the 95th percentile of its detector's training scores; runs of flagged bins are regions | `lp2/detect.py`: `run`; `lp2/uidata.py detectors`; `app/store.py`: `anomaly_models`, `anomalies` | DAY1.md |
| 6 | **Check.** Four checks per region, then the verdict | `app/skeptic.py`: `review`, `rhythm_thresholds`, `verdict_of` | DAY1.md |
| 7 | **Pipeline.** One LangGraph `StateGraph` per replay moment: correlation → prediction → recommendation → coordinator | `app/agents/pipeline.py`: `run_pipeline`, `_CHAIN`, `coordinator`; `app/agents/base.py`: `Ctx`, `Run` | ADVISOR_ARCHITECTURE.md §11 |
| 7a | Correlation investigation | `app/agents/investigation/__init__.py`: `run`; `graph.py`: `intake`, `investigator`, `tools`, `ranking_node`, `evidence_node` | explain/correlation.md |
| 7b | Prediction | `app/agents/prediction.py`: `run`; `app/store.py`: `risk_at`, `risk_brief`, `risk_series`, `node_watchlist`, `pattern_warnings` | explain/prediction.md |
| 7c | Recommendation | `app/agents/recommendation.py`: `run`; `app/recommend/card.py`: `build_cards`; `app/recommend/match.py`: `match` | explain/recommendation.md |
| 8 | **Advisor.** Case file, then route → gather → retrieve → compose → verify (→ fallback) | `app/advisor/casefile.py`: `case_file`; `app/advisor/graph.py`: `ask`; `app/advisor/checker.py`: `check` | explain/advisor.md |
| 9 | **Show.** GET-only JSON API and a browser UI | `app/server.py`; `app/static/app.js` and `app/static/js/*.js` | DASHBOARD.md |

The rule behind every step: the store cuts every table at `asof`, the Skeptic's tables are cut with
`Tables.until(asof)`, and agents receive `Ctx(system, asof, horizon, lookback_h=6, start)`
(`docs/ADVISOR_ARCHITECTURE.md`, section 3).

## 3. The parts

### 3.1 Day 1: detectors and the Skeptic

**What it does.** Seven detectors score every 5-minute bin. Each is fitted on the training period. The Skeptic then
checks each region and keeps or removes it before any agent reads it (`docs/DAY1.md`).

**Detectors** (`lp2/detect.py` docstring): D0 error ratio and D1 new message types are rules; D2 and D3 are
isolation forests (statistics; statistics + semantics); D4 is kNN on semantics; D5 and D6 are an isolation forest and
kNN on statistics + semantics fitted only on training bins with no alert, so labels choose their training data but
are never inputs.

**Skeptic checks** (`app/skeptic.py`, thresholds in `CONFIG`; `docs/DAY1.md`):
- Persistence passes when the region covers at least 2 bins.
- Agreement passes when D0 (or D2 when the region's detector is D0) also flags a bin in the region.
- Daily rhythm passes when the peak bin's line or error-like count is at or above the 95th percentile for that hour of day, from training bins only.
- Noise fails when one non-error-like template makes up 50% or more of the lines and under 5% are error-like.
- Verdict: noise fails → rejected; otherwise 3 passes → confirmed, 2 → downgraded, fewer → rejected.

**Reads / hands on.** Reads the bins and detector scores up to `asof`, no labels. Hands each region with verdict and
four notes to the Overview plot (`/api/anomalies`) and to the Advisor's case file (items `A`, `A1..`).

**Measured** (`docs/DAY1.md`, from `reports/ingest_bgl.json`, `reports/semantic_bgl.json`, `reports/bins_bgl.json`):
4,747,963 lines parsed, 0 failed; 856 templates; 77% categorised by a keyword rule; embedding fallback accuracy 78%;
215 days and 14,494 active bins; 348,460 alert lines (scoring only).

Detectors on the test period, against bins with at least one alert line (`reports/detect_bgl.json`):

| Detector | AP | ROC AUC | Flag rate (DAY1.md) |
|---|---|---|---|
| D0 error ratio (rule) | 0.511 | 0.838 | 5.1% |
| D1 new message types (rule) | 0.081 | 0.524 | 100.0% |
| D2 isolation forest, statistics | 0.558 | 0.907 | 4.2% |
| D3 isolation forest, stats + semantics | 0.683 | 0.959 | 5.0% |
| D4 kNN, semantics | 0.277 | 0.597 | 12.5% |
| D5 isolation forest, normal-only | 0.657 | 0.967 | 5.1% |
| D6 kNN, stats + semantics, normal-only (default) | 0.857 | 0.988 | 5.9% |
| Base rate (test bins with an alert) | 6.9% | | |

Before and after the Skeptic, default detector D6, 2,121 test bins (`reports/day1_skeptic_bgl.json`):

| Regions kept | Count | Flagged bins that hold an alert | Incidents caught |
|---|---|---|---|
| before (all) | 108 | 74.4% (116 of 156) | 64 of 69 |
| after (confirmed + downgraded) | 44 | 90.8% (69 of 76) | 37 of 69 |
| confirmed only | 14 | 83.3% (25 of 30) | 12 of 69 |

Verdicts: 14 confirmed, 30 downgraded, 64 rejected. Checks passed out of 108: persistence 33, agreement 60, daily
rhythm 40, noise 100 (`reports/day1_skeptic_bgl.json`).

**Limits.** The default detector was picked on test-period AP (see section 8). The Skeptic trades recall for
precision: incidents caught fall from 64 to 37 of 69. D1 flags every bin (flag rate 100.0%, `docs/DAY1.md`).

### 3.2 Correlation Agent

**What it does** (`docs/explain/correlation.md`). At a replay time it investigates the errors logged before that
time: it decides what to read, how far back to look and when it has enough. Deterministic tools supply every fact;
two deterministic steps rank root-cause candidates of the main incident and pick evidence for and against. The
result is a named root cause with a rule-of-thumb confidence, or "insufficient evidence", plus a step-by-step trace.

**Flow** (`app/agents/investigation/`):
1. `intake` reads the 2 h before `asof` as region R1 (`tools.py`: `Toolbox.call("get_historical_data")`).
2. `investigator` shows a controller a compact view and gets one or two tool calls, or finish (`llm_controller.py`: `LLMController.decide` with a key, `controller.py`: `RuleController.decide` without). An invalid decision is replaced by the rule controller's (`_ask_controller`, `_invalid_reason`).
3. `tools` runs the calls through the cache and the time fence: look further back, build the evidence graph (C3 union-find, `pick_main`), read the transformer's recorded scores (`Toolbox.clip`, `_graph`, `_transformer`).
4. The loop stops at finish, after 6 steps, or after two steps that added nothing (`_forced_stop`, `route`).
5. `ranking_node` scores candidates: 0.35 precedence + 0.25 cross-node + 0.20 transformer + 0.20 support (`ranking.py`: `rank`; weights in `config.py`).
6. `evidence_node` picks up to 4 supporting and 3 contradicting items and sets the confidence (`report.py`: `build`, `select_evidence`, `confidence`).
7. The report goes back into the original output shape; if anything raised, `app/agents/correlation.py` answers instead (`result_from_state`, `_fallback`). The tab is drawn by `app/static/js/investigation.js`.

**Reads / hands on.** Reads `ui/bgl_streams`, activity bins, detector scores `ui/bgl_detect` and
`models/scores_rolling_neural_bgl_H{30,60,120}.npz` (score and alarm flag; the label field is never read), always
clipped to `asof` and never more than 100 h back. Hands on `output.incidents[]` (main incident first, with its
`root_cause`) and `output.report`.

**Measured.** C3 grouping (`reports/correlation_bgl.json`): 3,460 incidents, purity 0.991, mean fragmentation
1.36, median duration 0.2 min, p95 duration 44 min, largest incident 17.2% of lines. Purity and fragmentation favour
time-only grouping by construction. Hand-check of five incidents (`reports/correlation_handcheck.json`, via
`docs/explain/correlation.md`):

| Incident | Named root cause | Confidence | Score | Draft judgement |
|---|---|---|---|---|
| 2005-11-25 09:47 | Network errors | Medium | 0.59 | plausible as a description, weak as a cause |
| 2005-12-01 17:17 | Kernel errors | High | 0.79 | about a different, earlier incident |
| 2005-11-24 17:36 | Memory errors | Medium | 0.56 | plausible |
| 2005-11-21 20:20 | Memory errors (earlier incident) | Medium | 0.68 | doubtful |
| 2005-09-21 01:01 | Scheduler errors | High | 0.79 | plausible |

**Limits** (`docs/explain/correlation.md`). The root cause is association in time and place, not proven cause.
Confidence thresholds are rule of thumb, not calibrated. A precursor incident's initiator can outrank the main
incident's categories (case 4). A failure under 50 lines and 5 nodes is not a significant incident (case 2). The
"kernel errors" category includes INFO-level kernel messages. The transformer component was 0 in all five cases.
The language-model controller is tested with a mocked client only. No root-cause accuracy exists for BGL.

### 3.3 Prediction Agent: forecast, node watchlist, pattern warnings

**What it does** (`docs/explain/prediction.md`). Says how likely a new incident is within 30 minutes to 6 hours, as
High, Medium or Low, with how often past forecasts at that tier came true and the patterns behind the score. For BGL
it also lists the ten nodes most likely to alert in the next 24 hours, and warns when a node shows an error
category usually followed by a specific alert within 30 minutes.

**Flow.**
1. System forecast: one LightGBM model (`M5s_lgbm_US`, universal + semantic features) per horizon, trained in 5 rolling folds, served with a Platt calibrator and tier cut-offs (`lp2/experiments.py`: `run_rolling`; `lp2/uidata.py`: `folds`, `calibrate`, `tier_of`).
2. Tiers: High line at 0.5 false alarms/day, alarm line at 1.0, Medium line at 2.0, set on each fold's validation block (`lp2/uidata.py`: `TIER_BUDGETS`, `ALARM_BUDGET`; `lp2/metrics.py`: `threshold_for_budget`).
3. Patterns: Shapley contributions mapped to patterns such as error spike, resource saturation, increasing latency (timeouts) (`lp2/playbook.py`: `PATTERNS`, `pattern_of`; `app/store.py`: `risk_patterns`).
4. Confidence: tier hit rate over the out-of-sample replay; Strong at lift ≥ 2, Moderate at ≥ 1.3, else Weak (`app/store.py`: `tier_stats`, `confidence_of`).
5. Node watchlist: (node, hour) rows, twelve features, three candidate logistic regressions, chosen on validation only (`lp2/noderisk.py`: `load`, `NodeHours.features`, `fit_logreg`, `compare_rankers`, `choose`, `finish_model`).
6. Pattern warnings: error-then-alert pairs counted on training, kept on validation, measured on test (`lp2/patterns.py`: `run`, `pair_stats`, `keep`).
7. The agent calls five tools and builds headline, findings and output (`app/agents/prediction.py`: `run`); the tab is `app/static/js/agents.js` (`detailPrediction`, `watchlistPanel`, `patternPanel`).

**Reads / hands on.** Reads the replay tables and fold models, `ui/bgl_noderisk_top.parquet`,
`ui/bgl_pattern_triggers.parquet`, `reports/noderisk_bgl.json`, `reports/patterns_bgl.json`, and the Correlation
Agent's incidents (to link categories). Hands on tier, probability, confidence, patterns, drivers, time to incident,
`watchlist` and `pattern_warnings`.

**Measured: system forecast** (`reports/pred_rolling_bgl.json`, pooled rolling test, 117 incidents over 106.6 days):

| Horizon | AP | Base rate | Warned at 1 FA/day | Recall | FA/day | Median lead (min) |
|---|---|---|---|---|---|---|
| 30 min | 0.027 | 0.022 | 8 of 117 | 0.068 | 1.144 | 12.9 |
| 1 h | 0.053 | 0.040 | 16 of 117 | 0.137 | 0.947 | 45.3 |
| 2 h | 0.103 | 0.074 | 22 of 117 | 0.188 | 0.788 | 90.6 |
| 6 h | 0.227 | 0.196 | 35 of 117 | 0.299 | 1.069 | 282.3 |

Tier lines at 2 h (`reports/pred_rolling_bgl.json` → `at_budget`): High 8 of 117 warned, 0.347 FA/day, episode
precision 0.159; alarm 22 of 117, 0.788, 0.192; Medium 47 of 117, 1.970, 0.189. Tier hit rates at 2 h
(`docs/PREDICTION.md`, `store.tier_stats` on `ui/bgl_replay_H120.parquet`): High 11.57% of 415, Medium 11.76% of
3,028, Low 6.55% of 16,837, all 7.43% of 20,280. Counting only warnings 30 to 120 min ahead, 17 of 117 incidents
were warned at 2 h (`reports/demo_cases.json`).

**Measured: node watchlist** (`reports/noderisk_bgl.json`): top-10 hit rate 6.7% on validation and 28.4% on test,
against 1.5% and 5.2% for the error-count baseline and 2.1% and 2.9% for a random node; average precision 0.078 on
validation and 0.374 on test; High tier 7.8% on validation and 43.5% on test, Medium 3.8% and 45.7%. On validation
the model is 3.23 times a random node.

**Measured: pattern warnings** (`reports/patterns_bgl.json`): of 24 pairs with enough training cases, 2 pass.
config_state → KERNRTSP: 48 of 49 on test, median delay 13 s. resource_exhaustion → KERNRTSP: 48 of 48, 9 s.

**Limits** (`docs/PREDICTION.md`, `docs/explain/prediction.md`). Weak on BGL: AP only a little above the base rate
at every horizon. No better than the `B2_novelty` baseline on recall at any horizon; B2 reaches 0.222 at 2 h
(`reports/significance_bgl.json`). The model beats B2 on AP at 1 h and 2 h (95% interval of the AP difference at 2 h:
[0.009, 0.051]). Tiers barely separate. The two most common incident types are mostly missed: 6 of 45 KERNMC and 8
of 37 APPSEV at 2 h (`reports/bytype_bgl.json`). An ensemble warns more (`E2_ens_all`, 40 of 117 at 0.966 FA/day,
`reports/pred_rolling_ens_bgl.json`) but is not served and is not significantly above B2 either. The forecast is
system-level. Watchlist test numbers are flattered by two alert waves; validation is the fair yardstick. Pattern
warnings confirm a failure seconds before its alert rather than giving notice.

### 3.4 Recommendation Agent

**What it does** (`docs/explain/recommendation.md`). Lists the issues worth acting on at the replay moment (the
categories the forecast points to, plus error groups of the last 2 h) and builds one fixed-format card per issue.
Card actions come only from one entry of `playbook/playbook.yaml`. It never changes anything; state-changing steps
are tagged "needs approval".

**Flow.**
1. Candidate actions: `app/store.py`: `actions` (`_forecast_action_row`, `_add_observed_groups`, `_finish_action_row`).
2. Ranking: `app/agents/recommendation.py`: `run` (`_agent_row` boosts root-cause and pattern matches; `_rank_key` sorts by tier, boost, impact; top 5 kept).
3. First warning: `app/recommend/first_warning.py`: `first_warning` (earliest alarm whose horizon covers the cursor).
4. Cards: `app/recommend/card.py`: `build_cards` → `build_card` (priority = risk × impact / effort, `_priority`).
5. Matching: `app/recommend/match.py`: `match` (category first, then component, team entry over generated; across categories only at similarity ≥ 0.35, else `investigate-unknown`).
6. Display: `app/static/js/cards.js`: `renderCards`.
7. Offline: `scripts/make_playbook.py` writes the playbook; `scripts/embed_playbook.py` stores pattern embeddings.

**Reads / hands on.** Reads the replay tables, streams, groups, templates with stored embeddings
(`templates/bgl_emb.npy`), the playbook and its embeddings, and the upstream agents' outputs. Never reads labels or
anything after the cursor. Hands on `actions`, `forecast`, `policy` and `cards` to the coordinator, the tab and the
Advisor.

**Measured** (`docs/explain/recommendation.md`): over 80 evenly spaced replay moments, 277 cards; 272 matched on
category and component, 5 on category alone, none fell back; 135 team entries and 142 generated; 106 said "act"
(all observed issues), 171 said "monitor and verify"; median similarity 0.32 over the 138 cards that could be
compared. The APPSEV incident of 2005-11-25 09:47 was first warned 118 min ahead (`reports/demo_cases.json`).
Agreement with a person is not measured: `playbook/validation.csv` holds 20 cases with an empty `correct_entry`
column, scored by `scripts/playbook_match_rate.py` once filled in.

**Limits.** The playbook has not been reviewed (every entry says `reviewed: false`). The forecast is system-wide, so
every card at one moment shows the same predicted incident and risk. "Expected recovery" is how long past runs of
the category lasted on one node, not repair time. No BGL tier reaches the 50% bar for a forecast-only "act".

### 3.5 Advisor Agent

**What it does** (`docs/explain/advisor.md`). Answers plain-language questions about the replay moment, using only
what the other agents, the detector and the Skeptic produced. Every sentence cites evidence IDs; a plain-code
checker verifies numbers, nodes, times, actions and dates before the answer is shown.

**Flow** (`docs/ADVISOR_ARCHITECTURE.md`, section 5):

| Step | File: function | What happens |
|---|---|---|
| Request | `app/server.py`: `advisor_ask`, `advisor_suggest` | GET, BGL only, question ≤ 300 characters, no conversation state; a precomputed answer is served unless `live=true` |
| Case file | `app/advisor/casefile.py`: `case_file` | One `run_pipeline` call (about 3 s), cached; items A, A1.., I1.., RC, E1.., LIM1.., R30..R360, TTI, NW, N1.., C1.., S, S1.., L:<line> |
| route | `graph.py`: `route_node` → `intents.py`: `route` | Keyword rules pick one of 8 intents; the model routes only questions no rule or focus decided |
| gather | `graph.py`: `gather_node` → `tools.py` | `compare_to_normal` (CMP), `search_logs` (LOG), `similar_incidents` (SIM) |
| retrieve | `graph.py`: `retrieve_node` → `index.py`, `search.py` | BM25 over 373 passages, at most 4; a past incident only if it ended before `asof` |
| compose | `graph.py`: `compose_node` → `templates.py` or `model.py` | Template per intent, or the model given only the evidence package |
| verify | `graph.py`: `verify_node` → `checker.py`: `check` | Eight rules (below) |
| retry / fallback | `graph.py`: `after_verify`, `fallback_node` | A failed model answer is composed once more, then the template keeps only passing sentences |
| Panel | `app/static/js/advisor.js`: `initAdvisor`, `answerHtml`, `openEvidence` | Drawer on every page; citations open the tab, raw line or passage |

**Checker** (`app/advisor/checker.py`): every cited ID exists; every number, node, time, date and line reference is
in the items that sentence cites; every action is word for word on a card; nothing cited is dated after `asof`;
measured passages say "measured in evaluation"; root cause is not stated as proven; 1–5 sentences, each at most 400
characters, 1,400 in all; the summary must cite C1.

**Reads / hands on.** Reads `run_pipeline`, `store.anomalies`, `skeptic.review`, `store.service_health`,
`reports/incidents_bgl.json`, `reports/demo_cases.json`, `playbook/playbook.yaml` and the docs (through
`app/advisor/passages.json`). Hands on the answer JSON and its catalog row. Writes and executes nothing.

**Measured** (`reports/advisor_eval.json`, 24 questions at 4 BGL moments, intents labelled by hand):

| Path | Routing accuracy | Claims backed | Answers passed | Required citations | Cited after asof | Median time |
|---|---|---|---|---|---|---|
| Rules | 0.875 (21 of 24) | 97 of 97 | 24 of 24 | 1.0 | 0 | 2.7 ms |
| Model (Groq, `openai/gpt-oss-120b`) | 0.958 (23 of 24) | 109 of 109 | 24 of 24 | 0.95 | 0 | 3.3 s |

The model wrote 18 answers; 16 first drafts passed, 2 needed the retry; 1 model error fell back to the template.

**Limits.** BGL only. The checker checks tokens, not meaning. On the model path the summary left out the top card
once (required citations 0.95). No conversation memory, by design.

## 4. Dashboard

### 4.1 Pages and their front-end files (`app/static/`)

| Page | What it shows | Files |
|---|---|---|
| Overview (Home) | Error-like and all lines per 5 minutes; anomaly regions of the chosen model (detectors D0–D6, forecast alarms, C3 groups); Skeptic verdict, four notes and "Hide rejected"; click or drag to open an agent | `js/home.js`, `js/skeptic.js` |
| Agents | Correlation tab (investigation report, evidence graph, timeline, raw lines), Prediction tab (risk chart, tier, confidence, time to incident, drivers, watchlist, pattern warnings, service health), Recommendation tab (cards); "How the agent worked"; "Run alone"; agent catalog | `js/agents.js`, `js/investigation.js`, `js/cards.js`, `js/health.js`, `js/catalog.js` |
| Evaluation | Tabs: Prediction, Detection, Correlation, Transfer, Root cause; every number read from the reports | `js/evaluation.js` |
| Advisor | Chat drawer on every page, suggested questions, citations, "How the Advisor worked" | `js/advisor.js` |
| Shared | Router, URL-hash state, context bar, chart helpers, ECharts (vendored) | `app.js`, `js/core.js`, `index.html`, `style.css`, `vendor/echarts.min.js` |

### 4.2 API routes (`app/server.py`; all GET, read-only)

| Path | What it returns | Behind it |
|---|---|---|
| `/` | The dashboard page | `app/static/index.html` (static files mounted at `/static`) |
| `/api/health` | `{"ok": true}`; Docker health check | `health` |
| `/api/meta` | Systems, time ranges, categories, replay metadata | `store.meta` |
| `/api/activity` | Line counts per bin for a window | `store.activity` |
| `/api/groups` | Correlated (C3) groups of a window | `store.group_list` |
| `/api/group` | One group's detail | `store.group_detail` |
| `/api/risk_series` | Forecast over a window | `store.risk_series` |
| `/api/risk_at` | One forecast with tier, drivers, patterns, confidence | `store.risk_at` |
| `/api/template_series` | One template's counts around a time | `store.template_series` |
| `/api/line` | One raw log line (label hidden in replay) | `store.raw_line` |
| `/api/actions` | Candidate actions | `store.actions` |
| `/api/evidence_graph` | Services → categories → nodes graph of a group | `store.evidence_graph` |
| `/api/risk_brief` | Forecast at every horizon | `store.risk_brief` |
| `/api/service_health` | Service health at the replay time | `store.service_health` |
| `/api/agents` | The six agents with role and tools | `DAY1_AGENTS` + `pipeline.catalog` + `advisor.catalog_entry` |
| `/api/agents/run` | One agent, or the whole pipeline (`agent=pipeline`) | `pipeline.run_agent`, `pipeline.run_pipeline` |
| `/api/anomaly_models` | The anomaly models for the Model menu | `store.anomaly_models` |
| `/api/anomalies` | Regions with Skeptic verdicts | `store.anomalies` + `skeptic.review` |
| `/api/hadoop` | Hadoop root-cause results | `store.hadoop` |
| `/api/evaluation` | Saved evaluation results | `store.evaluation` |
| `/api/folds` | Train / validation / test windows of the rolling folds | `store.replay` |
| `/api/pr_curve` | Precision-recall curve of one model | `store.pr_curve` |
| `/api/node_watchlist` | Top nodes for the next 24 h (BGL) | `store.node_watchlist` |
| `/api/pattern_warnings` | Active pattern warnings (BGL) | `store.pattern_warnings` |
| `/api/advisor/ask` | A checked answer to one question (BGL) | `precompute.lookup`, then `advisor.graph.ask` |
| `/api/advisor/suggest` | Three to five suggested questions | `advisor.graph.suggest` |

FastAPI also serves `/api/docs` and `/api/openapi.json`.

## 5. Data and artifacts

### 5.1 `bundle/` (the data the server reads)

| Folder | Contents |
|---|---|
| `bundle/ui/` | Per system: activity, detector scores (+ meta), forecast replay per horizon H30/H60/H120/H360 (+ meta), streams and stream bins (+ meta), raw-line index; BGL only: `bgl_noderisk_top.parquet`, `bgl_pattern_triggers.parquet` |
| `bundle/templates/` | `bgl.parquet`, `thunderbird.parquet` (templates), `bgl_emb.npy` (BGL template embeddings) |
| `bundle/bins/` | `<system>_tpl.parquet` (count per template per bin), `<system>_stats.parquet` (per-bin statistics) |
| `bundle/features/` | `<system>_samples.parquet`, `<system>_semvec.npz`, `<system>_onsets.npy` (feature rows for explanations) |

`LP2_DATA` overrides the data folder; otherwise the code uses `../data/day2` if present, else `bundle/`
(`lp2/common.py`). `scripts/make_bundle.py` copies the files above out of the full data. Size: 246 MB
(`docs/DEPLOY.md`).

### 5.2 `models/` (from `models/README.md`)

| Pattern | What |
|---|---|
| `final_<system>_<model>_H<min>.pkl` | Final LightGBM models (M5s, M6) per horizon, trained on all labelled data (`lp2.serve train`) |
| `final_transfer_bgl_to_thunderbird_*.pkl` | M5s trained on BGL for use on Thunderbird |
| `folds/<system>_M5s_lgbm_US_H<min>_f<k>.pkl` | One model per rolling fold with its PCA, Platt calibrator and thresholds; the dashboard's forecasts and explanations use these (`lp2.uidata folds`) |
| `indomain_bgl/`, `cross_*/` | LightGBM boosters (text) per model, horizon and seed (`lp2.experiments indomain / cross`) |
| `scores_rolling*_<system>_H<min>.npz` | Out-of-sample scores of every model on the rolling folds (PR curves, significance, the Correlation Agent's transformer scores) |
| `scores_cross_*`, `scores_indomain_*` | Scores of the transfer and in-domain experiments |
| `detect_<system>.npz` | Per-bin test scores of detectors D0–D6 (`lp2.detect`) |
| `noderisk_bgl.pkl` | The node-watchlist logistic regression (`lp2/noderisk.py`) |

The GRU and cross-attention models were kept in memory only; their scores are saved. Size: 50 MB (`docs/DEPLOY.md`).

### 5.3 `reports/` (JSON results)

| Files | What | Written by | Read by |
|---|---|---|---|
| `ingest_*`, `semantic_*`, `bins_*` | Pipeline counts | `lp2.ingest`, `lp2.semantic`, `lp2.bins` | `app/day1_doc.py` → DAY1.md; RESULTS.md |
| `features_*` (and `features_bgl_drop30s0..2`) | Samples, incidents, period split, feature counts (drop: 30% of templates hidden) | `lp2.features` | `lp2/detect.py`, `lp2/noderisk.py`, `lp2/patterns.py`, `app/skeptic_report.py`, RESULTS.md |
| `detect_*` | Detector AP and ROC AUC | `lp2.detect` | `store.anomaly_models`, Evaluation > Detection, DAY1.md |
| `day1_skeptic_bgl` | Skeptic before/after | `app/skeptic_report.py` | DAY1.md |
| `pred_rolling_*`, `pred_rolling_ens_*`, `pred_rolling_neural*_*`, `pred_rolling_aux_*`, `pred_indomain_bgl`, `pred_cross_*`, `pred_l3_templates` | Forecast experiments | `lp2.experiments`, `lp2.neural` | `store.evaluation` (Evaluation > Prediction, Transfer), RESULTS.md, PREDICTION.md |
| `significance_*` | Paired bootstrap against the strongest baseline | `lp2.significance` | Evaluation > Prediction, PREDICTION.md |
| `bytype_*` | Recall per incident type | `lp2.bytype` | RESULTS.md, PREDICTION.md |
| `replay_*_H*` | Risk over the test period | `lp2.replay` | `lp2/demo_cases.py`, `lp2/charts.py` |
| `demo_cases` | Warned, missed and false-alarm cases | `lp2.demo_cases` | Advisor passages, scripts, PREDICTION.md |
| `incidents_*`, `correlation_*` | Incident timelines; grouping scores | `lp2.correlate` | Advisor passages; Evaluation > Correlation |
| `correlation_handcheck` | Five hand-checked investigations | `scripts/correlation_handcheck.py` | explain/correlation.md |
| `noderisk_bgl`, `patterns_bgl` | Watchlist and pattern-warning reports | `lp2.noderisk`, `lp2.patterns` | `store.node_watchlist`, explain/prediction.md |
| `prediction_runs_bgl` | Prediction Agent at four replay times | `scripts/prediction_runs_bgl.py` | PREDICTION.md |
| `advisor_eval` | Advisor evaluation | `app/advisor/eval.py` | explain/advisor.md |
| `rootcause_hadoop` | Hadoop root cause | `lp2.rootcause` | `store.hadoop` (Evaluation > Root cause) |
| `snapshot_build2` | Snapshot of prediction outputs | `scripts/snapshot_build2.py` | `--check` |

### 5.4 `playbook/`

`playbook.yaml` (entries with pattern, category, component, checks, steps, approval tags, `reviewed` flag; written
by `scripts/make_playbook.py`), `playbook_emb.npz` (pattern embeddings, `scripts/embed_playbook.py`),
`validation.csv` (20 predicted incidents waiting for a person's `correct_entry`).

## 6. Path of everything (code map)

**Top level.** `README.md` (front door), `requirements-serve.txt` (pinned server libraries), `Dockerfile`,
`docker-compose.yml`, `.dockerignore`, `.gitignore` (ignores `.env`), `.gitattributes` (models and bundle byte for
byte).

### `app/`

| Path | What it does |
|---|---|
| `app/__init__.py` | Package marker |
| `app/server.py` | FastAPI server, GET-only routes (section 4.2), warms tables and the pipeline at start-up |
| `app/store.py` | Read-only data access, cut at `asof`: activity, groups, evidence graph, anomalies, forecasts, tiers, actions, service health, watchlist |
| `app/skeptic.py` | The Skeptic: four checks and the verdict per region |
| `app/skeptic_report.py` | Scores the Skeptic on the test period; the only Skeptic code that reads labels |
| `app/day1_doc.py` | Writes `docs/DAY1.md` from the saved reports |
| `app/llm.py` | The one language-model client (Groq, or Gemini when only a Gemini key is set) |
| `app/agents/base.py` | Common agent shape: `Ctx`, tool-call trace `Run` |
| `app/agents/pipeline.py` | The LangGraph pipeline, `run_pipeline`, `run_agent`, `catalog` |
| `app/agents/correlation.py` | Original Correlation Agent; answers when the investigation fails |
| `app/agents/prediction.py` | Prediction Agent |
| `app/agents/recommendation.py` | Recommendation Agent |
| `app/agents/investigation/__init__.py` | Correlation investigation entry: `run`, `result_from_state`, `_fallback` |
| `app/agents/investigation/config.py` | Every limit, weight and threshold of the investigation |
| `app/agents/investigation/controller.py` | Rule controller |
| `app/agents/investigation/llm_controller.py` | Language-model controller through `app/llm.py` |
| `app/agents/investigation/graph.py` | The investigation as a LangGraph graph |
| `app/agents/investigation/tools.py` | Read-only tools with cache and time fence |
| `app/agents/investigation/ranking.py` | Deterministic root-cause ranking |
| `app/agents/investigation/report.py` | Evidence selection and the final report |
| `app/agents/correlation_langgraph/__init__.py`, `tools.py` | Alternative LangGraph Correlation Agent, kept as reference code; nothing in the app imports it |
| `app/recommend/__init__.py` | Package: matcher and card builder |
| `app/recommend/card.py` | Fixed-format card per issue |
| `app/recommend/match.py` | Playbook matcher |
| `app/recommend/first_warning.py` | When the forecast first warned, and which actions the cards listed then |
| `app/advisor/__init__.py` | Advisor catalog entry |
| `app/advisor/casefile.py` | Case file of evidence items with stable IDs |
| `app/advisor/evidence.py` | Item shape, confidence scale, formatting |
| `app/advisor/intents.py` | Keyword routing to 8 intents, focus resolution |
| `app/advisor/tools.py` | `compare_to_normal`, `similar_incidents`, `search_logs` |
| `app/advisor/index.py` | Builds the passage store `passages.json` |
| `app/advisor/search.py` | Hand-written BM25 ranking |
| `app/advisor/templates.py` | Template answers (rules path) |
| `app/advisor/model.py` | Language-model path of route and compose |
| `app/advisor/checker.py` | The checker |
| `app/advisor/graph.py` | The Advisor's LangGraph graph, `ask`, `suggest` |
| `app/advisor/suggest.py` | Suggested questions from the case file |
| `app/advisor/eval.py`, `eval_questions.yaml` | Evaluation; writes `reports/advisor_eval.json` |
| `app/advisor/precompute.py`, `precomputed.json` | Stored checked answers for the demo moments |
| `app/advisor/passages.json` | The retrieval passages |
| `app/static/` | Front end (section 4.1) |

### `lp2/` (offline pipeline and shared code; descriptions from each module's docstring)

| Path | What it does |
|---|---|
| `lp2/__init__.py` | Package marker |
| `lp2/common.py` | Paths (`LP2_DATA`, bundle fallback, `REPORTS`, `MODELS`) and process setup |
| `lp2/textnorm.py` | Turns one raw line into (label, timestamp, node, template); lexical severity |
| `lp2/ingest.py` | Streams a raw log into per-line parquet parts plus a template table |
| `lp2/semantic.py` | One MiniLM embedding and one universal category per template |
| `lp2/bins.py` | Aggregates per-line events into 5-minute bins with DuckDB |
| `lp2/features.py` | Prediction samples: one per bin, features from the hour before, targets after; incidents are bursts of at least 10 alert lines with no 30-min gap |
| `lp2/data.py` | Loads samples and builds feature matrices for named feature sets (U, S, US, …) |
| `lp2/detect.py` | Label-free anomaly detection per bin (D0–D6) |
| `lp2/models.py` | Baselines (B0 persistence, B1 error rate, B2 novelty) and learned models (M3–M6, A1) |
| `lp2/neural.py` | GRU and cross-attention sequence models over the last 2 hours of bins |
| `lp2/experiments.py` | Prediction experiments (in-domain, cross-system, rolling, unseen templates) |
| `lp2/metrics.py` | Incident-level metrics: alarm episodes, recall at a false-alarm budget, lead time |
| `lp2/significance.py` | Paired bootstrap significance against the strongest baseline |
| `lp2/bytype.py` | Recall per alert label |
| `lp2/replay.py` | Replay data from the pooled out-of-sample predictions |
| `lp2/demo_cases.py` | Picks warned, missed and false-alarm demo cases with risk cards |
| `lp2/correlate.py` | Correlates error events into incidents and timelines without labels |
| `lp2/groups.py` | C3 grouping on streams, keeping the merge edges for the UI |
| `lp2/rootcause.py` | Hadoop root-cause classification (55 applications) |
| `lp2/serve.py` | Final deployable predictors: train, then risk at a time |
| `lp2/tools.py` | Read-only tools built from measured artefacts; none calls a language model |
| `lp2/playbook.py` | Actions per category, plain names of features, risk patterns, service map |
| `lp2/uidata.py` | Precomputed dashboard tables: activity, streams, folds, raw lines, detectors |
| `lp2/noderisk.py` | BGL node watchlist |
| `lp2/patterns.py` | BGL pattern warnings |
| `lp2/charts.py` | Static PNG charts into `docs/img/` |
| `lp2/report.py` | Collects every report into `docs/RESULTS.md` |

### `scripts/`

| Path | What it does |
|---|---|
| `scripts/make_bundle.py` | Copies the files the dashboard reads into `bundle/` |
| `scripts/export_graphs.py` | Writes `docs/graphs.md` from the compiled graphs |
| `scripts/make_playbook.py` | Writes `playbook/playbook.yaml` |
| `scripts/embed_playbook.py` | Embeds each playbook pattern once (needs sentence-transformers) |
| `scripts/make_playbook_validation.py` | Writes `playbook/validation.csv` |
| `scripts/playbook_match_rate.py` | Scores the matcher against a person's answers in `validation.csv` |
| `scripts/correlation_handcheck.py` | Writes `reports/correlation_handcheck.json` |
| `scripts/prediction_runs_bgl.py` | Writes `reports/prediction_runs_bgl.json` |
| `scripts/snapshot_advisor.py`, `snapshot_build2.py`, `snapshot_correlation.py`, `snapshot_recommendation.py` | Snapshots that prove a readability change changed no output |
| `scripts/ui_smoke.py` | Browser smoke test of the demo route (Playwright, Chrome) |
| `scripts/correlation_tab_smoke.py` | Browser smoke test of the Correlation tab |
| `scripts/ui_chain.sh` | Precomputes streams, fold replay and raw lines (Windows paths) |
| `scripts/tb_chain.sh` | Thunderbird after ingest: semantic, bins, features |

### `tests/`

| Path | What it checks |
|---|---|
| `tests/conftest.py` | Removes the language-model keys for every test |
| `tests/test_skeptic.py` | No check reads data after `asof`; rhythm from training bins only; verdict rule for every combination |
| `tests/test_ui_backend.py` | Replay never leaks the future; explanations use the replay model; labels hidden; API answers |
| `tests/test_investigation.py` | Correlation investigation: time fence, loop bound, routing, ranking, report shape |
| `tests/test_noderisk.py` | Watchlist features never see the future; labels are never features |
| `tests/test_patterns.py` | Pattern cases counted as defined; only triggers at or before `asof` |
| `tests/test_recommend_cards.py` | Playbook rules, matcher, card fields, actions only from the playbook, nothing after `asof` |
| `tests/test_advisor.py` | Citations before `asof`, checker failures, out-of-scope answer, routes without a key, mocked model path |
| `tests/test_llm.py` | Language-model client: provider choice, call cap, parsing, failures; no network |
| `tests/test_metrics_features.py` | Windows look backwards, onsets, incidents, alarm episodes, budget thresholds, stream merge |
| `tests/test_models_splits.py` | Splits and rolling folds never train on the future; neural shapes (needs torch) |
| `tests/test_textnorm_semantic.py` | Masking, stable template IDs, header parsing, text-only severity |
| `tests/test_playbook_serve.py` | Every category has an action; plain-language features; risk answer shape |
| `tests/test_ensemble_tools_report.py` | Rank-average ensemble, readable drivers, tools return measured numbers, report builds |

## 7. How to run

**Linux.** From the repo root:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements-serve.txt
LP2_DATA=$PWD/bundle python -m uvicorn app.server:app --port 8802      # open http://127.0.0.1:8802
```

The dashboard opens on Thunderbird; pick BGL in the Dataset menu.

**Docker.** `docker compose up --build`, then open http://localhost:8802. The image holds code, reports, playbook
and models; `bundle/` is mounted read-only at `/app/data/day2` (`docker-compose.yml`, `docs/DEPLOY.md`).

**Tests.** `pip install pytest httpx duckdb`, then `LP2_DATA=$PWD/bundle python -m pytest tests`: 169 passed,
1 skipped without torch (integrator check; `tests/test_models_splits.py` needs torch).

**Language model (optional).** Set `GROQ_API_KEY` (or `GEMINI_API_KEY` when Groq is not set) in the shell or in a
git-ignored `.env` at the repo root; `LLM_MODEL` and `LLM_MAX_CALLS` (default 200) are optional (`app/llm.py`,
`docs/ADVISOR_ARCHITECTURE.md` section 6). Without a key, the Correlation Agent uses its rule controller and the
Advisor its templates; Prediction and Recommendation never call a model.

**Demo route** ([DEMO.md](DEMO.md)), BGL, 2005-11-25:
1. Overview at 08:45 (`t=1132908300`), 1 h before the incident: D6 shades two anomalies; click one to see the Skeptic's rejection and notes.
2. Prediction tab at 08:45: Medium risk (0.14) within 2 h; 12% of 3,028 past Medium forecasts were followed by an incident, against 7% for all moments.
3. Step to 09:55 (`t=1132912500`), 8 min after the 09:47 onset: Correlation names network errors (Medium, score 0.59), first seen on R27-M0; click a line to show the raw log line.
4. Recommendation tab: ordered steps, "needs approval" tags, priority and why. LogPulse never executes an action.
5. Advisor: "What's with your logs?" ("checked: 5 of 5 claims backed"), a citation opening its tab, "Why is CPU high?" answered honestly, and "How the Advisor worked".
6. Evaluation: at 2 h, 22 of 117 BGL incidents warned at the alarm line.

## 8. Honest limits and reviewer questions

Merged from the "questions a reviewer might ask" sections of `docs/explain/*.md`, plus integrator checks.

**Detectors and Skeptic**
- *Is the default detector chosen fairly?* No. D6 was picked on test-period AP (0.857, `reports/detect_bgl.json`). On the validation period D0 would win, AP 0.315 against 0.219 for D6 (integrator check). D0 does not flag the warned demo incident APPTO of 2005-11-21 20:20 (integrator check; incident in `reports/demo_cases.json`).
- *Are all detectors label-free?* D0–D4 are. D5 and D6 are fitted on training bins without alerts: labels choose their training data, never their inputs (`docs/DAY1.md`).
- *Does the Skeptic help?* It raises the alert share of flagged bins from 74.4% to 90.8% and lowers incidents caught from 64 to 37 of 69 (`reports/day1_skeptic_bgl.json`).

**Correlation** (`docs/explain/correlation.md`)
- *Is the named root cause right?* Not measured: BGL has no root-cause labels. Of five hand-checked drafts, three plausible (one only weakly), one doubtful, one about a different incident; a person still has to review them.
- *Is it agentic when the rules run?* Without a key, no: the rules decide with the same tools and limits. With a key the model picks tools, regions and when to stop; the trace marks each step `groq` or `rule`.
- *Can the model invent facts?* It only chooses actions and never writes the report; an invalid decision is replaced by the rule controller's.
- *Future or labels?* Every tool clips to `asof` (tested on real BGL tables); the label field in the score files is never read.
- *Where do the weights 0.35 / 0.25 / 0.20 / 0.20 come from?* Chosen by hand in the plan; no labels to fit them.
- *What does the transformer add?* Nothing in the five cases: no alarm near any of them.
- *What does "High confidence" mean?* Score at least 0.70, margin at least 0.15, no strong contradiction. Not a probability.
- *Why did it name an earlier incident's category?* Precursor initiators get full "first" credit, which can over-rank them (case 4).
- *Does log text reach the model?* No: counts, categories, times, node names and line numbers only (tested).
- *Can it run forever or cost a lot?* No: 6 steps or two idle steps, 100 h look-back, 200 calls per server start, rules after one failure. If it crashes, the original agent answers.

**Prediction** (`docs/explain/prediction.md`, `docs/PREDICTION.md`)
- *How good is the forecast?* Weak. At 2 h the AP is 0.103 against a base rate of 0.074, and 22 of 117 incidents were warned at 1 false alarm per day (`reports/pred_rolling_bgl.json`). It does not beat `B2_novelty` on recall at any horizon.
- *Is High better than Medium?* Not for the system forecast (11.57% vs 11.76% at 2 h), not for the watchlist on test (43.5% vs 45.7%); it is on validation (7.8% vs 3.8%). Tiers are a watch budget, not a calibrated probability.
- *Why is the watchlist test so much better than validation?* Two large alert waves in test; read validation (6.7% against 2.1% random) as the honest number.
- *Are labels used as inputs?* No, but every BGL alert line has level FATAL or FAILURE, so counting such lines is close to counting past alerts; the watchlist leans on alert persistence (56.1% on test against 9.0% on validation, `reports/noderisk_bgl.json`).
- *Did you tune on test?* No: feature sets compared on validation only; test scored afterwards.
- *Are the plain-English reasons causal?* No; they describe what pushed this model's score up.
- *Are pattern warnings useful?* As built they confirm a node failure seconds before its alert line: little lead time.
- *Why logistic regression for nodes?* Every reason is exactly coefficient × standardised value; LightGBM for nodes was out of scope.

**Recommendation** (`docs/explain/recommendation.md`)
- *Can LogPulse act by itself?* No. Every route is read-only; draining, restarting, isolating, failing over and rerouting are tagged "needs approval".
- *Could a card invent an action?* No: actions are copied from the matched entry, and a test checks every one against the file.
- *How accurate is the matcher?* Not known yet; the 20-case validation file waits for the team.
- *Why not rely on embedding similarity?* A template and its own category's pattern score about 0.3; at a 0.35 threshold, 45% of comparable cards fell back.
- *Is the 50% bar for "act" arbitrary?* Yes, a policy choice; BGL's best tier is at 25%, so forecast-only cards say "monitor and verify".
- *Who wrote the playbook?* Four entries by the team; the rest generated and not reviewed.
- *Does "time to failure" say when?* No: the shortest horizon at High (else Medium), labelled an estimate.

**Advisor** (`docs/explain/advisor.md`)
- *Can it make up a number?* The checker blocks a number, node, time or line reference not in the cited evidence. It checks tokens, not meaning: a sentence can cite the right numbers and still mislead.
- *What does the model see?* Evidence item sentences and passages only; quoted templates masked; no raw log line (tested).
- *Without a key or under a rate limit?* Templates answer, marked "by rules"; the trace says why.
- *Why keyword routing?* Predictable and free; the model misrouted "What's with your logs?" in a live test.
- *Why is the root cause "likely"?* It is an association; the checker rejects a sentence stating it as proven.
- *Does it execute anything?* No; out-of-scope requests get a fixed answer saying LogPulse never acts.
- *How fast?* About 3 s for the first question at a moment, then milliseconds on rules and about 3 s on the model.

## 9. Documentation index

| Doc | What it covers |
|---|---|
| [../README.md](../README.md) | Front door: quick start, agents, graphs, headline results |
| [DAY1.md](DAY1.md) | Raw line to checked anomaly: parsing, detectors, Skeptic (generated by `python -m app.day1_doc`) |
| [DEMO.md](DEMO.md) | Five-minute BGL demo route |
| [DASHBOARD.md](DASHBOARD.md) | Dashboard pages, honesty rules and their tests (written before the Advisor; Windows run commands) |
| [DEPLOY.md](DEPLOY.md) | Docker, the data the server reads, the bundle |
| [PREDICTION.md](PREDICTION.md) | Forecast, risk patterns and tiers mapped to code, BGL numbers, weaknesses |
| [explain/correlation.md](explain/correlation.md) | Correlation Agent |
| [explain/prediction.md](explain/prediction.md) | Prediction Agent: forecast, watchlist, pattern warnings |
| [explain/recommendation.md](explain/recommendation.md) | Recommendation Agent: playbook, matcher, cards |
| [explain/advisor.md](explain/advisor.md) | Advisor Agent |
| [ADVISOR_ARCHITECTURE.md](ADVISOR_ARCHITECTURE.md) | Whole system, Advisor in depth, tools and why, file:line map |
| [graphs.md](graphs.md) | The two LangGraph drawings (`python scripts/export_graphs.py`) |
| [RESULTS.md](RESULTS.md) | Every measured number (`python -m lp2.report`), including earlier Thunderbird and Hadoop results |
| [COVERAGE.md](COVERAGE.md) | The brief's checklist before integration; some gaps listed there are closed since |
| [../models/README.md](../models/README.md) | Trained model files |
| `img/` | Charts from `python -m lp2.charts` (not linked from any committed doc) |
