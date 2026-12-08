# LogPulse Day 2 dashboard

A read-only console over the Day 2 analytics.

- **Home:** one plot of the logs with the anomalies of a chosen model marked on it.
- **Agents:** three standalone agents (Correlation, Prediction, Recommendation) that explain a marked region or anomaly.
- **Evaluation:** the evaluation results.

It looks and feels like the Day 1 dashboard. Every number comes from the saved data and reports; nothing is typed in by hand. The natural-language Advisor is the next build. Docker: see `docs/DEPLOY.md`.

## Run it

```bash
cd E:/BOASH/logpulse/day2
../.venv/Scripts/python.exe -m uvicorn app.server:app --port 8802
# open http://127.0.0.1:8802
```

One-off precompute (already done; rerun only if the Day 2 data changes):

```bash
bash scripts/ui_chain.sh                                     # streams, fold replay, raw source lines
../.venv/Scripts/python.exe -m lp2.uidata activity bgl thunderbird
../.venv/Scripts/python.exe -m lp2.uidata detectors bgl thunderbird   # anomaly scores for every bin (20 s)
```

## How it works

**Top bar.**
- Dataset: BGL, Thunderbird or Hadoop. Hadoop has only root-cause data, so it opens Evaluation.
- **Model** (on Home): which model marks the anomalies.
- Replay controls: play, step and speed, a time slider, and the forecast horizon.

The app always replays. Every view shows only what was known at the replay time.

**Home.** One plot: error-like lines per 5 minutes (teal) and all lines (gray), log scale.
- Shaded red regions are the anomalies of the selected model. The three strongest are labelled (`Anomaly ×69` = 69 times the median of the view).
- Changing the model changes the regions:

  | Model group | Models | What a region is |
  |---|---|---|
  | Detect | the seven label-free detectors D0–D6 (best by average precision is starred) | a run of 5-minute bins scoring above the detector's threshold |
  | Predict | M5s forecast alarms | an alarm episode |
  | Correlate | C3 groups | the largest correlated error groups |

- **Click an anomaly, or drag across the plot to mark a region:** a menu offers the three agents, or all three in order. Picking one opens its tab on that region.
- Optional: the labelled incidents (benchmark alerts) once the replay has passed them.

**Agents.** Three cards in pipeline order; each card is a tab. On open, the LangGraph pipeline runs on the region. With no region marked, it uses the 6 h before the replay time. Every tab shows the agent's headline and findings, its own view, and "How the agent worked": every tool call with its arguments, result and time. "Run alone" re-runs one agent without the others' results.

| Tab | Shows |
|---|---|
| Correlation | Incident cards: impact, time, nodes, the category that came first. **Evidence graph**: services → error categories (earliest at the top) → busiest nodes, with red arrows where one category preceded another on the same node; the root-cause candidate is ringed, its reasons and first raw line beside it. **Timeline**: one row per node, a tick per 5 minutes; click a tick for the raw log line. **Context**: services, dependencies, host groups or racks, environment; version is "not recorded". Unhealthy services. |
| Prediction | Risk chart over the region and the horizon before it, with High/Medium thresholds per fold, alarms, labelled onsets and "warned N min ahead". Risk card: tier, probability, measured confidence, risk patterns, model and fold, consistency check. **Time to incident**: tier and probability at 30 min, 1 h, 2 h and 6 h. Top Shapley contributors. Log evidence: messages above their usual rate; click one for its first raw line. |
| Recommendation | Ranked action cards, each with: priority, next best action, **confidence** (measured: share of past forecasts at this tier that were followed by an incident), **impact** (High/Medium/Low from scope and severity, inherited from the incident when this category came first in it), **expected recovery** (median and 75th percentile duration of past runs of this category before now), why, a checklist kept in the browser, and the playbook detail. |

**Evaluation.** Five tabs, all read from the report JSONs:
- **Prediction:** average precision against the base rate, incidents warned at 1 false alarm/day, PR curve, and a table with significance tests.
- **Detection:** the detectors behind the Home plot.
- **Correlation**
- **Transfer**
- **Root cause:** Hadoop confusion matrix.

## Honesty rules (and where they are tested)

- **Replay never shows the future.**
  - Groups are recomputed from streams cut at the replay time.
  - Anomalies, alarms and onsets appear only once they have been passed.
  - The benchmark label field of raw lines is hidden.

  Tests: `test_replay_groups_use_only_the_past`, `test_activity_and_risk_respect_cursor`, `test_anomalies_respect_the_cursor`, `test_raw_line_hides_label_in_replay`.
- **Forecast and explanation share the model.** Fold models are kept. Every explanation recomputes the score and checks it against the replay row (`test_explanation_uses_the_replay_model`).
- **Anomaly scores reproduce the published detectors.** On the test period, every bin matches `detect_<system>.npz` (`test_detector_scores_match_published`). Thresholds are label-free: the 95th percentile of each detector's scores on the training bins.
- **Confidence is measured, not invented.** A tier's confidence is the replay's hit rate at that tier (`test_tier_confidence_is_the_replay_hit_rate`). The multi-horizon view equals the replay rows (`test_risk_brief_matches_replay_rows`).
- **Agents end to end.** All three agents answer, see nothing after the replay time, and pass evidence on (`test_agent_pipeline_end_to_end`).
- **Missing data stays missing.** CPU, memory, latency and versions are not in these logs; the UI says so. Root-cause candidates are labelled as a temporal-precedence heuristic.

## Forecast replay reproduces the published results

`lp2/uidata.py folds` retrains the M5s model of each of the 5 rolling folds exactly as the evaluation did. It keeps each fold model, its Platt calibrator and its validation thresholds.

| System | Horizon | Recall at 1 FA/day (replay / published) | FA/day | AP (replay / published) |
|---|---|---|---|---|
| BGL | 30 min | 0.068 / 0.068 | 1.14 | 0.025 / 0.027 |
| BGL | 1 h | 0.137 / 0.137 | 0.95 | 0.052 / 0.053 |
| BGL | 2 h | 0.188 / 0.188 | 0.79 | 0.103 / 0.103 |
| BGL | 6 h | 0.299 / 0.299 | 1.07 | 0.217 / 0.227 |
| Thunderbird | 30 min | 0.084 / 0.084 | 1.21 | 0.037 / 0.036 |
| Thunderbird | 1 h | 0.120 / 0.120 | 1.00 | 0.074 / 0.075 |
| Thunderbird | 2 h | 0.175 / 0.175 | 0.93 | 0.146 / 0.139 |
| Thunderbird | 6 h | 0.476 / 0.476 | 1.09 | 0.304 / 0.306 |

AP differs slightly because the published run used isotonic calibration and the replay uses Platt scaling. Ranking, alarms and recall are identical.

Measured confidence at 2 h (share of samples at that tier followed by an incident):
- **BGL:** High 12%, Medium 12%, Low 7%, against 7% overall.
- **Thunderbird:** High 18%, Medium 16%, Low 11%, against 12% overall.

The tiers carry signal, but most alarms are not followed by an incident. The UI shows these numbers instead of a vague "high confidence".

## Correlation streams

`uidata streams` keeps every C3 stream (one entity's run of one category, gap ≤ 30 min) with its 5-minute bins. It reproduces the published group counts:
- BGL: 3,460 against 3,460.
- Thunderbird, last 48 days: 3,757 against 3,756 (the one-group difference comes from tie order).

| | BGL | Thunderbird |
|---|---|---|
| error-like lines (chronic background removed) | 882,425 | 31,531,052 |
| streams | 57,074 | 1,464,399 |
| stream × 5-min bins | 75,126 | 3,065,773 |

## Tests

`pytest tests` gives 47 passed (19 for the dashboard and agents). `scripts/ui_smoke.py` drives Chrome through the demo route: model switch, anomaly click, region drag, every agent tab, run alone, replay step, BGL, every Evaluation tab. It checks 17 screens and reports no JavaScript errors, failed API calls or missing elements.

## Known limitations

- Correlated groups are computed for views of 14 days or less. Busy Thunderbird periods chain into large groups; that is how the C3 rules behave, and it is labelled as association, not cause.
- The kNN detectors (D4, D6) flag 22–28% of all bins outside their training period on Thunderbird: the training period was quieter. The plot shows what each detector says; the Evaluation page shows how good each one is.
- Raw text is indexed only for the lines the UI links to (first lines of streams, stream bins, templates and onsets).
- The forecast is system-level: will a new incident start within the horizon? It does not give a node or a fault type.
- Expected recovery measures how long past error runs of that category lasted on one node. It describes the past and does not promise anything for the current case.

## Five-minute demo route

1. **0:00 Home, Thunderbird, Apr 3 20:30, model D0 (best).** Three anomalies are shaded; the latest, ×51, is still rising at "now". Switch the model to C3 groups, then to D6, to show the regions change.
2. **0:45 Click the latest anomaly and choose All three, in order.**
   - **Correlation tab:** process crashes on 966 nodes, with network errors first (on dn898, 3 min earlier). They preceded crashes on the same node 255 times. Context: Linux kernel and PBS daemons; depends on interconnect and scheduler; host groups cn* and bn*.
   - Switch to **Timeline** and click a tick to show a raw line.
3. **2:00 Prediction tab.**
   - **Risk:** the highest forecast in the region and the horizon before it, with tier, probability and measured confidence (for example, High forecasts at 2 h were followed by an incident 18% of the time, against 12% overall).
   - **Time to incident:** the same question at 30 min, 1 h, 2 h and 6 h.
   - **Patterns:** resource saturation and storage trouble.
   - Show the contributors and the log evidence.
   - Step the replay past 23:13: the labelled onset appears with "warned 119 min ahead".
4. **3:15 Recommendation tab.** The first action, "fail over or reset the affected link", is ranked first because network errors came first in the 966-node incident. It shows confidence, impact (High, 966 nodes, inherited) and typical recovery. Tick a checklist item.
5. **4:00 Evaluation.** Detection, the models behind the plot. Prediction: average precision and incidents warned against the rules. Transfer: BGL → Thunderbird.
6. **4:40 Close.** What comes next (the natural-language Advisor) and Docker (`docs/DEPLOY.md`).

## Files

- **Server:** `app/server.py` (FastAPI, GET only) and `app/store.py` (data access, as-of grouping, risk explanation, patterns, confidence, impact, recovery, service health, evidence graph, anomalies).
- **Agents:** `app/agents/` contains `base.py`, `correlation.py`, `prediction.py`, `recommendation.py` and `pipeline.py` (the LangGraph graph).
- **Front end:** `app/static/` contains `index.html`, `style.css` and `app.js` (router), plus `js/core.js`, `js/home.js`, `js/agents.js` and `js/evaluation.js`. ECharts is vendored (Apache-2.0).
- **Shared code:** `lp2/groups.py` (C3 merge with links), `lp2/uidata.py` (precompute: activity, streams, folds, raw lines, detectors) and `lp2/playbook.py` (actions, next best actions, short labels, risk patterns, service map).
- **Scripts:** `scripts/ui_chain.sh`, `scripts/ui_smoke.py`, `scripts/make_bundle.py`.
- **Tests:** `tests/test_ui_backend.py`.
- **Docker:** `Dockerfile`, `docker-compose.yml`, `requirements-serve.txt`.
