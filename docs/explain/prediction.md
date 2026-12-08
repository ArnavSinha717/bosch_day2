# Prediction: system forecast, node watchlist and pattern warnings (BGL)

## 1. What it does

At any replay time, the Prediction Agent says how likely a new incident is within 30 minutes to 6 hours. It gives that risk as High, Medium or Low, says how often past forecasts at that tier came true, and names the patterns behind the score. For BGL it also lists the ten nodes most likely to log an alert in the next 24 hours (the node watchlist). It warns when a node shows an error category that has usually been followed by a specific alert within 30 minutes (pattern warnings). Everything is computed from log lines up to the replay time; the benchmark labels are used only to train and to measure.

## 2. The flow

| Step | What happens | File: function |
|---|---|---|
| 1 | System forecast: one LightGBM model per horizon, trained in rolling folds, served with a calibrator and tier cut-offs (reused, not built here) | `lp2/experiments.py: run_rolling`, `lp2/uidata.py: folds` |
| 2 | Per-line events reduced to one row per (node, hour) with counts | `lp2/noderisk.py: load, node_hour_sql, NodeHours` |
| 3 | Twelve features per node and hour, from lines at or before that hour | `NodeHours.features` |
| 4 | Three candidate logistic regressions fitted on a fixed 3 M-row sample of training hours | `training_sample, fit_logreg` |
| 5 | Validation and test scored; the candidate is chosen on validation only | `score_after_training, compare_rankers, choose` |
| 6 | Tier cut-offs set on validation, hit rates measured on test; model, table and report written | `finish_model, watchlist_table, build_report` |
| 7 | Error-then-alert pairs counted on training, kept on validation, measured on test; label-free trigger table written | `lp2/patterns.py: run, pair_stats, keep` |
| 8 | Per request: forecast with Shapley drivers, patterns and confidence; every horizon; chart series; watchlist; warnings | `app/store.py: risk_at, risk_brief, risk_series, node_watchlist, pattern_warnings` |
| 9 | The agent calls those five tools (each call traced), then builds the headline, findings, output and evidence | `app/agents/prediction.py: run` |
| 10 | Routes and the Prediction tab | `app/server.py` (`/api/risk_at`, `/api/risk_brief`, `/api/risk_series`, `/api/node_watchlist`, `/api/pattern_warnings`, `/api/agents/run`), `app/static/js/agents.js: detailPrediction, watchlistPanel, patternPanel` |

The agent runs alone or in the LangGraph pipeline between the Correlation and Recommendation agents (`app/agents/pipeline.py`).

## 3. What it reads and what it hands on

**Reads.**
- From the data bundle: the replay tables and fold models, `ui/bgl_noderisk_top.parquet` and `ui/bgl_pattern_triggers.parquet`.
- Reports: `reports/noderisk_bgl.json` and `reports/patterns_bgl.json`.
- From the Correlation Agent: its active incidents, used only to link categories.
- Offline only: the per-line events, the template table and the split in `reports/features_bgl.json`.

**Hands on.** The agent's `output` holds:
- tier, probability and confidence
- risk patterns, drivers, evidence and time to incident
- `watchlist` and `pattern_warnings`

The Recommendation Agent ranks actions with the tier and patterns. The Prediction tab draws all of it. Both new parts are labelled "experimental" in the output and the UI.

## 4. Measured numbers (BGL)

**System forecast** (`reports/pred_rolling_bgl.json`, pooled rolling test, 117 incidents in 107 days):
- At 2 h, average precision is 0.103 against a base rate of 0.074.
- At 1 false alarm per day, 22 of 117 incidents were warned, with 0.79 false alarms per day.
- Tier hit rates (`store.tier_stats`, 2 h):

| Tier | Forecasts | Hit rate |
|---|---|---|
| High | 415 | 11.6% |
| Medium | 3,028 | 11.8% |
| Low | 16,837 | 6.6% |
| All samples | 20,280 | 7.4% |

So High is no better than Medium.

**Node watchlist** (`reports/noderisk_bgl.json`). Validation is 2005-10-12 to 2005-11-22 and test runs to 2006-01-04. "Top-10 hit rate" is the share of the top 10 nodes per hour that alert within 24 h:

| | Validation | Test |
|---|---|---|
| Top-10 hit rate, model (12 features) | 6.7% | 28.4% |
| Top-10 hit rate, baseline (error lines in 24 h) | 1.5% | 5.2% |
| Random node (base rate) | 2.1% | 2.9% |
| Average precision, model / baseline | 0.078 / 0.062 | 0.374 / 0.130 |
| High tier hit rate | 7.8% | 43.5% |
| Medium tier hit rate | 3.8% | 45.7% |

On validation the model is 3.2 times better than a random node. With the BGL level field, 100% of alert lines count as error-like; by the message words alone, 76% did.

**Pattern warnings** (`reports/patterns_bgl.json`). Of 24 pairs with 20 or more training cases, 2 pass the rule:

| Pair | Test hit rate | Median delay on test |
|---|---|---|
| config_state → KERNRTSP | 48 of 49 | 13 s |
| resource_exhaustion → KERNRTSP | 48 of 48 | 9 s |

## 5. Limits and what was left out

- The system forecast is weak on BGL, and its High tier does not beat Medium.
- Validation and test behave very differently. Test holds two large alert waves in which a node that alerted keeps alerting: 56% of the time on test against 9% on validation (`reference_alert_persistence`). The test numbers are flattered by that. Validation is the fair yardstick.
- Watchlist recall is low by construction: hundreds of nodes alert in the same hour, so even a perfect top 10 would catch only 10% of them on test.
- The watchlist only ranks nodes with a line in the last 7 days. It starts at the beginning of validation, because the model has seen the earlier period.
- Pattern warnings arrive seconds before the alert. They confirm a failure as it happens rather than giving notice. One kept pair held only 35% of the time on training and passed on validation.
- Left out on purpose:
  - LightGBM and calibration for nodes
  - Thunderbird (both new parts answer "BGL only")
  - any change to the system forecast's tiers
  - passing the watchlist to the Recommendation Agent
- The order of equal-scoring evidence templates changes from run to run. This comes from `store.evidence`, which is not part of this build; the snapshot compares those lists as sets.

## 6. Ten questions a reviewer might ask

1. **Can anything see the future?** No. Features use lines at or before the hour, and a test checks they do not change when later lines are removed. At replay, the watchlist uses the last full hour strictly before the replay time, and warnings use trigger lines at or before it.
2. **Are labels used as inputs?** No label column is read for a feature or a trigger; tests remove and shuffle labels and get identical features. But every BGL alert line has level FATAL or FAILURE. Counting such lines is therefore close to counting past alerts. It is visible in the raw line at that moment, but the watchlist does lean on alert persistence.
3. **Why is test so much better than validation?** Test contains two large waves in which alerting nodes keep alerting, so any persistence signal scores high. Read validation (6.7% against 2.1% random) as the honest number.
4. **Does it beat something simple?** Yes, on validation it beats the error-count baseline (1.5%) and a random node (2.1%). The choice rule requires beating the baseline in both top-10 hit rate and average precision.
5. **Did you tune on test?** No. Three feature sets were compared on validation only; test was scored afterwards for the baseline and the chosen set. The three sets were first tried in a scratch script, also on validation only.
6. **Why logistic regression?** Every reason shown is exactly coefficient × standardised value, so it is easy to check. LightGBM for nodes was out of scope for this round.
7. **Are the plain-English reasons causal?** No: they describe what pushed this model's score up. Correlated features can read oddly; for example, err_24h has a negative weight once err_7d is in the model.
8. **Is High better than Medium?** Not for the system forecast (11.6% vs 11.8%), and not for the watchlist on test (43% vs 46%). It is on validation (7.8% vs 3.8%). The tiers are a watch budget (5 and 20 nodes per hour), not a calibrated probability.
9. **Are pattern warnings useful?** As built, they confirm a node failure seconds before its alert line, which is little lead time. The UI and the report say so plainly rather than calling it a forecast.
10. **Can a fresh clone reproduce this?** The dashboard runs from the bundle as it is. Rebuilding needs BGL.log and `lp2.ingest`; `lp2.noderisk` takes about 2 minutes and `lp2.patterns` about 1 second, both with fixed seeds. `scripts/snapshot_build2.py --check` confirms the served outputs.
