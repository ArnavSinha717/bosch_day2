# Prediction: incidents, risk patterns and risk tiers

This note maps three requirements to code that already exists. Nothing here is new work.

1. Use ML models to predict incidents.
2. Identify risk patterns (error spike, resource saturation, rising timeouts).
3. Score and prioritise risks as High, Medium, Low.

**Where the numbers come from.** Every measured number is copied from a JSON file in `reports/`, except the tier hit rates, which `app/store.py: tier_stats` reads from the replay table `ui/bgl_replay_H120.parquet` of the data bundle. The file and key path are given next to it. `<H>` in a key path is the horizon in minutes (`30`, `60`, `120`, `360`). Keys that contain a dot are quoted, e.g. `at_budget."1.0".recall`. Decimals are rounded to 3 places and lead times to 1 decimal place, unless shown in full. Settings such as tier budgets are code constants; they are cited by file and name. The focus is BGL. The model is `M5s_lgbm_US`, the one the dashboard serves (`lp2/uidata.py: MODEL`).

| Requirement | Main code | Status |
|---|---|---|
| 1. Predict incidents | `lp2/models.py: fit`, `lp2/experiments.py: rolling_folds, run_rolling`, `lp2/uidata.py: folds, calibrate`, `app/store.py: risk_at` | Built and evaluated; weak on BGL |
| 2. Risk patterns | `lp2/playbook.py: PATTERNS, pattern_of`, `app/store.py: risk_patterns` | Built; not scored on its own |
| 3. High / Medium / Low | `lp2/uidata.py: TIER_BUDGETS, tier_of`, `lp2/metrics.py: threshold_for_budget`, `app/store.py: tier_stats, confidence_of` | Built; tier hit rates to be re-checked |

All three meet in `app/agents/prediction.py: run`, the Prediction Agent. It runs between the Correlation and Recommendation agents in the LangGraph pipeline (`app/agents/pipeline.py`).

## 1. Predict incidents with ML models

**What exists**
- Samples and target: `lp2/features.py: build`. One sample per 5-minute bin, with features from the hour before. The target `y<H>` is 1 if an alert line occurs within the next H minutes. Samples with an alert already running are not eligible, so the model predicts new incidents only (`lp2/features.py` docstring).
- Features: universal statistics (`U`: rates against the system's own trailing 24 h, growth, node spread, novelty, entropy) and semantic features (`S`: MiniLM embedding drift and PCA components). `reports/features_bgl.json` → `n_features.U` = 121, `n_features.S_drift` = 3.
- Model: LightGBM on U + S, `lp2/models.py: LEARNED["M5s_lgbm_US"]`, trained by `fit`.
- Evaluation: `lp2/experiments.py: rolling_folds, run_rolling`. Each fold trains on the past, picks thresholds on the next block and is tested on the block after that. `reports/pred_rolling_bgl.json` → `folds` has 5 entries; the pooled test has `pooled.test_onsets` = 117 incidents over `pooled.test_days` = 106.615 days.
- Serving: `lp2/uidata.py: folds` retrains each fold model and keeps it with a Platt calibrator (`calibrate`) and its thresholds. `app/store.py: risk_at` scores one moment (probability, tier, Shapley drivers, patterns, confidence). `risk_brief` does this for every horizon; `risk_series` returns the forecast over a window.
- Metrics: `lp2/metrics.py: at_alarm, ranking, onset_hits`.

**How it works.** The model scores "a new incident starts within H minutes" for every 5-minute bin. The score is calibrated into a probability per fold. An alarm is raised when the raw score passes the threshold that gave at most 1 false alarm per day on validation data (`lp2/uidata.py: ALARM_BUDGET`). Alarms close together merge into one episode (`lp2/metrics.py: MERGE_S`); an episode with no incident is a false alarm. An incident counts as warned only if an alarm came before its onset. There is one model per horizon, so probabilities at different horizons come from different models.

**Measured on BGL** (`reports/pred_rolling_bgl.json`, pooled rolling test, `M5s_lgbm_US`)

| Horizon (min) | Average precision | Base rate | Warned at 1 false alarm/day | Recall | False alarms/day | Median lead (min) |
|---|---|---|---|---|---|---|
| 30 | 0.027 | 0.022 | 8 of 117 | 0.068 | 1.144 | 12.9 |
| 60 | 0.053 | 0.040 | 16 of 117 | 0.137 | 0.947 | 45.3 |
| 120 | 0.103 | 0.074 | 22 of 117 | 0.188 | 0.788 | 90.6 |
| 360 | 0.227 | 0.196 | 35 of 117 | 0.299 | 1.069 | 282.3 |

Key paths, all under `horizons.<H>.M5s_lgbm_US`: average precision `ranking.ap`; base rate `ranking.base_rate` (an AP equal to the base rate means no skill); warned `at_budget."1.0".detected` of `at_budget."1.0".onsets`; recall `at_budget."1.0".recall`; false alarms/day `at_budget."1.0".false_alarms_per_day`; median lead `at_budget."1.0".median_lead_min`.

Counting only warnings that came 30 to 120 min before the onset (the rule in `lp2/demo_cases.py`), 17 of 117 BGL incidents were warned at 2 h (`reports/demo_cases.json` → `bgl.warned_incidents`, `bgl.incidents`).

## 2. Identify risk patterns

**What exists**
- `lp2/playbook.py: PATTERNS` holds the pattern names. `_CAT_PATTERN` and `pattern_of` map each model feature to one pattern.
- `app/store.py: risk_patterns` turns the Shapley contributions of one forecast into patterns. `risk_at` calls it; `risk_brief` keeps the top pattern per horizon.
- `app/agents/prediction.py: run` reports the patterns in its findings and headline. `app/agents/recommendation.py: run` (with `_PATTERN_CATS`) ranks an action higher when its category matches a forecast pattern.

**How it works.** `risk_at` computes the Shapley contribution of every feature with LightGBM's `pred_contrib`, averaged over the model's seed copies. `risk_patterns` keeps only the features that push the risk up. It maps each to a pattern with `pattern_of` and adds up the contributions per pattern. It returns the three largest patterns, each with its share of the positive contribution and its strongest single feature in plain words. Semantic (embedding) components count as "Behaviour change". The patterns explain the score; they are not a separate prediction.

| Requirement | Pattern key → label | Features that feed it (`pattern_of`) |
|---|---|---|
| Error spike | `error_spike` → "Error spike" | rate, growth or share of error-like and fatal-like lines (`lr_`, `lr6_`, `gr_`, `sh_` with `sev2`/`sev3`); `auth_security` category features |
| Resource saturation | `resource_saturation` → "Resource saturation" | `resource_exhaustion` category features (rate, 6 h rate, growth, share) |
| Rising timeouts | `latency` → "Increasing latency (timeouts)" | `timeout` and `retry_recovery` category features. The logs have no latency metric, so timeouts stand in for it. |

The other patterns are: spreading across nodes, hardware, kernel/OS, crashes/restarts, network, storage, scheduler, new message types, behaviour change, log volume surge, and one-node hotspot.

**Measured.** No report scores the patterns themselves. The reports do show how much weight the model gives to the features behind them. BGL, 2 h, last fold, LightGBM gain share (`reports/pred_rolling_bgl.json` → `horizons.120.M5s_lgbm_US.top_features_last_fold`, a list of [feature, share]):

| Feature | Gain share | Pattern |
|---|---|---|
| `lr6_cat_timeout` | 0.032 | Increasing latency (timeouts) |
| `lr6_sev2` | 0.030 | Error spike |
| `lr6_cat_auth_security` | 0.022 | Error spike |

The top entry in that list is `nlr_kernel_system` at 0.046 (Spreading across nodes). No `resource_exhaustion` feature is among the 12 listed for this fold.

## 3. Score and prioritise risks: High, Medium, Low

**What exists**
- `lp2/uidata.py: TIER_BUDGETS = {"High": 0.5, "Medium": 2.0}`, `ALARM_BUDGET = 1.0`, `tier_of`, `folds`.
- `lp2/metrics.py: threshold_for_budget`, `episodes`.
- `app/store.py: risk_at` (tier of one forecast), `risk_brief` (time to incident: the shortest horizon at High, else the shortest at Medium), `tier_stats`, `confidence_of`, `TIER_RANK`, `actions`, `impact_of`.
- `app/agents/recommendation.py: run` sorts the actions.

**How tiers are cut.** For each fold and horizon, `folds` calls `threshold_for_budget` on that fold's validation block. It returns the lowest score whose false-alarm episodes stay within a budget per day. The High line uses a budget of 0.5 false alarms/day, the alarm line 1.0 and the Medium line 2.0. `tier_of` gives High if the raw score is at or above the High line, Medium if at or above the Medium line, and Low otherwise. The lines are fixed before the test block, so a tier never uses future data. Every High forecast is also an alarm; a Medium forecast may not be.

**How confidence is measured.** `tier_stats` takes the whole out-of-sample replay for one horizon. For each tier it counts the samples and the share followed by an incident within H (the hit rate). It also gives the base rate over all samples and the lift (hit rate divided by base rate). `confidence_of` calls a tier Strong if its lift is at least 2, Moderate if at least 1.3, and Weak otherwise, and states the hit rate in words. So confidence is a measured past rate, not a model output.

**How risks are prioritised.** `store.actions` gives a recommended category the forecast tier as its priority when the forecast's drivers or log evidence point to that category. Recent error groups with no forecast link get "Observed". The Recommendation Agent sorts by `TIER_RANK` (High, Medium, Observed, Low). Ties go first to actions that match a forecast pattern or an upstream root cause, then to higher impact (`impact_of`: High / Medium / Low from the number of nodes and the severity).

**Measured on BGL at 2 h.** The rolling evaluation scored the same budget lines (`reports/pred_rolling_bgl.json` → `horizons.120.M5s_lgbm_US.at_budget`). It picks them with the same `threshold_for_budget` rule; the dashboard replay retrains the same folds.

| Line (budget key) | Warned | Recall | False alarms/day | Episode precision |
|---|---|---|---|---|
| High (`"0.5"`) | 8 of 117 | 0.068 | 0.347 | 0.159 |
| Alarm (`"1.0"`) | 22 of 117 | 0.188 | 0.788 | 0.192 |
| Medium (`"2.0"`) | 47 of 117 | 0.402 | 1.970 | 0.189 |

Key paths under `at_budget."<budget>"`: `detected` of `onsets`, `recall`, `false_alarms_per_day`, `episode_precision` (share of alarm episodes followed by an incident).

Tier hit rates at 2 h, over the whole out-of-sample replay (`store.tier_stats("bgl", 120)` on `ui/bgl_replay_H120.parquet`; this is the confidence the agent shows):

| Tier | Forecasts | Followed by an incident within 2 h | Lift |
|---|---|---|---|
| High | 415 | 11.57% | 1.56 |
| Medium | 3,028 | 11.76% | 1.58 |
| Low | 16,837 | 6.55% | 0.88 |
| All | 20,280 | 7.43% | 1.00 |

These match the rounded figures in `docs/DASHBOARD.md` (High 12%, Medium 12%, Low 7%, against 7%).

## Known weaknesses

- **System-level only.** The forecast answers "will a new incident start within H?". It does not name a node or a fault type (`docs/DASHBOARD.md`, Known limitations; `risk_at` returns the same statement as `scope`).
- **Weak on BGL.** Average precision is only a little above the base rate at every horizon (section 1). At 2 h, 22 of 117 incidents were warned at the alarm line. Most alarm episodes were not followed by an incident: episode precision 0.192 (`reports/pred_rolling_bgl.json` → `horizons.120.M5s_lgbm_US.at_budget."1.0".episode_precision`).
- **No better than a simple baseline on recall.** `B2_novelty` (count of never-seen message types in the last hour) is the best baseline on BGL at every horizon (`reports/significance_bgl.json` → `horizons.<H>.best_baseline`). For `M5s_lgbm_US`, `horizons.<H>.models.M5s_lgbm_US.beats_best_baseline_recall` is false at all four horizons. At 2 h, B2 reaches recall 0.222 (`horizons.120.best_baseline_recall_at_1`). The model does beat B2 on average precision at 1 h and 2 h (`beats_best_baseline_ap` is true); at 2 h the 95% interval of the AP difference is [0.009, 0.051] (`horizons.120.models.M5s_lgbm_US.d_ap_ci`).
- **Tiers barely separate.** High and Medium were both followed by an incident about 12% of the time on BGL at 2 h (11.57% and 11.76%), against 7.43% overall (section 3). In the rolling run, the High line's episode precision (0.159) was not above the alarm line's (0.192).
- **The two most common incident types are mostly missed.** At 2 h the model warned 6 of 45 `KERNMC` and 8 of 37 `APPSEV` incidents (`reports/bytype_bgl.json` → `horizons.120.M5s_lgbm_US.KERNMC.detected` of `.incidents`, and the same for `APPSEV`).
- **An ensemble warns more but is not served.** `E2_ens_all` warned 40 of 117 at 2 h (recall 0.342) at 0.966 false alarms/day (`reports/pred_rolling_ens_bgl.json` → `horizons.120.E2_ens_all.at_budget."1.0"`). Its recall is not significantly above B2 either (`reports/significance_ens_bgl.json` → `horizons.120.models.E2_ens_all.beats_best_baseline_recall` is false). The dashboard serves `M5s_lgbm_US` only.
- **No per-node forecast in this model.** The node watchlist below is a separate, per-node ranking.

## Prediction Agent at three replay times (BGL)

Run by `scripts/prediction_runs_bgl.py` through the full LangGraph pipeline (Correlation → Prediction → Recommendation), at the moments the cards in `reports/demo_cases.json` were scored. Output: `reports/prediction_runs_bgl.json`. Every tool call returned `ok` (`risk_brief`, `risk_series`, `risk_at`, `node_watchlist`).

| Replay time (UTC) | Case | Forecast at 2 h: tier, probability, top patterns, time to incident | Explanation recomputes the replay score | Node watchlist, first row |
|---|---|---|---|---|
| 2005-09-21 00:00 | warned KERNTERM incident (514 lines); card 1 h before onset | High (p = 0.262); crashes / restarts, spreading across nodes; High risk of a new incident within 2 h | yes | before the validation period: the node model was trained on this period |
| 2005-11-25 08:45 | warned APPSEV incident (1,022 lines); card 1 h before onset | Medium (p = 0.143); spreading across nodes, behaviour change; Medium risk of a new incident within 30 min | yes | R26-M0-N0-I:J18-U11 (High) |
| 2005-10-29 01:55 | false alarm | Medium (p = 0.095); spreading across nodes, error spike; Medium risk of a new incident within 2 h | yes | R25-M0-ND-C:J04-U11 (Medium) |
| 2005-09-19 18:55 | missed KERNNOETH incident (17 lines); card 1 h before onset | no forecast: outside the evaluated replay window | – | before the validation period: the node model was trained on this period |

The missed case's card time is 25 minutes before the replay window starts (`ui/bgl_replay_H120_meta.json` → `window`), so the agent answers "no forecast" with status `empty`, as designed.

## Node watchlist (BGL, experimental)

`lp2/noderisk.py` ranks nodes: will this node log an alert line in the next 24 h? One sample per node per hour, from the node's own and its midplane's error-like lines; labels are never inputs. A line is error-like when its words say so (lexical severity) or when BGL's own level field is FATAL, FAILURE, SEVERE or ERROR. Three features compare the node with its own previous week, so nodes that are always noisy do not fill the list. Definitions and every number: `reports/noderisk_bgl.json`. Shown by `store.node_watchlist`, `/api/node_watchlist`, `output["watchlist"]` of the Prediction Agent and a table in the Prediction tab, all labelled experimental.

Feature sets compared on validation only (`candidates_on_validation`); the one with the best precision of the top 10 is used (`all_12`):

| Candidate | Features | Precision of top 10 (validation) | Average precision (validation) |
|---|---|---|---|
| `all_12` | 12 | 0.0671 | 0.0782 |
| `first_version_9` | 9 | 0.0617 | 0.0712 |
| `without_absolute_24h_7d` | 10 | 0.0647 | 0.0797 |

| Ranker | Period | Precision of top 10 per hour | Recall of top 10 | Best possible recall of 10 | Average precision | Base rate |
|---|---|---|---|---|---|---|
| baseline | val | 0.0149 | 0.0038 | 0.636 | 0.062 | 0.0208 |
| logreg | val | 0.0671 | 0.0133 | 0.636 | 0.0782 | 0.0208 |
| baseline | test | 0.0516 | 0.0099 | 0.1022 | 0.1302 | 0.02898 |
| logreg | test | 0.2843 | 0.0087 | 0.1022 | 0.3744 | 0.02898 |

(`rankers.<ranker>.<period>`.) On validation, 6.7% of the top 10 alerted within 24 h, against 2.1% for a random node (3.23× random; `versus_random_node_on_validation`). Recall is low by construction: many nodes alert in the same hour, so even a perfect top 10 reaches only the "best possible" column.

Tiers (`tiers`), with cut-offs set on validation (5 High and 20 High + Medium nodes per hour on average):

| Tier | Hit rate on test (the confidence shown) | Hit rate on validation |
|---|---|---|
| High | 0.4346 | 0.0784 |
| Medium | 0.4573 | 0.0377 |
| Low | 0.0285 | 0.0207 |

The two periods still differ a lot: the test period holds two large alert waves in which nodes keep alerting, validation does not. On test, High is not better than Medium.

The level rule matters: by the words alone, 76% of alert lines count as error-like; with the level field, 100% do (`error_rule_check`). For reference only (it reads labels, so the watchlist must not use it): a node with an alert line in the last 24 h alerted again within 24 h 9.0% of the time on validation and 56.1% on test (`reference_alert_persistence`).

## Pattern warnings (BGL, experimental)

`lp2/patterns.py` counts pairs "error category A on a node, then alert type B on the same node within 30 minutes". A case is the first error-like line of category A on a node after 30 quiet minutes; the category comes from the template, so finding a case reads no label. Rule (`keep_rule` in `reports/patterns_bgl.json`): at least 20 cases that held on training, and on validation at least 5 cases and a hit rate of at least 50%; test is measured afterwards and is the hit rate shown. Of 24 pairs with enough training cases, 2 pass:

| Pair | Held on training | Validation (chose the pairs) | Test (not used for any choice) | Median delay, validation / test |
|---|---|---|---|---|
| config_state → KERNRTSP | 2,262 of 6,373 | 43 of 50 (86%) | 48 of 49 (98%) | 6 s / 13 s |
| resource_exhaustion → KERNRTSP | 2,133 of 3,805 | 4 of 5 (80%) | 48 of 48 (100%) | 5 s / 9 s |

Both pairs end in KERNRTSP and the alert follows within seconds, so a warning confirms a node failure as it happens rather than giving advance notice; the panel says so. Shown by `store.pattern_warnings`, `/api/pattern_warnings`, `output["pattern_warnings"]` of the Prediction Agent and a panel in the Prediction tab, from the label-free trigger table `ui/bgl_pattern_triggers.parquet` (154 rows, in `bundle/ui`). Example replay time with an active warning: 2005-11-30 01:35:59 UTC (`asof=1133314559`).
