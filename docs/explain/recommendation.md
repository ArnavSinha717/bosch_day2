# Recommendation: playbook, matcher and cards

## 1. What this part does

The Recommendation Agent looks at the replay moment and lists the issues worth acting on. These are the message categories the forecast points to, plus the error groups seen in the last two hours. For each issue it builds one card with a fixed set of fields, and the actions on the card come only from one entry of a written playbook (`playbook/playbook.yaml`). It never changes anything: every card is a suggestion for an operator, and every state-changing action is tagged "needs approval".

## 2. The flow, step by step

1. **Candidate actions:** `app/store.py`, `actions()`.
   - Takes the forecast at the cursor (`risk_at`) and makes one row per category its evidence or model drivers point to (`_forecast_action_row`).
   - Adds the error-like groups of the last 2 h (`_add_observed_groups`).
   - Fills in entities, impact (`impact_of`) and the measured recovery time (`typical_duration`) for each row (`_finish_action_row`).
2. **Ranking:** `app/agents/recommendation.py`, `run()`.
   - Boosts a row when the Correlation Agent names its category as a root-cause candidate, or when a forecast risk pattern speaks for it (`_agent_row`).
   - Sorts by forecast tier, then boost, then impact (`_rank_key`), and keeps the top 5.
3. **First warning:** `app/recommend/first_warning.py`, `first_warning()`.
   - Finds the earliest alarm whose horizon still covers the cursor. This is the same rule `reports/demo_cases.json` uses for lead time.
   - Runs the agent once more at that alarm (`_cards_listed_at`) to record which actions the cards listed then.
4. **One card per row:** `app/recommend/card.py`, `build_cards()` → `build_card()`.
   - Finds the issue's own log lines (`_group_lines`) and templates (`_issue_templates`).
   - Matches a playbook entry (`_match_issue`).
   - Fills the fixed fields and sorts by priority = risk × impact / effort (`_priority`, scales in `PRIORITY_SCALES`).
5. **Matching:** `app/recommend/match.py`, `match()`.
   - An entry of the issue's category always wins. Within it, the issue's component comes first, then a team entry over a generated one, and similarity only breaks ties (`_match_in_category`).
   - Only when no entry shares the category does the most similar entry win, and only if its similarity reaches 0.35. Otherwise the issue gets `investigate-unknown` (`_match_across_categories`).
6. **Display:** `app/static/js/cards.js`, `renderCards()`, called from the Recommendation tab (`agents.js`).
7. **Playbook files, written offline:**
   - `scripts/make_playbook.py` builds the playbook from `lp2/playbook.py` (`ACTIONS`) and the team's four entries.
   - `scripts/embed_playbook.py` stores the pattern embeddings, so the server loads no model.

## 3. What it reads and what it hands on

**Reads:**
- From the data bundle (`bundle/`): the forecast replay tables, log streams and groups, and message templates with their stored embeddings (`templates/bgl_emb.npy`).
- The playbook and its embeddings (`playbook/`).
- The Correlation and Prediction outputs, when the pipeline ran them.
- It never reads the incident labels. It never sees anything after the cursor.

**Hands on:**
- The agent output keeps its earlier keys (`actions`, `forecast`, `policy`) and adds `cards`.
- The trace records the `actions`, `first_warning` and `playbook_cards` tool calls.
- The Coordinator and the Recommendation tab read these.

## 4. Measured numbers and what they mean

- **Warnings ahead of incidents:** `reports/demo_cases.json` (2 h model `M5s_lgbm_US`).
  - In 17 of 117 BGL incidents, the first alarm came 30 to 120 minutes before the onset.
  - The earliest is the APPSEV incident at 2005-11-25 09:47, warned 118 min ahead. That is the replay case: at 09:50 its cards say "first warning at 07:50, 120 min before this moment" and list the actions shown then.
- **How often a forecast tier came true:** the dashboard replay table (`bundle/ui/bgl_replay_H120.parquet`), which holds the same test-period replay as `reports/replay_bgl_H120.json`.

  | Horizon | Tier | Samples | Came true | All moments |
  |---|---|---|---|---|
  | 2 h | High | 415 | 11.6% | 7.4% (of 20,280) |
  | 2 h | Medium | 3,028 | 11.8% | 7.4% |
  | 6 h | High | — | 24.9% | 19.6% |
  | 30 min | High | — | 6.6% | 2.2% |

  A High forecast raises the odds, but it is still wrong most of the time. No tier reaches the 50% that a forecast-only card needs to say "act", so on BGL only issues already observed get "act".
- **Cards over 80 evenly spaced replay moments,** measured for this document:
  - 277 cards: 272 matched on category and component, 5 on category alone, none fell back.
  - The entry chosen was a team entry 135 times and a generated one 142 times.
  - Wording: 106 cards said "act", all of them observed issues. The other 171 said "monitor and verify".
  - Only 138 cards had a log line of their own category to compare with the playbook. Their median similarity was 0.32, which is why similarity only breaks ties.
- **Agreement with a person:** not measured yet. `playbook/validation.csv` holds 20 predicted incidents with an empty `correct_entry` column, and `scripts/playbook_match_rate.py` scores the file once the team fills it in.

## 5. Known limits and what was left out

- **The playbook has not been reviewed.** Every entry says `reviewed: false`.
  - Generated actions are the old `ACTIONS` text split into sentences.
  - Tiers and approval flags come from keyword rules.
  - Effort is a heuristic, and the priority scales (1 to 3) were set by hand.
- **The forecast is system-wide.** A card's "predicted incident" and "risk" are the same for every issue at that moment.
- **"Expected recovery" is not repair time.** It is how long past runs of that message category lasted on one node, so it is often under a minute.
- **The root cause is an association.** It is a temporal-precedence candidate from the Correlation Agent, not a proven cause.
- **The first-warning list comes from the standalone agent.** It has no upstream outputs at the earlier moment, so its order can differ from the pipeline's.
- **Cited log lines can vary between runs** when two lines of one category tie on rate. The tie order comes from `store.evidence`, which this part does not own.
- **Deliberately left out:**
  - Language-model wording (the Advisor covers that path).
  - The evidence chain view.
  - Accept and reject buttons, which would need a write route.
  - "Do nothing vs act" risk curves and attention highlighting.
  - Thunderbird.

## 6. Questions a reviewer might ask

1. **Can LogPulse take an action by itself?**
   No. Every route is read-only, and the cards are text for an operator. Draining, restarting, isolating, failing over and rerouting are tagged "needs approval" and never "immediate".
2. **Could a card invent an action?**
   No. Its actions are copied from the matched playbook entry, and a test checks every action on every card against the file. The wording around them comes from fixed templates.
3. **Why does a card say "act"?**
   Because the issue is happening now. A forecast-only card would need its tier to have come true at least half the time, and no BGL tier does. "Act" means the problem is real, not that the action is proven to fix it.
4. **How accurate is the matcher?**
   Not known yet. The 20-case validation file is waiting for the team's answers. Today the match is mostly decided by the message category, which the pipeline's rules assign.
5. **Why not rely on embedding similarity?**
   On BGL a log template and its own category's pattern score about 0.3. With a 0.35 threshold, 45% of the cards that could be compared fell back to "investigate", so category now decides and similarity only breaks ties.
6. **Isn't the 50% bar arbitrary?**
   Yes. It is a policy choice: act on a forecast only when it is right more often than wrong. With BGL's best tier at 25%, it keeps every forecast-only card at "monitor and verify".
7. **Does "time to failure" say when the incident will happen?**
   No. It is the shortest horizon whose forecast is High (else Medium), and the card labels it an estimate. The model forecasts "an incident within H", not a countdown.
8. **Can anything from the future leak into a card?**
   No. Every input is cut at the cursor, and the labels column is never read. A test checks that no timestamp on any card is later than the cursor, including the first warning.
9. **Who wrote the playbook, and is it right?**
   Four entries come from the team. The rest were generated from the existing action table, and nobody has reviewed them yet. The tier and approval rules are keyword rules, listed in `scripts/make_playbook.py` for the reviewer.
10. **What if the Correlation or Prediction Agent fails?**
    The cards are still built. Each field without input says so ("Prediction Agent not run", "none identified") and never shows a guess.
