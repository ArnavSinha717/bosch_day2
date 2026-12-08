# Coverage check (BGL)

Each line of the brief's checklist, checked against the running dashboard on branch `feat/advisor` (built on the
integrated code of Builds 0 to 3). **Met** means seen working at the link given. Links are relative to the server
root, for example `http://127.0.0.1:8802/`. The two moments used:

- **After onset:** 2005-11-25 09:55 UTC, just after the warned APPSEV incident began (`t=1132912500`).
- **Before onset:** 2005-11-25 07:05 UTC, 2 h 40 min before it (`t=1132902300`).

Gaps that another builder owns in round 2 are marked with that build. I fixed no gap here: each is either owned
by another build or would take longer than 15 minutes.

## Day 1: detect early anomalies

| Line | Status | Where to see it |
|---|---|---|
| A basic detector of each kind: threshold (D0, D1), statistical comparison with the last 24 h (D0), learned (D2 to D6) | Met | Overview, Model menu in the top bar: `#/overview?sys=bgl&t=1132912500`. Scores in Evaluation > Detection. |
| Unusual error spikes are detected | Met | Overview with model D0 (error ratio): `#/overview?sys=bgl&m=D0_error_ratio&t=1132912500` shades the 09:45 spike. |
| Response-time and resource anomalies: an anomaly names which event types rose, and the UI says they are counted from log lines | **Not met** | The anomaly popup shows the Skeptic's four notes, but not which event types rose. Build 0 is adding the two event types with the largest rise to each anomaly's notes. The Advisor already answers "Why is CPU high?" and "What is the response time?" honestly: the logs have no such readings, and what it can say comes from log lines (test `test_out_of_scope_questions_get_the_fixed_honest_answer`). |
| Each early-warning signal shows its evidence: time window, the numbers that triggered it, example log lines | **Partly met** | Click an anomaly on the Overview. The popup shows the time window, the peak score against the threshold, the bin count and the Skeptic's notes with line counts. It shows no example log lines. Build 0 owns this check. The Advisor's "Is this a normal spike?" gives the window and the numbers, and its citations open raw lines. |

## Day 2: milestone and demonstration

| Line | Status | Where to see it |
|---|---|---|
| Correlation and Prediction agents run | Met | `#/agents?sys=bgl&t=1132912500&tab=correlation`, then the Prediction tab. |
| A predicted incident or failure is shown with its risk | Met | Prediction tab: tier, probability and measured confidence (Medium, 0.14 at 08:50 for the after-onset moment). |
| Recommendations are actionable and explained | Met | Recommendation tab: cards with ordered steps, approval tags, priority, why, evidence lines. |
| The complete multi-agent workflow runs from one action ("run all") | Met | Agents page, **Run all three** (the LangGraph pipeline). The Advisor then answers from the pipeline's result at that moment. |
| Detected anomalies, the predicted incident and the risk are displayed together | Met | The Agents page's flow bar shows all three agents' headlines side by side. The Advisor's "What's with your logs?" gives the confirmed anomalies, the main incident and root cause, the risk and the top card in one answer. The Overview shows anomalies only. |
| The evidence and the recommended actions are explained | Met | Correlation tab (evidence for and against, evidence graph, raw lines). Recommendation cards (why, evidence). Advisor answers cite every item. |
| The dashboard is simple to follow on the demo route | Met | `docs/DEMO.md`: a five-minute BGL route, 08:45 then 09:55, ending with the Advisor. `scripts/ui_smoke.py` walks it (20 screens, no errors). |

## Expected deliverables

| Line | Status | Where to see it |
|---|---|---|
| Working prototype on the web; Docker if it works | Web: met. Docker: **partly met** | `python -m uvicorn app.server:app --port 8802`. Docker Compose is not installed on this machine, so the same Dockerfile was built with `docker build` and run with the bundle mounted. The server, the agents and the Advisor work. The Recommendation Agent returns no cards in the container: the Dockerfile does not copy `playbook/`, which `app/recommend/match.py` reads. Fix: add `COPY playbook ./playbook` (integration agent). |
| At least three to five agents, visible in the catalog: Detector, Skeptic, Correlation, Prediction, Recommendation, Advisor | **Partly met** | `GET /api/agents` lists Correlation, Prediction, Recommendation and Advisor, each with role and tools. Detector and Skeptic are not in it, and no page shows the catalog. Build 0 is adding Detector and Skeptic to the catalog (its A3). |
| Dashboard shows events, predictions and risks | Met | Overview (events, anomalies), Prediction tab (forecast, risk chart, tiers). |
| A prediction comes with "why" and "what next" | Met | Prediction tab: Shapley drivers and risk patterns (why), time to incident across horizons (what next). Advisor: "Why is risk medium?" and "What happens next?". |
| A presentation outline of five minutes or less (`docs/DEMO.md`) | Met | `docs/DEMO.md`. |

## Stretch goals

| Line | Status | Where to see it |
|---|---|---|
| Root cause with an evidence graph, both visible on the Correlation tab | Met | `#/agents?sys=bgl&t=1132912500&tab=correlation`: root-cause report, then the evidence graph and timeline. |
| Trend forecasting with time to failure: risk-over-time chart and time-to-incident estimate, labelled as an estimate | **Partly met** | Prediction tab: risk chart and a "Time to incident" table. The table is not labelled as an estimate. Build 2 owns this check. The Advisor labels it: "Estimate, not a countdown: …" (item `TTI`). |
| Natural-language query: "What's with your logs?" answered by the Advisor | Met | Sidebar **Advisor**, chip "What's with your logs?" (any page, BGL). |
| Interactive dashboard with service health and risk, both visible | **Partly met** | Risk: Prediction tab. Service health appears only as "Unhealthy services" chips on the Correlation tab when a service is unhealthy. The Advisor's out-of-scope answer and item `S` state service health. |
| An agentic framework in use: LangGraph for the pipeline and the Advisor, with the two graph drawings in the README | **Partly met** | Both are LangGraph `StateGraph`s. The drawings are exported by LangGraph into `docs/graphs.md` (`python scripts/export_graphs.py`). Copying them into `README.md` is the integration agent's job in pass 2. |

## Gaps left open, by owner

- **Build 0:** which event types rose, on each anomaly. Example log lines in the anomaly popup. Detector and Skeptic in the catalog.
- **Build 2:** label the time-to-incident view as an estimate.
- **Integration agent:** the two graph drawings in `README.md`. `COPY playbook ./playbook` in the Dockerfile, so recommendation cards work in the container.
- **Not owned yet:** a page that shows the agents catalog, and a service-health panel visible next to the risk. Both are UI work of more than 15 minutes.
