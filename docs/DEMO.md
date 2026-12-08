# Five-minute demo (BGL)

One BGL incident, seen first an hour before it starts and then just after: the anomaly detector and the Skeptic,
the three agents in one LangGraph pipeline, and the Advisor answering questions about it. Every view shows only what
was known at the replay time. The numbers below are those the dashboard showed when this page was written (branch
`feat/advisor`); other builds may change the agents' wording.

## Before you start

```bash
python -m uvicorn app.server:app --port 8802          # from the repo folder; Docker: docs/DEPLOY.md
python scripts/ui_smoke.py --url http://127.0.0.1:8802   # optional: walks this route, fails on any error
```

Open both moments once before the demo, so each case file is built (about 3 s the first time, then milliseconds):

- **08:45:** `http://127.0.0.1:8802/#/overview?sys=bgl&t=1132908300`, 1 h before the incident.
- **09:55:** `http://127.0.0.1:8802/#/agents?sys=bgl&t=1132912500&tab=correlation`, 8 min after it began.

The Advisor works without a language-model key: answers then come from its templates, marked "by rules". With
`GROQ_API_KEY` set, the model writes the answers, and the checker still verifies each one; a failed answer falls
back to the template. The demo questions at both moments can be stored in advance (`python -m app.advisor.precompute`,
marked "precomputed" in the panel), so the demo does not wait on the model or its rate limit.

## Route

1. **0:00 Overview, BGL, 2005-11-25 08:45 UTC.** The replay cursor is the present: nothing after it is used. The
   default detector (D6) shades two anomalies in the last 6 h (06:05 and 07:50). Click one: the Skeptic rejected
   it, and its notes say why. Point: detectors flag, and the Skeptic removes ordinary spikes before any agent
   reads them.
2. **0:45 Agents, Prediction tab, same moment.** Medium risk (0.14) of a new incident within 2 h, with the patterns
   "spreading across nodes" and "behaviour change". The confidence is measured: in evaluation, 12% of 3,028 past
   Medium forecasts at 2 h were followed by an incident, against 7% for all moments. Show the drivers.
3. **1:30 Step the replay to 09:55** (second link above). The incident began at 09:47. **Correlation tab:** network
   errors on 128 midplanes, root cause network errors (Medium confidence, score 0.59), first seen on R27-M0 at 09:47.
   It shows evidence for and against, then the evidence graph and the timeline. Click line 4,282,423 to show the raw
   log line.
4. **2:30 Recommendation tab.** The first card: ordered steps, each tagged "needs approval" or not, its priority and
   why it was chosen. LogPulse recommends; it never executes an action.
5. **3:15 Advisor** (sidebar, any page).
   - Click the chip **What's with your logs?** The answer gives the confirmed anomalies, the main incident and its
     likely cause, the risk and the top card in four or five sentences, each with its evidence IDs. Under it:
     "checked: 5 of 5 claims backed", the confidence of the weakest source, and who wrote it.
   - Click the citation **R120**: the Prediction tab opens at this moment. Click **L:4282423** in another answer:
     the raw line opens.
   - Type **Why is CPU high?** The Advisor says the logs carry no CPU, memory, latency or version readings, states
     what the logs do show (service health from error-like lines, the risk patterns), and that LogPulse never
     restarts or changes anything.
   - Open **How the Advisor worked**: route, tools, retrieval, compose and the check, with times.
6. **4:15 Evaluation page.** Honest numbers: at 2 h, 22 of 117 BGL incidents were warned at the alarm line. The
   Advisor's own evaluation is in `reports/advisor_eval.json`: 24 questions at 4 moments, its routing accuracy and
   how many claims the checker backed.
7. **4:40 Close.** Limits, as the Advisor states them: the logs have no resource metrics, the root cause is an
   association in time and place, the node watchlist is experimental, and replay sees only the past.

## If something goes wrong

- **No answer from the Advisor, or "by rules" when a model was expected.** The model is optional. The trace's
  compose step says why the model was not used, for example "provider answered HTTP 429" (rate limit).
- **A slow first answer.** The first question at a new moment builds the case file (about 3 s).
- **Thunderbird selected.** The Advisor covers BGL only and says so in the panel.
