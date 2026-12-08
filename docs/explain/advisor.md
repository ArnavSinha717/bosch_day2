# Advisor Agent (Build 4)

## What it does

The Advisor answers plain-language questions about the current replay moment, using only what the Correlation,
Prediction and Recommendation agents, the detector and the Skeptic already produced. Every sentence cites evidence
IDs, and a plain-code checker verifies the numbers, nodes, times, actions and dates against that evidence before
the answer is shown. It works without a language model (templates); with a Groq key, the model writes the answer,
and the same checker decides whether it is shown.

## The flow

| Step | File | Function | What happens |
|---|---|---|---|
| Request | `app/server.py` | `advisor_ask`, `advisor_suggest` | GET, BGL only, question ≤ 300 chars, no conversation state. A precomputed answer is served unless `live=true`. |
| Case file | `app/advisor/casefile.py` | `case_file` | Runs `run_pipeline` once per (system, asof, horizon, start), plus anomalies with Skeptic verdicts and service health. Items get stable IDs: A, A1.., I1.., RC, E1.., LIM1.., R30..R360, TTI, NW, N1.., C1.., S, S1.., L:<line>. Cached. |
| route | `app/advisor/graph.py` → `intents.py` | `route_node`, `route_question`, `intents.route` | Keyword rules pick one of 8 intents and its target item. The model routes only questions that no rule matched (`model.route`). |
| gather | `graph.py` → `tools.py` | `gather_node` | `compare_to_normal` (Skeptic's rhythm) → CMP, `search_logs` → LOG (counts and line refs, no text), `similar_incidents` → SIM. |
| retrieve | `graph.py` → `index.py`, `search.py` | `retrieve_node`, `index.retrieve` | BM25 over 373 passages (playbook, past incidents, glossary, system facts), at most 4, weak matches dropped, a past incident only if it ended before asof; plus pinned passages per intent. |
| compose | `graph.py` → `templates.py` / `model.py` | `compose_node`, `Composer`, `model.compose` | Template per intent, or the model given only the evidence package. Out of scope always gets the fixed template. |
| verify | `graph.py` → `checker.py` | `verify_node`, `checker.check` | IDs exist; numbers, nodes, times, line refs are in the cited items; actions are on a card; nothing after asof; measured passages labelled; root cause not stated as proven; length. |
| retry / fallback | `graph.py` | `after_verify`, `fallback_node` | A failed model answer is composed once more with the failures, then the template; the fallback keeps only sentences that pass. |
| Answer | `graph.py` | `answer_from_state` | answer, cited, evidence, next_step, actions, confidence (weakest link), limits, suggestions, decided_by, route_by, checked, trace. |
| Panel | `app/static/js/advisor.js` | `initAdvisor`, `answerHtml`, `openEvidence` | Drawer from the sidebar on every page; chips; citations open the tab, the raw line or the passage. |

## What it reads and what it hands on

- **Reads:** `run_pipeline` (the other agents' results), `store.anomalies`, `skeptic.review`, `skeptic.tables`,
  `store.service_health`, `store.window` and `store.streams`, `reports/incidents_bgl.json`, `reports/demo_cases.json`,
  `playbook/playbook.yaml`, and the docs (through `app/advisor/passages.json`, built by `python -m app.advisor.index`).
- **Hands on:** the answer JSON to the panel, and its row in `/api/agents`. It writes nothing and executes nothing.
- **Model:** the shared client `app/llm.py` (Build 1). The branch carries a stand-in with the same interface that
  never calls a model.

## Measured numbers (`reports/advisor_eval.json`)

24 questions at 4 BGL moments (`app/advisor/eval_questions.yaml`), intents labelled by hand before running.

| Path | Routing accuracy | Claims backed | Answers passed | Required citations | Cited after asof | Median time |
|---|---|---|---|---|---|---|
| Rules | 0.875 (21 of 24) | 97 of 97 | 24 of 24 | 1.0 | 0 | 2.7 ms |
| Model (Groq, openai/gpt-oss-120b) | 0.958 (23 of 24) | 109 of 109 | 24 of 24 | 0.95 | 0 | 3.3 s |

With the model, it wrote 18 answers. 16 first drafts passed the checker, and 2 needed the retry. One model error
(provider not reachable) and the two answers that failed twice fell back to the template. The 3 out-of-scope
questions are always template answers. The rules miss 3 paraphrases: "Is anything about to break?" and "Which
component is to blame?" have no keyword, and "Should I be worried…" hits a what-to-do word.

## Limits and what was left out

- BGL only: the passages and the eval are BGL.
- The checker checks tokens, not meaning. A sentence can cite the right numbers and still be misleading. The
  root-cause wording rule catches one known case ("caused by").
- On the model path, the "What's with your logs?" answer left out the top card in the eval (required citation
  0.95). A required-ID check for the summary is not in yet.
- No conversation memory by design: each question is answered from the moment alone.
- Left out (round-2 plan): A3, A5 to A7. A4 ("Ask why" buttons on other tabs): the panel already handles
  `data-ask`/`data-focus` on any element, but adding the buttons means touching other builds' files.
- Precomputed answers: the code is in (`python -m app.advisor.precompute`); the store is not generated yet.

## Ten questions a reviewer may ask

1. **Can the Advisor make up a number?** The checker blocks a number, node, time or line reference that is not in
   the evidence the sentence cites, and a failed answer is never shown as is.
2. **What does the model see?** Only evidence item sentences and passages: counts, event types, times, IDs, line
   references. Quoted message templates are masked, and a test checks that no raw log line reaches a prompt.
3. **What happens without a key, or when Groq rate-limits?** The template path answers, marked "by rules". The
   trace says why, for example "model failed: provider answered HTTP 429".
4. **Can it look into the future?** No cited item may be dated after the replay time, and a past incident is
   retrievable only once it ended before it. Both are tested.
5. **Why keyword routing?** It is predictable and free. The model routes only questions that no rule matched,
   because in a live test it misrouted "What's with your logs?".
6. **Why is the root cause called "likely"?** It is the event type that came first on the same nodes, an
   association. The checker rejects a sentence that states it as proven.
7. **Where does the confidence come from?** From the weakest cited source on one High/Medium/Low scale: Skeptic
   verdicts, measured forecast tiers, rule-of-thumb root-cause levels.
8. **Does it ever execute anything?** No. Actions are copied word for word from recommendation cards, with their
   approval tags. Out-of-scope requests get a fixed answer saying LogPulse never acts.
9. **How do you know the readability pass changed nothing?** `scripts/snapshot_advisor.py` saved the routes, the
   case files and the passages at 3 BGL moments before and after. The files are byte-identical, and the suite passes.
10. **How fast is it?** About 3 s for the first question at a new moment (the case file runs the pipeline), then a
    few milliseconds on the rules path and about 3 s on the model path.
