# Correlation Agent (Build 1)

Scope: BGL. Code: `app/agents/investigation/`, the shared language-model client `app/llm.py`, the Correlation tab
panel `app/static/js/investigation.js`. The plan it follows is "Correlation Agent: agentic investigation plan
(LangGraph)".

## 1. What it does

At a replay time, the Correlation Agent investigates the errors logged before that time: it decides what to read,
how far back to look and when it has enough. Deterministic tools supply every fact (log streams, detector anomaly
points, incident groups, recorded transformer scores), and two deterministic steps rank the root-cause candidates
of the main incident and pick the evidence for and against. The result is a report with a named root cause and a
rule-of-thumb confidence, or "insufficient evidence", plus a step-by-step trace of how the agent got there.

## 2. The flow

| # | Step | File and function |
|---|---|---|
| 1 | The pipeline calls the agent at the replay time `asof` | `app/agents/pipeline.py` (`AGENTS["correlation"]`) → `investigation/__init__.py` `run` |
| 2 | **intake** reads the 2 h before `asof` as region R1: streams, error counts, detector anomaly points, quiet lead-in | `graph.py` `intake` → `tools.py` `Toolbox.call("get_historical_data")` → `Toolbox._historical` |
| 3 | **investigator** shows the controller a compact view (counts, categories, times, node names, line numbers) and gets one or two tool calls, or finish | `graph.py` `investigator`; `llm_controller.py` `LLMController.decide` (with a key) or `controller.py` `RuleController.decide` |
| 4 | A decision that fails or is invalid is replaced by the rule controller's decision for that step; the trace says `rule` and why | `graph.py` `_ask_controller`, `_invalid_reason` |
| 5 | **tools** runs the calls through the cache and the time fence: look further back (regions that touch are merged), build the evidence graph, read the transformer | `graph.py` `tools`; `tools.py` `Toolbox.clip`, `Toolbox._graph`, `Toolbox._transformer` |
| 6 | The evidence graph groups error streams into incidents (C3 union-find), picks the main incident (the one overlapping the latest anomaly, else the largest still active) and finds precursor incidents (ended up to 2 h before, sharing nodes or categories) | `tools.py` `Toolbox._graph`, `pick_main`; `app/store.py` `group_list`, `evidence_graph`, `group_detail`; `lp2/groups.py` |
| 7 | The loop stops at finish, after 6 steps, or after two steps that added nothing | `graph.py` `_forced_stop`, `route` |
| 8 | **ranking** scores every category of the main incident and every precursor initiator: 0.35 precedence + 0.25 cross-node + 0.20 transformer + 0.20 support | `graph.py` `ranking_node`, `ranking_candidates`; `ranking.py` `rank` |
| 9 | **evidence** picks up to 4 supporting and 3 contradicting items, sets the confidence, writes limitations and the timeline | `graph.py` `evidence_node`; `report.py` `build`, `select_evidence`, `confidence` |
| 10 | The report is put back into the original agent's output shape; if anything raised, the original Correlation Agent answers instead | `__init__.py` `result_from_state`, `_fallback`; `app/agents/correlation.py` `run` |
| 11 | The Correlation tab shows the report and the trace above the incident view | `app/static/js/investigation.js` `renderInvestigation`, called from `agents.js` `detailCorrelation` |

## 3. What it reads and what it hands on

**Reads** (always clipped to `asof`, never more than 100 h back): the stream table `ui/bgl_streams`, activity bins,
detector scores `ui/bgl_detect`, and the transformer's recorded scores
`models/scores_rolling_neural_bgl_H{30,60,120}.npz` (score and alarm flag; the label field `y` in that file is never
read). Raw log lines are read only by the dashboard and the hand-check script, never by the controller or the
language model.

**Hands on:** `output.incidents[]` in the same shape as before (the main incident first, its `root_cause` from the
investigation), which the Prediction and Recommendation agents read unchanged; and `output.report`, which the
Correlation tab shows.

## 4. Measured numbers

From `reports/correlation_bgl.json` (also in `docs/RESULTS.md`, section 2), the C3 grouping the evidence graph uses:

| Incidents | Purity | Fragmentation (mean) | Median duration | p95 duration | Largest incident |
|---|---|---|---|---|---|
| 3,460 | 0.991 | 1.36 | 0.2 min | 44 min | 17.2 % of lines |

Purity and fragmentation are scored against alert labels, which are themselves cut by time gaps, so these two
numbers favour time-only grouping; they say the groups rarely mix labelled and unlabelled lines, not that the root
cause is right.

From `reports/correlation_handcheck.json`, five BGL incidents (the warned cases in `reports/demo_cases.json`), run
just after each one ended:

| Incident | Named root cause | Confidence | Score | Draft judgement |
|---|---|---|---|---|
| 2005-11-25 09:47 | Network errors | Medium | 0.59 | plausible as a description, weak as a cause |
| 2005-12-01 17:17 | Kernel errors | High | 0.79 | about a different, earlier incident |
| 2005-11-24 17:36 | Memory errors | Medium | 0.56 | plausible |
| 2005-11-21 20:20 | Memory errors (earlier incident) | Medium | 0.68 | doubtful |
| 2005-09-21 01:01 | Scheduler errors | High | 0.79 | plausible |

The judgements are drafts and need a person. The transformer component was 0 in all five: no alarm run near any of
them. There is no root-cause accuracy for BGL: the logs carry no root-cause labels.

## 5. Known limits and what was left out

- The root cause is the category that came first and led on the same nodes: association in time and place, not
  proven cause.
- Confidence uses the plan's thresholds on score and margin. They are rule of thumb, not calibrated.
- An earlier (precursor) incident's initiator counts as "first" and can outrank the main incident's own categories.
  That happened in hand-check case 4.
- A failure smaller than 50 lines and 5 nodes is not a significant incident, so the agent may investigate a nearby
  larger one instead (hand-check case 2).
- The "kernel errors" category includes INFO-level kernel messages.
- The transformer reads recorded scores from the rolling evaluation, which exist only at sampled times. Saving the
  weights for live inference (plan step 7) was left for the next retrain.
- The plan reuses `rank_initiators` and `incident_report` from `lp2/groups.py`, which are not in the repo. Their work
  is done by `store.evidence_graph` (initiator order), the per-node first counts in `tools.py` (cross-node
  consistency) and `report.py` (the report).
- The language-model controller is tested with a mocked client only. No key was set on the build machine, and the
  default model `openai/gpt-oss-120b` has not been checked against Groq.
- BGL only. Thunderbird was not built, tested or reported.

## 6. Questions a reviewer might ask

1. **How do you know the named root cause is right?** We don't measure it: BGL has no root-cause labels. A
   hand-check of five incidents is in `reports/correlation_handcheck.json`. Its drafts say three plausible (one of
   them only weakly), one doubtful and one about a different incident, and a person still has to review them.
2. **Is it really agentic if the rule controller runs?** Without a key, no: the rules decide, with the same tools and
   limits. With `GROQ_API_KEY` set the model chooses the tools, the regions and when to stop, and the trace marks every
   step `groq` or `rule`.
3. **Can the language model invent facts?** It only chooses actions; it never writes the report. Every number comes
   from the tools and the two deterministic nodes, and an invalid decision is replaced by the rule controller's.
4. **Can it see the future or the labels?** Every tool clips to `asof`, and a test checks this on real BGL tables.
   The label field in the transformer score files is never read.
5. **Where do the weights 0.35 / 0.25 / 0.20 / 0.20 come from?** From the plan, chosen by hand. There are no labels
   to fit them on. They are in one dict in `config.py`.
6. **What does the transformer add?** In the five hand-checked cases, nothing: there was no alarm near any of them,
   so the component was 0. When no scores are recorded at all, the component is dropped and the other weights are
   renormalised; `limitations` says so.
7. **What does "High confidence" mean?** Score at least 0.70, a margin of at least 0.15 over the runner-up, and no
   strong contradiction (the plan's table). It is not a probability, and the tab says so.
8. **What happens if the investigation crashes?** The original Correlation Agent answers instead. The trace gets a
   `fallback` row and the output gets `investigation_error`. A test covers this.
9. **Why did it name a category from an earlier incident?** Plan section 6 makes initiators of incidents that ended
   up to 2 h before, and share nodes or categories with the main one, into candidates. They get full "first" credit,
   which can over-rank them (hand-check case 4).
10. **Does any log text reach the language model?** No. The prompt holds only counts, categories, times, node names
    and line numbers, and a test checks the prompt. Raw lines appear only on the dashboard and in the hand-check file.
11. **Can it run forever or cost a lot?** No. It stops after 6 steps or two idle steps, the look-back is capped at
    100 h, and a repeated call still counts as a step. The client stops after 200 calls per server start
    (`LLM_MAX_CALLS`), and after one failure the rest of an investigation uses the rules.
