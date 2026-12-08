"""Case file: everything the other agents know at one replay moment, as evidence items with stable IDs.

Reads the batch pipeline's result once (`run_pipeline`: Correlation, Prediction and Recommendation agents), the
default detector's anomalies with the Skeptic's verdicts (`store.anomalies`, `skeptic.review`) and service health
(`store.service_health`). No agent is re-implemented here: this module only renames what they returned.

Returns a dict with `context` (system, replay time, horizon, region), `items` (evidence ID -> item, see
evidence.py), `sections` (the IDs of each part, in order), `limits` and the agents' `headlines`. Cached per
(system, replay time, horizon, region start). Nothing in it is dated after the replay time.
"""
from __future__ import annotations

from functools import lru_cache

from app import skeptic, store
from app.advisor.evidence import (FORECAST_CONFIDENCE, ROOT_CAUSE_CONFIDENCE, VERDICT_CONFIDENCE, clock,
                                  confidence, count, duration, make_item, plural, when)
from app.agents.base import Ctx
from app.agents.pipeline import run_pipeline

CASE_CACHE_SIZE = 32          # a demo visits a handful of moments; each case file holds one pipeline result
WATCHLIST_ROWS = 5            # the watchlist's top rows are enough to answer "which nodes"
UNHEALTHY = ("critical", "warning")   # the service statuses worth an item of their own; "ok" rows are only counted
OVERVIEW_MARGIN_S = 3 * 3600  # an anomaly's link opens the Overview with 3 h either side, so it is seen in context
SECTIONS = ("anomalies", "correlation", "prediction", "recommendation", "service_health", "lines")


@lru_cache(maxsize=CASE_CACHE_SIZE)
def case_file(system: str, asof: int, horizon: int = 120, start: int | None = None) -> dict:
    """The case file for one replay moment (cached)."""
    ctx = Ctx(system=system, asof=int(asof), horizon=int(horizon), start=start)
    run = run_pipeline(ctx)
    builder = _Builder(ctx)
    builder.add_anomalies()
    builder.add_correlation(run.get("correlation") or {})
    builder.add_prediction(run.get("prediction") or {})
    builder.add_recommendation(run.get("recommendation") or {})
    builder.add_service_health()
    return {"context": {"system": system, "asof": ctx.asof, "horizon": ctx.horizon, "start": start,
                        "window": [ctx.lo, ctx.asof], "entity_kind": store.ENTITY_KIND[system]},
            "items": builder.items, "sections": builder.sections, "limits": builder.limits,
            "headlines": {name: (run.get(name) or {}).get("headline") for name in
                          ("correlation", "prediction", "recommendation")},
            "pipeline_ms": run.get("ms")}


class _Builder:
    """Collects items section by section, keeping insertion order and one item per ID."""

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.kind = store.ENTITY_KIND[ctx.system]
        self.items: dict[str, dict] = {}
        self.sections: dict[str, list[str]] = {name: [] for name in SECTIONS}
        self.limits: list[str] = []

    def add(self, section: str, item: dict) -> None:
        """Store the item under its ID; a later item with the same ID replaces it but keeps its place."""
        if item["id"] not in self.items:
            self.sections[section].append(item["id"])
        self.items[item["id"]] = item

    def add_line(self, line_no: int, what: str, time: int | None = None) -> str:
        """A raw-line reference (`L:<line number>`): what the line is, never its text."""
        item_id = f"L:{int(line_no)}"
        if item_id not in self.items:
            self.add("lines", make_item(item_id, "line", f"Log line {count(line_no)}",
                                        f"Log line {count(line_no)}: {what}.", facts={"line_no": int(line_no)},
                                        time=time, link={"line": int(line_no)}))
        return item_id

    # ---------------------------------------------------------------- anomalies and Skeptic verdicts
    def add_anomalies(self) -> None:
        """A1..An for the default detector's anomalies in the window, with the Skeptic's verdicts, and summary A."""
        ctx = self.ctx
        detector = store.anomaly_models(ctx.system)["default"]
        found = store.anomalies(ctx.system, detector, ctx.lo, ctx.asof, ctx.asof, ctx.horizon)
        reviewed = skeptic.review(ctx.system, found, ctx.asof)
        regions = reviewed["regions"]
        for number, region in enumerate(regions, start=1):
            self.add("anomalies", self._anomaly(f"A{number}", region, reviewed["name"], detector))
        self.add("anomalies", self._anomaly_summary(regions, reviewed["name"]))

    def _anomaly(self, item_id: str, region: dict, detector_name: str, detector: str) -> dict:
        asof = self.ctx.asof
        verdict = region.get("verdict", "not checked")
        strength = ""
        if region.get("strength") is not None:
            strength = f", peak {region['strength']}× the threshold at {when(region['peak_t'], asof)}"
        text = (f"Anomaly from {when(region['start'], asof)} to {when(region['end'], asof)} UTC "
                f"({plural(region['bins'], 'five-minute bin')}{strength}), flagged by {detector_name}: "
                f"{verdict} by the Skeptic.")
        margin = OVERVIEW_MARGIN_S
        return make_item(item_id, "anomaly", f"Anomaly {item_id}", text, details=region.get("skeptic_notes", []),
                         facts={"start": region["start"], "end": region["end"], "peak_t": region["peak_t"],
                                "bins": region["bins"], "strength": region.get("strength"), "verdict": verdict,
                                "checks": region.get("skeptic_checks", {}), "detector": detector_name},
                         time=region["end"], link={"page": "overview", "m": detector,
                                                    "from": region["start"] - margin, "to": region["end"] + margin},
                         confidence=confidence(VERDICT_CONFIDENCE.get(verdict), f"Skeptic verdict: {verdict}"))

    def _anomaly_summary(self, regions: list[dict], detector_name: str) -> dict:
        ctx = self.ctx
        verdicts = [r.get("verdict") for r in regions]
        tally = {v: verdicts.count(v) for v in ("confirmed", "downgraded", "rejected")}
        hours = (ctx.asof - ctx.lo) / 3600
        text = (f"In the {hours:g} h before {clock(ctx.asof)} UTC the default detector ({detector_name}) flagged "
                f"{plural(len(regions), 'anomaly', 'anomalies')}: {tally['confirmed']} confirmed, "
                f"{tally['downgraded']} downgraded and {tally['rejected']} rejected by the Skeptic.")
        return make_item("A", "anomaly_summary", "Anomalies in the window", text,
                         facts={"total": len(regions), **tally, "detector": detector_name, "hours": hours},
                         time=ctx.asof, link={"page": "overview"})

    # ---------------------------------------------------------------- Correlation Agent
    def add_correlation(self, result: dict) -> None:
        """I1.. (main incident first), RC, E1.. (evidence for, then against) and LIM1.. from the Correlation Agent."""
        output = result.get("output") or {}
        report = output.get("report") or {}
        incidents = sorted(output.get("incidents", []), key=lambda incident: not incident.get("main"))
        for number, incident in enumerate(incidents, start=1):
            self.add("correlation", self._incident(f"I{number}", incident))
        main_key = incidents[0]["key"] if incidents else None
        if report:
            self.add("correlation", self._root_cause(report, main_key))
            self._add_evidence_for_and_against(report, main_key)
        for number, limit in enumerate(report.get("limitations", []), start=1):
            self.add("correlation", make_item(f"LIM{number}", "limit", "Known limit", limit))
            self.limits.append(limit)

    def _incident(self, item_id: str, incident: dict) -> dict:
        asof = self.ctx.asof
        state = "still active" if incident.get("ongoing") else "ended"
        text = (f"{incident['name']} on {plural(incident['entities'], self.kind)} from "
                f"{when(incident['start'], asof)} to {when(incident['end'], asof)} UTC ({state}), "
                f"{count(incident['lines'])} lines, {incident['impact']} impact.")
        details = [f"Categories: {', '.join(store.SHORT_CAT.get(c, c) for c in incident.get('categories', []))}.",
                   f"Services: {', '.join(incident.get('services') or ['none named'])}."]
        return make_item(item_id, "incident", f"Incident {incident['key']}", text, details=details,
                         facts={"key": incident["key"], "name": incident["name"], "category": incident["category"],
                                "entities": incident["entities"], "lines": incident["lines"],
                                "start": incident["start"], "end": incident["end"], "impact": incident["impact"],
                                "ongoing": incident.get("ongoing"), "main": bool(incident.get("main"))},
                         time=min(int(incident["end"]), asof),
                         link={"page": "agents", "tab": "correlation", "g": incident["key"]})

    def _root_cause(self, report: dict, incident_key: str | None) -> dict:
        root_cause, level = report.get("root_cause"), report.get("confidence", {}).get("level")
        link = {"page": "agents", "tab": "correlation", "g": incident_key}
        if not root_cause:
            return self._no_root_cause(report, link)
        asof = self.ctx.asof
        title = (report.get("incident") or {}).get("title", "the main incident")
        line_id = self.add_line(root_cause["first_line"], f"first {root_cause['name'].lower()} line, on "
                                f"{root_cause['first_entity']}", root_cause["first_seen"])
        text = (f"Root cause candidate of {title.lower()}: {root_cause['name'].lower()} ({level} confidence, "
                f"score {root_cause['score']:.2f}), first seen on {root_cause['first_entity']} at "
                f"{when(root_cause['first_seen'], asof)} UTC ({line_id}).")
        alternatives = [f"{alt['name'].lower()} {alt['score']:.2f}" for alt in report.get("alternatives", [])[:3]]
        details = []
        if alternatives:
            details.append(f"Alternatives: {', '.join(alternatives)}.")
        details.append(f"Confidence rule: {report['confidence'].get('rule', '')}")
        return make_item("RC", "root_cause", "Root cause", text, details=details,
                         facts={"named": True, "name": root_cause["name"], "category": root_cause["category"],
                                "score": root_cause["score"], "confidence": level,
                                "first_entity": root_cause["first_entity"], "first_seen": root_cause["first_seen"],
                                "first_line": root_cause["first_line"], "incident": title,
                                "alternatives": report.get("alternatives", [])[:3]},
                         time=root_cause["first_seen"], link=link,
                         confidence=confidence(ROOT_CAUSE_CONFIDENCE.get(level),
                                               f"root cause: {level} (rule of thumb, not measured)"))

    def _no_root_cause(self, report: dict, link: dict) -> dict:
        """RC when the investigation named no root cause: its first open question says why."""
        questions = report.get("investigation", {}).get("open_questions") or ["no root cause was named"]
        return make_item("RC", "root_cause", "Root cause", f"No root cause named: {questions[0]}",
                         facts={"named": False}, time=self.ctx.asof, link=link,
                         confidence=confidence("Low", "root cause: insufficient evidence"))

    def _add_evidence_for_and_against(self, report: dict, incident_key: str | None) -> None:
        rows = [("for", row) for row in report.get("supporting", [])]
        rows += [("against", row) for row in report.get("contradicting", [])]
        for number, (stance, row) in enumerate(rows, start=1):
            line_ids = [self.add_line(line_no, f"cited {stance} the root cause") for line_no in row.get("lines", [])]
            label = "For" if stance == "for" else "Against"
            self.add("correlation", make_item(
                f"E{number}", "evidence", f"Evidence {label.lower()} the root cause", f"{label}: {row['text']}.",
                facts={"stance": stance, "kind": row.get("kind"), "lines": line_ids}, time=self.ctx.asof,
                link={"page": "agents", "tab": "correlation", "g": incident_key}))

    # ---------------------------------------------------------------- Prediction Agent
    def add_prediction(self, result: dict) -> None:
        """R30..R360 (the main forecast overrides its own horizon), TTI, NW and N1.. from the Prediction Agent."""
        output = result.get("output") or {}
        for row in output.get("horizons", []):
            self.add("prediction", self._horizon(row))
        if output.get("available"):
            self.add("prediction", self._main_forecast(output))
        elif f"R{self.ctx.horizon}" not in self.items:
            reason = output.get("reason", "no forecast")
            self.add("prediction", make_item(f"R{self.ctx.horizon}", "forecast", "Forecast",
                                             f"No forecast at this moment: {reason}.", facts={"available": False},
                                             time=self.ctx.asof, link={"page": "agents", "tab": "prediction"}))
        self.add("prediction", self._time_to_incident(output.get("time_to_incident")))
        self._add_watchlist(output.get("watchlist") or {})

    def _horizon(self, row: dict) -> dict:
        horizon = row["horizon_min"]
        link = {"page": "agents", "tab": "prediction"}
        if not row.get("available"):
            return make_item(f"R{horizon}", "forecast", f"Forecast, {duration(horizon)}",
                             f"No forecast for the next {duration(horizon)} at this moment: {row['reason']}.",
                             facts={"available": False, "horizon_min": horizon}, time=self.ctx.asof, link=link)
        conf = row.get("confidence") or {}
        text = (f"Forecast at {when(row['at'], self.ctx.asof)} UTC: {row['tier']} risk ({row['probability']:.2f}) "
                f"of a new incident within {duration(horizon)}.")
        return make_item(f"R{horizon}", "forecast", f"Forecast, {duration(horizon)}", text,
                         details=[f"Measured: {conf['text']}."] if conf.get("text") else [],
                         facts={"available": True, "horizon_min": horizon, "tier": row["tier"],
                                "probability": row["probability"], "at": row["at"], "pattern": row.get("pattern"),
                                "hit_rate": conf.get("hit_rate"), "base_rate": conf.get("base_rate")},
                         time=row["at"], link=link,
                         confidence=confidence(FORECAST_CONFIDENCE.get(conf.get("level")),
                                               f"forecast tier: {conf.get('level', 'not measured')}"))

    def _main_forecast(self, output: dict) -> dict:
        horizon, conf = output["horizon"], output["confidence"]
        patterns = [f"{p['name']} ({p['share']:.0%})" for p in output.get("patterns", [])]
        drivers = [f"{d['short']}: {d['value_text']} (+{d['contribution']:.3f})" for d in output.get("drivers", [])[:3]]
        episodes = output.get("alarm_episodes", [])
        details = [f"Measured: {conf.get('text', 'not measured')}."]
        if patterns:
            details.append(f"Risk patterns: {', '.join(patterns)}.")
        if drivers:
            details.append(f"Top drivers: {'; '.join(drivers)}.")
        if episodes:
            details.append(f"{plural(len(episodes), 'alarm episode')} in the window.")
        text = (f"Forecast at {when(output['at'], self.ctx.asof)} UTC: {output['tier']} risk "
                f"({output['probability']:.2f}) of a new incident within {duration(horizon)}.")
        return make_item(f"R{horizon}", "forecast", f"Forecast, {duration(horizon)}", text, details=details,
                         facts={"available": True, "horizon_min": horizon, "tier": output["tier"],
                                "probability": output["probability"], "at": output["at"], "alarm": output["alarm"],
                                "hit_rate": conf.get("hit_rate"), "base_rate": conf.get("base_rate"),
                                "patterns": [p["name"] for p in output.get("patterns", [])],
                                "drivers": [d["short"] for d in output.get("drivers", [])[:3]]},
                         time=output["at"], link={"page": "agents", "tab": "prediction"},
                         confidence=confidence(FORECAST_CONFIDENCE.get(conf.get("level")),
                                               f"forecast tier: {conf.get('level', 'not measured')}"))

    def _time_to_incident(self, estimate: dict | None) -> dict:
        link = {"page": "agents", "tab": "prediction"}
        if not estimate:
            return make_item("TTI", "estimate", "Time to incident", "No time-to-incident estimate at this moment: "
                             "no horizon has an eligible forecast.", facts={"available": False},
                             time=self.ctx.asof, link=link)
        text = f"Estimate, not a countdown: {estimate['text']}."
        return make_item("TTI", "estimate", "Time to incident", text,
                         facts={"available": True, "tier": estimate.get("tier"),
                                "within_min": estimate.get("within_min")},
                         time=self.ctx.asof, link=link)

    def _add_watchlist(self, watchlist: dict) -> None:
        link = {"page": "agents", "tab": "prediction"}
        if not watchlist.get("available"):
            reason = watchlist.get("reason", "not run")
            self.add("prediction", make_item("NW", "watchlist", "Node watchlist",
                                             f"Node watchlist not available: {reason}.", time=self.ctx.asof,
                                             link=link))
            return
        base = watchlist.get("base_rate", {})
        text = (f"Node watchlist (experimental), ranked at {when(watchlist['at'], self.ctx.asof)} UTC: will a node "
                f"log an alert line in the next {watchlist['horizon_h']} h? A random node does so "
                f"{base.get('val', 0):.0%} of the time on validation and {base.get('test', 0):.0%} on test.")
        self.add("prediction", make_item("NW", "watchlist", "Node watchlist", text, facts={"base_rate": base},
                                         time=watchlist["at"], link=link))
        for node in watchlist.get("nodes", [])[:WATCHLIST_ROWS]:
            self.add("prediction", self._watch_node(node, watchlist))

    def _watch_node(self, node: dict, watchlist: dict) -> dict:
        text = (f"{node['node']} (midplane {node['midplane']}) is rank {node['rank']}, {node['tier']} tier, on the "
                f"node watchlist; nodes at this tier alerted {node['hit_rate']:.0%} of the time on test and "
                f"{node['hit_rate_val']:.0%} on validation.")
        return make_item(f"N{node['rank']}", "watch_node", f"Watchlist node {node['node']}", text,
                         details=[f"{reason}." for reason in node.get("reasons", [])],
                         facts={"node": node["node"], "midplane": node["midplane"], "tier": node["tier"],
                                "hit_rate": node["hit_rate"], "hit_rate_val": node["hit_rate_val"]},
                         time=watchlist["at"], link={"page": "agents", "tab": "prediction"},
                         confidence=confidence("Low", "experimental node watchlist"))

    # ---------------------------------------------------------------- Recommendation Agent
    def add_recommendation(self, result: dict) -> None:
        """C1.. from the Recommendation Agent's cards, in its priority order."""
        cards = (result.get("output") or {}).get("cards", [])
        for number, card in enumerate(cards, start=1):
            self.add("recommendation", self._card(f"C{number}", card))

    def _card(self, item_id: str, card: dict) -> dict:
        steps = [f"Step {a['step']}: {a['text']} ({a['approval'].lower()})" for a in card["actions"]]
        conf = card.get("confidence") or {}
        priority = card["priority"]
        text = (f"Card {priority.get('rank', item_id[1:])}, {card['title']}: {card['wording']['text']} Priority "
                f"{priority['score']:g} (risk × impact / effort); impact {card['impact'].get('level', 'n/a')}.")
        details = [*steps, card["root_cause"]["text"] + ".", card["time_to_failure"]["text"] + ".",
                   f"Expected recovery: {card['expected_recovery']['text']}.",
                   f"Confidence: {conf.get('text', conf.get('level', 'n/a'))}.",
                   f"Playbook entry: {card['playbook']['id']}."]
        for line in card["evidence"].get("lines", [])[:2]:
            self.add_line(line["line_no"], f"evidence for the {card['title'].lower()} card")
        return make_item(item_id, "card", f"Card: {card['title']}", text, details=details,
                         facts={"title": card["title"], "category": card["category"],
                                "verb": card["wording"]["verb"], "wording": card["wording"]["text"],
                                "actions": [a["text"] for a in card["actions"]],
                                "needs_approval": [a["needs_approval"] for a in card["actions"]],
                                "priority": priority["score"], "playbook": card["playbook"]["id"],
                                "risk": card["risk"].get("level")},
                         time=card["asof"], link={"page": "agents", "tab": "recommendation"},
                         confidence=confidence(FORECAST_CONFIDENCE.get(conf.get("level")),
                                               f"card: {conf.get('level', 'n/a')}"))

    # ---------------------------------------------------------------- service health
    def add_service_health(self) -> None:
        """S (counts by status) and S1.. for each critical or warning service."""
        health = store.service_health(self.ctx.system, self.ctx.asof)
        counts = health["counts"]
        text = (f"Service health in the hour before {clock(self.ctx.asof)} UTC: {counts['critical']} critical and "
                f"{counts['warning']} warning of {health['total']} services, judged on error-like log lines "
                f"against the 24 h before.")
        self.add("service_health", make_item("S", "service_summary", "Service health", text, facts=counts,
                                             time=self.ctx.asof, link={"page": "agents", "tab": "correlation"}))
        unhealthy = [row for row in health["services"] if row["status"] in UNHEALTHY]
        for number, row in enumerate(unhealthy, start=1):
            text = (f"{row['service']}: {row['status']}, {count(row['last_hour'])} error-like lines in the last hour "
                    f"against {row['usual_per_hour']:g} per hour usually ({row['ratio']:g}×).")
            self.add("service_health", make_item(f"S{number}", "service", row["service"], text, facts=row,
                                                 time=self.ctx.asof, link={"page": "agents", "tab": "correlation"}))
