"""The investigation's read-only tools (plan section 4).

    get_historical_data(start, end)   streams, activity and detector anomaly points of a region
    build_evidence_graph(start, end)  C3 incidents of a region with their initiator candidates
    transformer_inference(start, end) the N2 transformer's recorded scores and alarm runs over a region
    finish(reason, open_questions)    ends the investigation (handled by the graph, not here)

Every tool clips its span to [asof - 100 h, asof] (the time fence), reuses the existing store functions (no new
correlation logic), and returns a compact summary while the full result stays in a cache keyed by
(system, asof, tool, arguments). The summaries carry counts, categories, times and line numbers only: raw log
text never reaches a controller, so instructions hidden in log lines cannot steer it.

Reads the store (streams, activity, detector runs, C3 groups, evidence graphs) and the transformer scores recorded
by the rolling evaluation (lp2 models folder). Toolbox.call returns {summary, full, cached, ms, span, notes, key}.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from app import store
from app.agents.investigation.config import CONFIG
from lp2 import common
from lp2.groups import GAP

BIN = store.BIN    # the store's 5-minute bin: tool spans start and end on the grid its data is counted on
TOOLS = ("get_historical_data", "build_evidence_graph", "transformer_inference", "finish")

_CACHE_MAX = 512                        # cached tool results: room for many investigations before the oldest go
_SCORE_FILES_CACHED = 8                 # recorded-score files kept loaded: every system x horizon pair fits
_BASELINE_DETECTOR = "D0_error_ratio"   # the error-spike rule is always read, next to the best detector
_GROUP_LIMIT = 1000                     # store.group_list keeps only the largest 40 by default; meant to keep all
_TOP_CATEGORIES = 6                     # categories a region summary lists; the rest stay in the full result
_MAX_LINK_EXAMPLES = 40                 # same-node examples kept per category and direction: bounds big incidents
_MAX_PRECEDENCE_LINKS = 12              # precedence links kept per incident: enough to show the order, bounded
_MAX_CONTEXT_ITEMS = 4                  # services, dependencies and locations per incident: a short report line
_SHOWN_ALARM_RUNS = 6                   # latest alarm runs a summary lists; alarm_runs_total keeps the count
_MAX_INITIATORS = 3                     # initiator candidates per incident: keeps the controller's view short
_DATE_CHARS = 10                        # store._fmt text starts with "YYYY-MM-DD" ...
_CLOCK_FROM = 11                        # ... followed by a space and the clock time

_CATEGORY_SUMMARY_KEYS = ("category", "name", "lines", "nodes", "first_seen", "active_at_start")
_GRAPH_CATEGORY_KEYS = ("category", "name", "first_seen", "first_entity", "first_line", "lines", "entities",
                        "spread_links", "precedes", "preceded_by", "score", "why")
_TALLY_KEYS = ("multi_nodes", "first_on", "led", "followed")
_PRECURSOR_KEYS = ("gap_min", "shared_nodes", "shared_categories")
_ALARM_RUN_SUMMARY_KEYS = ("start", "end", "max_score", "max_t", "samples", "open_start")

_CACHE: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()


def cache_clear() -> None:
    """Empty the tool-result cache shared by every Toolbox."""
    with _cache_lock:
        _CACHE.clear()


def _cache_lookup(key: tuple) -> dict | None:
    """A cached {full, summary}, marked as the most recently used, or None."""
    with _cache_lock:
        result = _CACHE.get(key)
        if result is not None:
            _CACHE.move_to_end(key)
    return result


def _cache_store(key: tuple, result: dict) -> None:
    """Keep a result, dropping the least recently used ones beyond _CACHE_MAX."""
    with _cache_lock:
        _CACHE[key] = result
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)


def fmt_t(timestamp: int | None) -> str:
    """The UTC clock time (HH:MM) of a timestamp, or "?" when there is none."""
    return "?" if timestamp is None else store._fmt(timestamp)[_CLOCK_FROM:]


def span_text(lo: int, hi: int) -> str:
    """A span as text; the end shows only its clock time when it falls on the start's day."""
    start_text, end_text = store._fmt(lo), store._fmt(hi)
    same_day = start_text[:_DATE_CHARS] == end_text[:_DATE_CHARS]
    end_shown = end_text[_CLOCK_FROM:] if same_day else end_text
    return f"{start_text}–{end_shown}"


def _floor_to_bin(timestamp: int) -> int:
    return timestamp // BIN * BIN


def _ceil_to_bin(timestamp: int) -> int:
    return -(-timestamp // BIN) * BIN


def _pick(row: dict, keys: tuple) -> dict:
    """The given keys of a row, in that order."""
    return {key: row[key] for key in keys}


class Toolbox:
    """The tools for one (system, asof). Tools are pure functions of their clipped span, so results are cached.

    `cap` is the earliest time any tool may read (asof - max_lookback_h); `kind` names the system's entities."""

    def __init__(self, system: str, asof: int, horizon: int = 120, cfg: dict | None = None):
        self.system = system
        self.asof = int(asof)
        self.horizon = int(horizon)
        self.cfg = cfg or CONFIG
        self.cap = self.asof - int(self.cfg["max_lookback_h"] * 3600)
        self.kind = store.ENTITY_KIND[system]

    # ------------------------------------------------------------ fence and cache
    def clip(self, start: int, end: int) -> tuple[int, int, list[str]]:
        """Clip a requested span to [asof - max_lookback_h, asof], on 5-minute boundaries."""
        notes = []
        lo, hi = int(start), int(end)
        if hi > self.asof:
            notes.append(f"end clipped to the replay time {fmt_t(self.asof)}")
            hi = self.asof
        if lo < self.cap:
            notes.append(f"start clipped to the {self.cfg['max_lookback_h']} h look-back cap")
            lo = self.cap
        lo = _floor_to_bin(lo)
        hi = min(_ceil_to_bin(hi), self.asof)
        if hi - lo < BIN:   # a span shorter than one bin would read nothing
            lo = max(self.cap, hi - BIN)
        return lo, hi, notes

    def key(self, tool: str, lo: int, hi: int) -> tuple:
        """The cache key of one tool call on a clipped span; only transformer results depend on the horizon."""
        horizon = self.horizon if tool == "transformer_inference" else None
        return (self.system, self.asof, tool, lo, hi, horizon)

    def call(self, tool: str, start: int, end: int) -> dict:
        """Run (or serve from cache) one tool on a span. Returns {summary, full, cached, ms, span, notes, key}."""
        lo, hi, notes = self.clip(start, end)
        cache_key = self.key(tool, lo, hi)
        started = time.perf_counter()
        result = _cache_lookup(cache_key)
        cached = result is not None
        if result is None:
            full, summary = self._runner(tool)(lo, hi)
            result = {"full": full, "summary": summary}
            _cache_store(cache_key, result)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        return {"summary": result["summary"], "full": result["full"], "cached": cached,
                "ms": elapsed_ms, "span": [lo, hi], "notes": notes, "key": cache_key}

    def _runner(self, tool: str) -> Callable[[int, int], tuple[dict, dict]]:
        """The method that computes a tool (KeyError for an unknown tool)."""
        runners = {"get_historical_data": self._historical, "build_evidence_graph": self._graph,
                   "transformer_inference": self._transformer}
        return runners[tool]

    def get(self, tool: str, lo: int, hi: int) -> dict | None:
        """The cached {full, summary} of a tool call on an already clipped span, or None."""
        with _cache_lock:
            return _CACHE.get(self.key(tool, lo, hi))

    # ------------------------------------------------------------ get_historical_data
    def _historical(self, lo: int, hi: int) -> tuple[dict, dict]:
        """get_historical_data: error-like streams, line counts per bin, categories and detector runs of [lo, hi)."""
        in_span = self._streams_in(lo, hi)
        activity = _activity_in(self.system, lo, hi)
        categories = _category_rows(in_span, lo)
        runs, notes = self._anomaly_runs(lo, hi)
        lead_in_end = lo + self.cfg["quiet_lead_in_min"] * 60
        points = _strongest_in_time_order(runs, self.cfg["max_anomaly_points"])
        full = {"span": [lo, hi], "streams": _stream_lists(in_span),
                "bins": {name: values.tolist() for name, values in activity.items()},
                "anomaly_runs": runs, "categories": categories}
        summary = {"start": lo, "end": hi, "hours": round((hi - lo) / 3600, 2),
                   "lines": int(activity["total"].sum()), "error_lines": int(activity["err"].sum()),
                   "error_like_streams": int(in_span["start"].size), "nodes": _node_count(in_span["entity"]),
                   "top_categories": [_pick(row, _CATEGORY_SUMMARY_KEYS) for row in categories[:_TOP_CATEGORIES]],
                   "anomalies": [_pick(point, ("detector", "t", "strength")) for point in points],
                   "anomaly_runs_total": len(runs), "quiet_lead_in": _no_run_before(runs, lo, lead_in_end),
                   "notes": notes}
        return full, summary

    def _streams_in(self, lo: int, hi: int) -> dict:
        """The streams of the C3 window that overlap [lo, hi), as parallel arrays."""
        streams = store.streams(self.system)
        window = store.window(self.system, lo, hi, self.asof)
        ids = window["ids"]
        overlaps = (window["end"] >= lo) & (window["start"] < hi)
        return {"entity": streams.entity[ids][overlaps], "category": streams.category[ids][overlaps],
                "start": window["start"][overlaps], "end": window["end"][overlaps],
                "lines": window["lines"][overlaps], "first_line": streams.first_line[ids][overlaps],
                "severity": streams.sev[ids][overlaps]}

    def _anomaly_runs(self, lo: int, hi: int) -> tuple[list[dict], list[str]]:
        """Detector runs (D0 error-spike rule and the best detector by AP) inside [lo, hi)."""
        try:
            models = store.anomaly_models(self.system)
        except Exception as error:  # detector tables not built: the investigation goes on without anomaly points
            return [], [f"detector scores unavailable ({error})"]
        detectors = [model["id"] for model in models["models"] if model["kind"] == "detector"]
        wanted = dict.fromkeys([_BASELINE_DETECTOR, models["default"]])   # once, if the best is the baseline
        chosen = [detector for detector in wanted if detector in detectors]
        runs = []
        for detector in chosen:
            for region in store.anomalies(self.system, detector, lo, hi, self.asof)["regions"]:
                runs.append(self._anomaly_run(detector, region))
        notes = [] if chosen else ["no detector scores for this system"]
        return sorted(runs, key=lambda run: run["t"]), notes

    def _anomaly_run(self, detector: str, region: dict) -> dict:
        """One flagged detector region as an anomaly run, cut at asof."""
        return {"detector": detector, "name": store.DETECTOR_NAMES[detector], "start": int(region["start"]),
                "end": int(min(region["end"], self.asof)), "t": int(region["peak_t"]),
                "strength": region["strength"], "bins": int(region["bins"])}

    # ------------------------------------------------------------ build_evidence_graph
    def significant(self, group: dict) -> bool:
        """Whether a C3 group counts as an incident: error level, not long-running, and enough lines or nodes."""
        cfg = self.cfg
        return (group["max_severity"] >= cfg["incident_min_severity"] and not group["long_running"]
                and (group["lines"] >= cfg["incident_min_lines"]
                     or group["entities"] >= cfg["incident_min_entities"]))

    def _graph(self, lo: int, hi: int) -> tuple[dict, dict]:
        """build_evidence_graph: the main incident of [lo, hi), its precursors and the largest other incidents."""
        history = self.call("get_historical_data", lo, hi)["full"]
        groups = store.group_list(self.system, lo, hi, self.asof, limit=_GROUP_LIMIT)
        significant = [group for group in groups["shown"] if self.significant(group)]
        main = pick_main(significant, history["anomaly_runs"], self.asof)
        main_key = main["key"] if main else None
        window = store.window(self.system, lo, hi, self.asof)
        precursors = self._precursors(significant, main, window) if main else {}
        chosen = self._chosen_groups(significant, main, precursors)
        incidents = [self._incident(lo, hi, window, group, main_key, precursors.get(group["key"]))
                     for group in chosen]
        full = {"span": [lo, hi], "groups_total": groups["total_groups"], "entities": groups["entities"],
                "significant": len(significant),
                "active_significant": sum(1 for group in significant if group["ongoing"]),
                "small_active": sum(1 for group in groups["shown"]
                                    if group["ongoing"] and not self.significant(group)),
                "main": main_key, "precursors": list(precursors), "incidents": incidents}
        summary = {"start": lo, "end": hi, "groups": groups["total_groups"], "significant_incidents": len(significant),
                   "main_incident": main_key, "precursor_incidents": list(precursors),
                   "incidents": [graph_incident_summary(incident) for incident in incidents]}
        return full, summary

    def _chosen_groups(self, significant: list[dict], main: dict | None, precursors: dict) -> list[dict]:
        """The groups a graph describes: the main one, its precursors, then the largest others (top_incidents)."""
        main_key = main["key"] if main else None
        others = [group for group in significant if group["key"] != main_key and group["key"] not in precursors]
        others.sort(key=_active_then_largest)
        chosen = ([main] if main else []) + [precursor["group"] for precursor in precursors.values()]
        room = self.cfg["top_incidents"] - (1 if main else 0)
        return chosen + others[: max(0, room)]

    def _precursors(self, significant: list[dict], main: dict, window: dict) -> dict:
        """Incidents that ended within the precursor window before the main incident and share nodes or categories
        with it (plan section 6). Latest first, at most `max_precursors`."""
        reach_s = int(self.cfg["precursor_window_h"] * 3600)
        main_nodes = self._nodes_of(window, main["comp"])
        main_categories = set(main["category_lines"])
        found = {}
        for group in sorted(significant, key=lambda group: -group["end"]):
            if not _ended_shortly_before(group, main, reach_s):
                continue
            shared_nodes = len(self._nodes_of(window, group["comp"]) & main_nodes)
            shared_categories = sorted(set(group["category_lines"]) & main_categories)
            if not shared_nodes and not shared_categories:
                continue
            found[group["key"]] = {"group": group, "key": group["key"], "end": group["end"],
                                   "gap_min": round((main["start"] - group["end"]) / 60, 1),
                                   "shared_nodes": shared_nodes, "shared_categories": shared_categories}
            if len(found) >= self.cfg["max_precursors"]:
                break
        return found

    def _nodes_of(self, window: dict, comp: int) -> set[str]:
        """The nodes (entities) of one group in a window."""
        members = window["ids"][window["comp"] == comp]
        return set(store.streams(self.system).entity[members].astype(str))

    def _incident(self, lo: int, hi: int, window: dict, group: dict, main_key: str | None,
                  precursor: dict | None) -> dict:
        """One incident with its categories (evidence graph + per-node firsts) and its context."""
        graph = store.evidence_graph(self.system, lo, hi, self.asof, group["key"])
        detail = store.group_detail(self.system, lo, hi, self.asof, group["key"])
        firsts = self._node_firsts(window, group["comp"])
        context = detail["context"] if detail else {}
        name = store.SHORT_CAT.get(group["dominant_category"], group["dominant_category"])
        incident = {"key": group["key"], "comp": group["comp"], "main": group["key"] == main_key,
                    "precursor": precursor is not None, "precursor_of": main_key if precursor else None}
        if precursor:
            incident.update(_pick(precursor, _PRECURSOR_KEYS))
        incident.update({
            "category": group["dominant_category"], "name": name, "title": self._title(name, group["entities"]),
            "start": group["start"], "end": group["end"], "ongoing": group["ongoing"],
            "duration_min": group["duration_min"], "entities": group["entities"], "lines": group["lines"],
            "severity": group["max_severity"], "category_lines": group["category_lines"],
            "starts_at_region_edge": bool(group["start"] < lo + self.cfg["edge_min"] * 60),
            "categories": _incident_categories(graph, firsts),
            "candidates": [candidate["category"] for candidate in graph["candidates"]],
            "precedence": graph["precedence"][:_MAX_PRECEDENCE_LINKS],
            **_context_lists(context)})
        return incident

    def _title(self, name: str, entities: int) -> str:
        """An incident's title, e.g. "Kernel on 3 midplanes"."""
        plural = "s" if entities != 1 else ""
        return f"{name} on {entities} {self.kind}{plural}"

    def _node_firsts(self, window: dict, comp: int) -> dict:
        """Per category: on how many nodes with 2+ error categories it came first, plus same-node examples.
        Counts over the group's streams (first start per node and category); no new grouping."""
        tallies: dict[str, dict] = {}
        for entity, firsts in self._firsts_by_node(window, comp).items():
            if len(firsts) >= 2:
                _tally_node(tallies, entity, firsts)
        for tally in tallies.values():
            tally["led"] = sorted(tally["led"], key=_link_start)[:_MAX_LINK_EXAMPLES]
            tally["followed"] = sorted(tally["followed"], key=_link_start)[:_MAX_LINK_EXAMPLES]
        return tallies

    def _firsts_by_node(self, window: dict, comp: int) -> dict[str, dict[str, tuple[int, int]]]:
        """For each node of a group, each category's first (start, first line), in stream order."""
        streams = store.streams(self.system)
        members = np.flatnonzero(window["comp"] == comp)
        ids = window["ids"][members]
        rows = zip(streams.entity[ids].astype(str), streams.category[ids].astype(str), window["start"][members],
                   streams.first_line[ids])
        first: dict[tuple, tuple] = {}
        for entity, category, start, line in rows:
            pair = (entity, category)
            if pair not in first or start < first[pair][0]:
                first[pair] = (int(start), int(line))
        by_node: dict[str, dict] = {}
        for (entity, category), start_and_line in first.items():
            by_node.setdefault(entity, {})[category] = start_and_line
        return by_node

    # ------------------------------------------------------------ transformer_inference
    def transformer_horizon(self) -> int:
        """The recorded horizon closest to the requested one (the longer one on a tie)."""
        def distance(horizon: int) -> tuple[int, int]:
            return abs(horizon - self.horizon), -horizon
        return min(self.cfg["transformer_horizons"], key=distance)

    def _transformer(self, lo: int, hi: int) -> tuple[dict, dict]:
        """transformer_inference: the recorded transformer scores and alarm runs of [lo, hi], up to asof."""
        horizon = self.transformer_horizon()
        recorded = _recorded_scores(self.system, horizon)
        about = _transformer_about(self.cfg["transformer_model"], horizon)
        if recorded is None:
            return _no_transformer_scores(lo, hi, about)
        all_times, all_scores, all_alarms = recorded
        inside = (all_times >= lo) & (all_times <= hi) & (all_times <= self.asof)
        times, scores, alarms = all_times[inside], all_scores[inside], all_alarms[inside]
        recorded_period = [int(all_times.min()), int(all_times.max())]
        runs = alarm_runs(times, alarms, scores, self.cfg["alarm_gap_min"] * 60)
        available = bool(times.size)
        full = {"span": [lo, hi], "available": available, "e": times.tolist(), "score": scores.tolist(),
                "alarm": alarms.tolist(), "runs": runs, "recorded_period": recorded_period, **about}
        summary = {"start": lo, "end": hi, "available": available, "samples": int(times.size),
                   "alarm_runs": [_pick(run, _ALARM_RUN_SUMMARY_KEYS) for run in runs[-_SHOWN_ALARM_RUNS:]],
                   "alarm_runs_total": len(runs), **about}
        if available:
            peak = int(np.argmax(scores))
            summary.update({"max_score": round(float(scores[peak]), 4), "max_t": int(times[peak])})
        else:
            summary["why_missing"] = ("recorded scores exist only for the rolling test period "
                                      f"{span_text(*recorded_period)}, at sampled times")
        return full, summary


# ---------------------------------------------------------------- get_historical_data helpers
def _activity_in(system: str, lo: int, hi: int) -> dict:
    """Line and error-line counts of the 5-minute bins from lo's bin to the last bin ending by hi."""
    activity = store.activity_df(system)
    bins = activity["bin"].to_numpy()
    first = np.searchsorted(bins, lo // BIN, "left")
    stop = np.searchsorted(bins, hi // BIN, "left")
    return {"bin": bins[first:stop], "total": activity["total"].to_numpy()[first:stop],
            "err": activity["err"].to_numpy()[first:stop]}


def _category_rows(in_span: dict, lo: int) -> list[dict]:
    """Per error category of the streams: lines, nodes and first appearance, most lines first."""
    category = in_span["category"]
    if not category.size:
        return []
    rows = [_category_row(in_span, category == value, value, lo) for value in np.unique(category.astype(str))]
    rows.sort(key=lambda row: -row["lines"])
    return rows


def _category_row(in_span: dict, members: np.ndarray, category: str, lo: int) -> dict:
    """One category's row; `members` selects its streams."""
    starts = in_span["start"][members]
    first = int(np.argmin(starts))
    return {"category": str(category), "name": store.SHORT_CAT.get(str(category), str(category)),
            "lines": int(in_span["lines"][members].sum()),
            "nodes": int(np.unique(in_span["entity"][members].astype(str)).size),
            "first_seen": int(max(starts[first], lo)), "active_at_start": bool(starts[first] < lo),
            "first_line": int(in_span["first_line"][members][first])}


def _stream_lists(in_span: dict) -> dict:
    """The stream arrays as JSON-ready lists, entity and category as text."""
    lists = {}
    for name, values in in_span.items():
        if name in ("entity", "category"):
            values = values.astype(str)
        lists[name] = values.tolist()
    return lists


def _node_count(entities: np.ndarray) -> int:
    """The number of distinct nodes."""
    return int(np.unique(entities.astype(str)).size) if entities.size else 0


def _strongest_in_time_order(runs: list[dict], limit: int) -> list[dict]:
    """The `limit` strongest runs, in time order."""
    strongest = sorted(runs, key=lambda run: -(run["strength"] or 0))[:limit]
    return sorted(strongest, key=lambda run: run["t"])


def _no_run_before(runs: list[dict], lo: int, lead_in_end: int) -> bool:
    """Whether no run overlaps the region's lead-in [lo, lead_in_end) (a quiet lead-in)."""
    return not any(run["start"] < lead_in_end and run["end"] > lo for run in runs)


# ---------------------------------------------------------------- build_evidence_graph helpers
def _active_then_largest(group: dict) -> tuple:
    """Sort key for the other incidents: active ones first, then most nodes, then most lines."""
    return not group["ongoing"], -group["entities"], -group["lines"]


def _ended_shortly_before(group: dict, main: dict, reach_s: int) -> bool:
    """Whether another group ended before the main incident started, at most reach_s earlier."""
    if group["key"] == main["key"] or group["end"] > main["start"]:
        return False
    return main["start"] - group["end"] <= reach_s


def _empty_tally() -> dict:
    return {"multi_nodes": 0, "first_on": 0, "led": [], "followed": []}


def _tally_node(tallies: dict, entity: str, firsts: dict[str, tuple[int, int]]) -> None:
    """Add one node with 2+ categories to the tallies: which category came first there, who led or followed whom."""
    ordered = sorted(firsts.items(), key=lambda item: item[1][0])
    earliest = ordered[0][1][0]
    tied_first = [category for category, (start, _line) in ordered if start == earliest]
    sole_first = tied_first[0] if len(tied_first) == 1 else None
    for category, first in ordered:
        tally = tallies.setdefault(category, _empty_tally())
        tally["multi_nodes"] += 1
        if category == sole_first:
            tally["first_on"] += 1
            next_category, next_first = ordered[1]
            tally["led"].append(_same_node_link(entity, category, first, next_category, next_first))
        else:
            leader = tied_first[0] if tied_first[0] != category else tied_first[1]
            tally["followed"].append(_same_node_link(entity, leader, firsts[leader], category, first))


def _same_node_link(entity: str, earlier: str, earlier_first: tuple[int, int], later: str,
                    later_first: tuple[int, int]) -> dict:
    """One same-node example: `earlier` appeared on the node before `later`."""
    return {"entity": entity, "from": earlier, "t_from": earlier_first[0], "line_from": earlier_first[1],
            "to": later, "t_to": later_first[0], "line_to": later_first[1]}


def _link_start(link: dict) -> int:
    return link["t_from"]


def _incident_categories(graph: dict, firsts: dict) -> list[dict]:
    """The evidence graph's category rows, each with its per-node firsts."""
    no_firsts = _empty_tally()
    rows = []
    for category in graph["categories"]:
        row = _pick(category, _GRAPH_CATEGORY_KEYS)
        row.update(_pick(firsts.get(category["category"], no_firsts), _TALLY_KEYS))
        rows.append(row)
    return rows


def _context_lists(context: dict) -> dict:
    """The first services, dependencies and locations of an incident's context."""
    return {"services": [service["service"] for service in context.get("services", [])[:_MAX_CONTEXT_ITEMS]],
            "dependencies": [dependency["name"]
                             for dependency in context.get("dependencies", [])[:_MAX_CONTEXT_ITEMS]],
            "locations": context.get("locations", [])[:_MAX_CONTEXT_ITEMS]}


# ---------------------------------------------------------------- transformer_inference helpers
def _transformer_about(model: str, horizon: int) -> dict:
    """What every transformer result says about where its scores come from."""
    return {"model": model, "horizon_min": horizon, "source": "recorded inference from the rolling evaluation",
            "input_window": "the 24 five-minute bins (2 h) before each sample time; some per-bin features compare "
                            "with the trailing 24 h",
            "alarm_rule": "score above that fold's validation threshold for 1 false alarm/day",
            "scores_are": "raw scores, not calibrated probabilities"}


def _no_transformer_scores(lo: int, hi: int, about: dict) -> tuple[dict, dict]:
    """The (full, summary) of a transformer call when no scores were recorded for this system and horizon."""
    full = {"span": [lo, hi], "available": False, "e": [], "score": [], "alarm": [], "runs": [], **about}
    summary = {"start": lo, "end": hi, "available": False, "samples": 0,
               "why_missing": "no recorded transformer scores for this system and horizon", **about}
    return full, summary


@lru_cache(maxsize=_SCORE_FILES_CACHED)
def _recorded_scores(system: str, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The transformer's recorded (sample times, scores, alarms) for a system and horizon, in time order, or None."""
    path = common.MODELS / f"scores_rolling_neural_{system}_H{horizon}.npz"
    if not path.exists():
        return None
    recorded = np.load(path)
    name = CONFIG["transformer_model"]
    if name not in recorded.files:
        return None
    order = np.argsort(recorded["e"], kind="stable")      # the labels (y) in this file are never read
    return (recorded["e"][order].astype(np.int64), recorded[name][order].astype(np.float64),
            recorded[f"alarm1_{name}"][order].astype(bool))


def alarm_runs(times: np.ndarray, alarm: np.ndarray, score: np.ndarray, gap_s: int) -> list[dict]:
    """Runs of alarmed samples; alarmed samples less than gap_s apart belong to one run. `open_start`: the run
    begins at the first sample of the span, so the alarm may have begun earlier."""
    alarmed = np.flatnonzero(alarm)
    if alarmed.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(times[alarmed]) > gap_s) + 1
    runs = []
    for run in np.split(alarmed, breaks):
        peak = run[np.argmax(score[run])]
        runs.append({"start": int(times[run[0]]), "end": int(times[run[-1]]),
                     "max_score": round(float(score[peak]), 4), "max_t": int(times[peak]),
                     "samples": int(run.size), "open_start": bool(run[0] == 0)})
    return runs


# ---------------------------------------------------------------- shared with graph.py and the tests
def pick_main(significant: list[dict], runs: list[dict], asof: int) -> dict | None:
    """The main incident: the significant incident overlapping the latest anomaly point (latest first), else the
    largest one still active at asof, else none."""
    for point in sorted(runs, key=lambda run: -run["t"]):
        overlapping = [group for group in significant if _overlaps(group, point["t"])]
        if overlapping:
            return max(overlapping, key=_size)
    active = [group for group in significant if group["ongoing"]]
    return max(active, key=_size) if active else None


def _overlaps(group: dict, point_t: int) -> bool:
    """Whether a group overlaps an anomaly point, counting the point's bin and GAP after the group's end."""
    return group["start"] <= point_t + BIN and group["end"] + GAP >= point_t


def _size(group: dict) -> tuple:
    return group["entities"], group["lines"]


def graph_incident_summary(incident: dict) -> dict:
    """What a controller sees of one incident: counts, times, categories and line numbers, never raw text."""
    by_category = {category["category"]: category for category in incident["categories"]}
    initiators = [by_category[key] for key in incident["candidates"] if key in by_category][:_MAX_INITIATORS]
    most_lines_first = sorted(incident["categories"], key=lambda category: -category["lines"])
    summary = {"key": incident["key"], "title": incident["title"], "main": incident["main"],
               "precursor": incident.get("precursor", False)}
    if incident.get("precursor"):
        summary.update({"ended_before_main_min": incident["gap_min"], "shared_nodes": incident["shared_nodes"]})
    summary.update({"start": incident["start"], "end": incident["end"], "ongoing": incident["ongoing"],
                    "nodes": incident["entities"], "lines": incident["lines"],
                    "categories": [category["name"] for category in most_lines_first],
                    "starts_at_region_edge": incident["starts_at_region_edge"],
                    "initiators": [_initiator_summary(category) for category in initiators]})
    return summary


def _initiator_summary(category: dict) -> dict:
    """What a controller sees of one initiator candidate."""
    return {"category": category["category"], "name": category["name"], "first_seen": category["first_seen"],
            "first_node": category["first_entity"], "came_before": category["precedes"],
            "came_after": category["preceded_by"], "spread_links": category["spread_links"],
            "first_on_nodes": category["first_on"], "multi_type_nodes": category["multi_nodes"],
            "line": category["first_line"]}
