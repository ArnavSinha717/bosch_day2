"""Read-only data access for the Day 2 dashboard.

Every function takes an explicit system / time / horizon context. Replay mode passes `asof` (epoch seconds, a
5-minute boundary): only observations strictly before it are used, and correlated groups are recomputed from the
streams as they looked at that moment (groups.py). Nothing here writes to the analytics outputs.
"""
from __future__ import annotations

import json
import math
import pickle
import re
import threading
from functools import lru_cache

import numpy as np
import polars as pl

from lp2 import common as C
from lp2.groups import GAP, codes, merge
from lp2.playbook import (ACTIONS, CAT_DEPENDENCY, CAT_NAMES, NEXT_ACTION, PATTERNS, SHORT_CAT, category_of_feature,
                          describe_feature, pattern_of, service_of, short_feature)
from lp2.uidata import FOLDS, HORIZONS, MODEL, UI, calibrate, fold_path, tier_of

SYSTEMS = ("bgl", "thunderbird")
NAMES = {"bgl": "BGL (Blue Gene/L)", "thunderbird": "Thunderbird", "hadoop": "Hadoop (root cause only)"}
ENTITY_KIND = {"bgl": "midplane", "thunderbird": "node"}
BIN = C.BIN_S
LONG_S = 24 * 3600     # groups longer than this are listed but not shaded on the overview (they would cover it)
_lock = threading.Lock()


def _check(system: str):
    if system not in SYSTEMS:
        raise KeyError(f"unknown system {system!r}")


# ------------------------------------------------------------------ templates
_BGL_COMP = re.compile(r"^([A-Z_]+) (INFO|WARNING|SEVERE|ERROR|FATAL|FAILURE|UNKNOWN)\b")
_TB_PROG = re.compile(r"^([A-Za-z0-9_./\-]+(?:\([A-Za-z0-9_]+\))?)(?:\[[^\]]*\])?:")


def component_of(system: str, template: str) -> str | None:
    """Program/component named at the start of the message (from the message text itself)."""
    m = (_BGL_COMP if system == "bgl" else _TB_PROG).match(template or "")
    return m.group(1) if m else None


@lru_cache(maxsize=4)
def templates(system: str) -> dict[int, dict]:
    _check(system)
    t = pl.read_parquet(C.TEMPLATES / f"{system}.parquet",
                        columns=["tpl", "template", "sample", "category", "lexsev", "first_line", "n"])
    return {r["tpl"]: {**r, "component": component_of(system, r["template"])} for r in t.iter_rows(named=True)}


def tpl_info(system: str, tpl: int) -> dict:
    r = templates(system).get(int(tpl))
    if r is None:
        return {"tpl": int(tpl), "template": None, "category": None, "lexsev": None, "component": None}
    return {"tpl": int(tpl), "template": r["template"], "category": r["category"], "lexsev": r["lexsev"],
            "component": r["component"]}


# ------------------------------------------------------------------ activity
@lru_cache(maxsize=4)
def activity_df(system: str) -> pl.DataFrame:
    _check(system)
    return pl.read_parquet(UI / f"{system}_activity.parquet")


def categories(system: str) -> list[str]:
    return sorted(c[4:] for c in activity_df(system).columns if c.startswith("cat_"))


def data_range(system: str) -> tuple[int, int]:
    b = activity_df(system)["bin"]
    return int(b.min()) * BIN, int(b.max()) * BIN + BIN


def activity(system: str, lo: int, hi: int, asof: int | None, series: list[str], points: int = 900) -> dict:
    df = activity_df(system)
    end = hi if asof is None else min(hi, asof)
    allowed = {"total", "warn", "err", "fatal", "nodes", "err_nodes", "alerts"} | {f"cat_{c}" for c in categories(system)}
    series = [s for s in series if s in allowed]
    if "alerts" in series and asof is not None:
        series.remove("alerts")          # benchmark labels are retrospective only
    step = max(1, math.ceil((hi - lo) / BIN / points))
    out = {"t": [], "step_s": step * BIN, "series": {s: [] for s in series}, "asof": asof}
    if end <= lo:
        return out
    b0 = lo // BIN
    sub = df.filter((pl.col("bin") >= b0) & (pl.col("bin") * BIN + BIN <= end)).select(["bin"] + series)
    nb = math.ceil((end - b0 * BIN) / BIN / step)
    g = (sub.with_columns(((pl.col("bin") - b0) // step).alias("k"))
            .group_by("k").agg([pl.col(s).sum() for s in series] + [pl.len().alias("_n")]).sort("k"))
    k = g["k"].to_numpy()
    out["t"] = [int((b0 + i * step) * BIN) for i in range(nb)]
    for s in series:
        v = np.full(nb, np.nan)
        # average per 5-minute bin over the bucket (bins with no lines count as 0 inside an active bucket)
        v[k] = g[s].to_numpy() / step if s not in ("nodes", "err_nodes") else g[s].to_numpy() / np.maximum(g["_n"].to_numpy(), 1)
        out["series"][s] = [None if np.isnan(x) else round(float(x), 2) for x in v]
    return out


# ------------------------------------------------------------------ streams and groups
class Streams:
    def __init__(self, system: str):
        s = pl.read_parquet(UI / f"{system}_streams.parquet").sort("sid")
        self.system = system
        self.sid = s["sid"].to_numpy()
        self.entity = np.array(s["entity"].to_list(), dtype=object)
        self.category = np.array(s["category"].to_list(), dtype=object)
        self.ent_code = codes(self.entity)
        self.cat_code = codes(self.category)
        self.start = s["start"].to_numpy()
        self.end = s["end"].to_numpy()
        self.lines = s["lines"].to_numpy()
        self.first_line = s["first_line"].to_numpy()
        self.tpl = s["tpl"].to_numpy()
        self.sev = s["lexsev"].fill_null(0).to_numpy()
        b = pl.read_parquet(UI / f"{system}_streambins.parquet")
        self.b_sid = b["sid"].to_numpy()
        self.b_bin = b["bin"].to_numpy()
        self.b_n = b["n"].to_numpy()
        self.b_first = b["first_line"].to_numpy()
        self.b_tpl = b["tpl"].to_numpy()
        self.b_t0 = b["t0"].to_numpy()
        self.b_t1 = b["t1"].to_numpy()
        self.off = np.searchsorted(self.b_sid, np.arange(self.sid.size + 1))

    def bins_of(self, i: int, asof: int | None = None) -> slice | np.ndarray:
        a, b = self.off[i], self.off[i + 1]
        if asof is None:
            return np.arange(a, b)
        r = np.arange(a, b)
        return r[self.b_bin[r] < asof // BIN]


@lru_cache(maxsize=2)
def streams(system: str) -> Streams:
    _check(system)
    with _lock:
        return Streams(system)


@lru_cache(maxsize=64)
def window(system: str, lo: int, hi: int, asof: int | None) -> dict:
    """Streams overlapping [lo, min(hi, asof)) cut at asof, merged into C3 groups.

    Returns the streams as aligned arrays (ids, start, end, lines, comp: group of each), the merge edges between
    them (positions in those arrays) and one summary per group that overlaps the window ("groups")."""
    all_streams = streams(system)
    cut = hi if asof is None else min(hi, asof)
    ids, start, end, lines = _visible_streams(all_streams, lo, cut, asof)
    if ids.size == 0:
        return {"ids": ids, "start": start, "end": end, "lines": lines, "comp": np.zeros(0, np.int64), "edges": [],
                "groups": []}
    comp, edges = merge(start, end, all_streams.cat_code[ids], all_streams.ent_code[ids])
    stream_rows = pl.DataFrame({"comp": comp, "position": np.arange(ids.size), "sid": all_streams.sid[ids],
                                "start": start, "end": end, "lines": lines, "entity": all_streams.entity[ids].tolist(),
                                "category": all_streams.category[ids].tolist(), "severity": all_streams.sev[ids]})
    table = _group_table(stream_rows, lo, cut)
    groups = [_group_summary(system, all_streams, ids, row, asof) for row in table.iter_rows(named=True)]
    return {"ids": ids, "start": start, "end": end, "lines": lines, "comp": comp, "edges": edges, "groups": groups}


def _visible_streams(all_streams: Streams, lo: int, cut: int, asof: int | None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ids, start, end and line count of the streams that start before `cut` and end at most GAP before `lo` (so
    they can still join a group reaching into the window). In replay, streams still running at `asof` are cut
    there from their 5-minute bins, and those with no line before it are dropped."""
    n_started = int(np.searchsorted(all_streams.start, cut, "left"))
    ids = np.flatnonzero(all_streams.end[:n_started] >= lo - GAP)
    start, end, lines = all_streams.start[ids].copy(), all_streams.end[ids].copy(), all_streams.lines[ids].copy()
    if asof is None:
        return ids, start, end, lines
    keep = np.ones(ids.size, bool)
    for j in np.flatnonzero(end >= asof):
        seen_bins = all_streams.bins_of(int(ids[j]), asof)
        if seen_bins.size == 0:
            keep[j] = False
            continue
        end[j], lines[j] = int(all_streams.b_t1[seen_bins].max()), int(all_streams.b_n[seen_bins].sum())
    return ids[keep], start[keep], end[keep], lines[keep]


def _group_table(stream_rows: pl.DataFrame, lo: int, cut: int) -> pl.DataFrame:
    """One row per group overlapping [lo, cut): key stream, span, totals, line count per category (largest first)
    and the position of its largest stream."""
    by_category = (stream_rows.group_by(["comp", "category"]).agg(pl.col("lines").sum().alias("category_lines"))
                   .sort(["comp", "category_lines"], descending=[False, True]).group_by("comp", maintain_order=True)
                   .agg(pl.col("category").first().alias("dominant"), pl.col("category").alias("category_names"),
                        pl.col("category_lines")))
    largest = (stream_rows.sort("lines", descending=True).group_by("comp", maintain_order=True)
               .agg(pl.col("position").first().alias("largest_position")))
    totals = stream_rows.group_by("comp").agg(
        pl.col("sid").min().alias("key_sid"), pl.col("start").min(), pl.col("end").max(), pl.col("lines").sum(),
        pl.len().alias("streams"), pl.col("entity").n_unique().alias("entities"),
        pl.col("category").n_unique().alias("n_categories"), pl.col("severity").max().alias("max_severity"))
    return (totals.join(by_category, on="comp").join(largest, on="comp")
            .filter((pl.col("end") >= lo) & (pl.col("start") < cut)))


def _group_summary(system: str, all_streams: Streams, ids: np.ndarray, row: dict, asof: int | None) -> dict:
    """One entry of window()["groups"], from its row of the group table."""
    largest_stream = ids[int(row["largest_position"])]
    category_lines = [int(n) for n in row["category_lines"]]
    return {"key": f"G{row['key_sid']}", "comp": int(row["comp"]), "start": int(row["start"]), "end": int(row["end"]),
            "duration_min": round((row["end"] - row["start"]) / 60, 1), "lines": int(row["lines"]),
            "streams": int(row["streams"]), "entities": int(row["entities"]), "categories": int(row["n_categories"]),
            "dominant_category": row["dominant"],
            "category_lines": dict(zip(row["category_names"], category_lines)),
            "max_severity": int(row["max_severity"]),
            "top_template": tpl_info(system, int(all_streams.tpl[largest_stream]))["template"],
            "ongoing": bool(asof is not None and row["end"] >= asof - GAP),
            "long_running": bool(row["end"] - row["start"] > LONG_S)}


def group_list(system: str, lo: int, hi: int, asof: int | None, limit: int = 40, min_lines: int = 1) -> dict:
    """Totals over the window's groups with at least `min_lines` lines, and the `limit` largest in start order."""
    grouping = window(system, lo, hi, asof)
    groups = [group for group in grouping["groups"] if group["lines"] >= min_lines]
    largest = sorted(groups, key=lambda group: -group["lines"])[:limit]
    if asof is not None:
        scope = "groups recomputed from error-like lines observed before the replay cursor"
    else:
        scope = "groups computed over the selected range with all observations (retrospective)"
    return {"total_groups": len(groups), "total_lines": int(sum(group["lines"] for group in groups)),
            "entities": _entity_count(system, grouping, groups),
            "shown": sorted(largest, key=lambda group: group["start"]), "limit": limit, "scope": scope}


def _entity_count(system: str, grouping: dict, groups: list[dict]) -> int:
    """Number of distinct entities with a stream in any of the given groups."""
    if not grouping["ids"].size:
        return 0
    in_groups = np.isin(grouping["comp"], list({group["comp"] for group in groups}))
    return len(set(streams(system).entity[grouping["ids"][in_groups]].tolist()))


def _fmt(t: int) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


_MAX_MARKS = 6000           # above this a group's lane marks are merged per 5-minute bin, to keep the lanes chart light
_MAX_EDGES_EXPLAINED = 40   # merge links listed with a reason (all of them are counted); more would not be read
_MAX_STREAMS_LISTED = 400   # rows of the streams table in the group detail


class _GroupMembers:
    """The streams of one group in a window, as aligned arrays (position in the window, stream id, category, entity,
    start, end and lines as seen), and the row of each window position."""

    def __init__(self, all_streams: Streams, grouping: dict, group: dict):
        self.position = np.flatnonzero(grouping["comp"] == group["comp"])
        self.ids = grouping["ids"][self.position]
        self.category = all_streams.category[self.ids]
        self.entity = all_streams.entity[self.ids]
        self.start = grouping["start"][self.position]
        self.end = grouping["end"][self.position]
        self.lines = grouping["lines"][self.position]
        self.row_of = {int(position): row for row, position in enumerate(self.position)}


def _find_group(grouping: dict, key: str) -> dict | None:
    return next((group for group in grouping["groups"] if group["key"] == key), None)


def group_detail(system: str, lo: int, hi: int, asof: int | None, key: str, max_lanes: int = 16) -> dict | None:
    """One group in full: its streams, lane marks per entity, merge links with reasons and context; None if absent."""
    grouping = window(system, lo, hi, asof)
    group = _find_group(grouping, key)
    if group is None:
        return None
    all_streams = streams(system)
    members = _GroupMembers(all_streams, grouping, group)
    rows = _stream_rows(system, all_streams, members)
    lanes, hidden_entities = _lanes(rows, max_lanes)
    other = "other entities" if hidden_entities else None
    marks = _marks(all_streams, rows, members.ids, lanes, other, asof)
    edges, edges_by_rule, edges_total = _explained_edges(system, grouping["edges"], members.row_of, rows)
    template_ids = {mark["tpl"] for mark in marks}
    return {**group, "entity_kind": ENTITY_KIND[system], "context": _context(system, rows),
            "streams_detail": sorted(rows, key=lambda row: row["start"])[:_MAX_STREAMS_LISTED],
            "lanes": lanes + ([other] if other else []), "other_entities": len(hidden_entities), "marks": marks,
            "templates": {tpl: {**tpl_info(system, int(tpl)), "tpl": tpl} for tpl in template_ids},
            "edges": edges, "edges_by_rule": edges_by_rule, "edges_total": edges_total}


def _stream_rows(system: str, all_streams: Streams, members: _GroupMembers) -> list[dict]:
    """One row per stream of the group, in window order, with its template and the component named in it."""
    rows = []
    for row, stream in enumerate(members.ids):
        template = tpl_info(system, int(all_streams.tpl[stream]))
        rows.append({"sid": int(all_streams.sid[stream]), "entity": members.entity[row],
                     "category": members.category[row], "start": int(members.start[row]),
                     "end": int(members.end[row]), "lines": int(members.lines[row]),
                     "first_line": int(all_streams.first_line[stream]), "severity": int(all_streams.sev[stream]),
                     "template": template["template"], "component": template["component"]})
    return rows


def _lanes(rows: list[dict], max_lanes: int) -> tuple[list[str], list[str]]:
    """Entities with the most lines first: the `max_lanes` that get a lane each, and the rest (sharing one lane)."""
    lines_per_entity: dict[str, int] = {}
    for row in rows:
        lines_per_entity[row["entity"]] = lines_per_entity.get(row["entity"], 0) + row["lines"]
    by_lines = sorted(lines_per_entity, key=lambda entity: -lines_per_entity[entity])
    return by_lines[:max_lanes], by_lines[max_lanes:]


def _marks(all_streams: Streams, rows: list[dict], ids: np.ndarray, lanes: list[str], other: str | None,
           asof: int | None) -> list[dict]:
    """One mark per stream and 5-minute bin seen before asof, on its entity's lane (or the shared 'other' lane)."""
    marks = []
    for row, stream in zip(rows, ids):
        lane = row["entity"] if row["entity"] in lanes else other
        for bin_row in all_streams.bins_of(int(stream), asof):
            marks.append({"lane": lane, "sid": row["sid"], "category": row["category"],
                          "t": int(all_streams.b_t0[bin_row]), "t_last": int(all_streams.b_t1[bin_row]),
                          "n": int(all_streams.b_n[bin_row]), "first_line": int(all_streams.b_first[bin_row]),
                          "tpl": str(int(all_streams.b_tpl[bin_row]))})
    if len(marks) > _MAX_MARKS:
        return _marks_per_bin(marks)
    return marks


def _marks_per_bin(marks: list[dict]) -> list[dict]:
    """Marks merged per lane, category and 5-minute bin: line counts summed, the earliest first line kept."""
    merged: dict[tuple, dict] = {}
    for mark in marks:
        slot = (mark["lane"], mark["category"], mark["t"] // BIN)
        total = merged.setdefault(slot, {**mark, "n": 0})
        total["n"] += mark["n"]
        total["first_line"] = min(total["first_line"], mark["first_line"])
    return list(merged.values())


def _explained_edges(system: str, edges: list[tuple[int, int, str]], row_of: dict[int, int], rows: list[dict]
                     ) -> tuple[list[dict], dict[str, int], int]:
    """The merge links inside the group: the first few with a reason, the count per rule and the total."""
    inside = [(anchor, newcomer, rule) for anchor, newcomer, rule in edges if anchor in row_of and newcomer in row_of]
    by_rule = {"entity": 0, "category": 0}
    explained = []
    for anchor, newcomer, rule in inside:
        by_rule[rule] += 1
        if len(explained) < _MAX_EDGES_EXPLAINED:
            earlier, later = rows[row_of[anchor]], rows[row_of[newcomer]]
            explained.append({"a": earlier["sid"], "b": later["sid"], "rule": rule,
                              "why": _merge_reason(system, rule, earlier, later)})
    return explained, by_rule, len(inside)


def _merge_reason(system: str, rule: str, earlier: dict, later: dict) -> str:
    """Why the later stream was merged with the earlier one, in words."""
    if rule == "entity":
        return (f"same {ENTITY_KIND[system]} {earlier['entity']}: the {_category_name(later)} stream "
                f"started {_fmt(later['start'])} while the {_category_name(earlier)} stream was "
                f"active (or within 30 min of its last line)")
    minutes_apart = (later["start"] - earlier["start"]) / 60
    return (f"same category ({_category_name(earlier)}) on {earlier['entity'] or '?'} and "
            f"{later['entity'] or '?'}, starting {minutes_apart:.1f} min apart")


def _category_name(row: dict) -> str:
    return CAT_NAMES.get(row["category"], row["category"])


_HOST = re.compile(r"^([A-Za-z]+(?:-[A-Za-z]+)?)\d*$")


def location_of(system: str, entity: str) -> str:
    """Where an entity sits: BGL rack (R02 of R02-M1), Thunderbird host group (cn of cn914, tbird-admin of tbird-admin1)."""
    if not entity:
        return "unknown"
    if system == "bgl":
        return entity.split("-")[0]
    m = _HOST.match(entity)
    return f"{m.group(1)}*" if m else "other"


_CONTEXT_TOP = 8   # services and locations listed per group: the detail panel's lists stay short


def _context(system: str, rows: list[dict]) -> dict:
    """Enrichment of a group: services (programs named in the messages), dependencies, locations."""
    services: dict[str, dict] = {}
    dependency_lines: dict[str, int] = {}
    entities_at: dict[str, set] = {}
    for row in rows:
        name, dependency = service_of(row.get("component"))
        service = services.setdefault(name, {"service": name, "dependency": dependency, "lines": 0})
        service["lines"] += row["lines"]
        for depends_on in (dependency, CAT_DEPENDENCY.get(row["category"])):
            if depends_on:
                dependency_lines[depends_on] = dependency_lines.get(depends_on, 0) + row["lines"]
        entities_at.setdefault(location_of(system, row["entity"]), set()).add(row["entity"])
    dependencies = sorted(dependency_lines.items(), key=lambda item: -item[1])
    locations = sorted(entities_at.items(), key=lambda item: -len(item[1]))
    return {"services": sorted(services.values(), key=lambda service: -service["lines"])[:_CONTEXT_TOP],
            "dependencies": [{"name": name, "lines": lines} for name, lines in dependencies],
            "locations": [{"name": name, "count": len(entities)} for name, entities in locations][:_CONTEXT_TOP],
            "location_kind": "rack" if system == "bgl" else "host group",
            "environment": NAMES[system], "version": None,
            "note": "services from the program named in each message; dependencies from service and message category; "
                    "software versions are not recorded in these logs"}


_ROOT_CAUSE_CANDIDATES = 3   # candidates offered per group; the ranking is a heuristic, so a short list
_FIRST_BONUS = 1.0           # the category seen first gets a full point: onset order is the main clue
_NO_LINK_SHARE = 0.5         # with no precedence links either way a category counts as neither upstream nor downstream
_LATE_PENALTY = 0.5          # starting late costs up to half a point,
_LATE_FULL_S = 3600          # reached when the category starts an hour or more after the group's first one
_GRAPH_SERVICES = 6          # services drawn in the evidence graph


def evidence_graph(system: str, lo: int, hi: int, asof: int | None, key: str, max_entities: int = 12) -> dict | None:
    """Root-cause evidence graph of one group: which category came first, which preceded which on the same entity,
    how far each spread, and the services and entities involved. A temporal-precedence heuristic, not proof."""
    grouping = window(system, lo, hi, asof)
    group = _find_group(grouping, key)
    if group is None:
        return None
    all_streams = streams(system)
    members = _GroupMembers(all_streams, grouping, group)
    precedence, spread = _precedence_and_spread(grouping["edges"], members)
    categories = _categories_by_onset(system, all_streams, members, precedence, spread)
    _score_categories(system, categories)
    candidates = sorted(categories, key=lambda category: -category["score"])[:_ROOT_CAUSE_CANDIDATES]
    entity_lines, service_lines = _lines_per_entity_and_service(system, all_streams, members)
    top_entities = sorted(entity_lines, key=lambda entity: -sum(entity_lines[entity].values()))[:max_entities]
    service_totals = _service_totals(service_lines)
    top_services = sorted(service_totals, key=lambda service: -service_totals[service])[:_GRAPH_SERVICES]
    precedence_by_count = sorted(precedence.items(), key=lambda item: -item[1])
    precedence_links = [{"from": before, "to": after, "count": count} for (before, after), count in precedence_by_count]
    return {"key": key, "system": system, "entity_kind": ENTITY_KIND[system], "categories": categories,
            "candidates": candidates, "precedence": precedence_links,
            "entities": [_entity_node(system, entity, entity_lines[entity]) for entity in top_entities],
            "other_entities": max(0, len(entity_lines) - len(top_entities)),
            "services": [_service_node(service, service_totals[service], service_lines) for service in top_services],
            "method": "candidates ranked by who came first, how often a category preceded others on the same "
                      f"{ENTITY_KIND[system]} (merge links), and how late it started; association in time and place, "
                      "not proven cause"}


def _precedence_and_spread(edges: list[tuple[int, int, str]], members: _GroupMembers
                           ) -> tuple[dict[tuple, int], dict[str, int]]:
    """From the merge links inside the group: how often one category preceded another on the same entity, and how
    many same-category links each category has (its spread across entities)."""
    precedence: dict[tuple, int] = {}
    spread: dict[str, int] = {}
    for anchor, newcomer, rule in edges:
        if anchor not in members.row_of or newcomer not in members.row_of:
            continue
        before, after = members.category[members.row_of[anchor]], members.category[members.row_of[newcomer]]
        if rule == "entity" and before != after:
            precedence[(before, after)] = precedence.get((before, after), 0) + 1
        elif rule == "category":
            spread[before] = spread.get(before, 0) + 1
    return precedence, spread


def _categories_by_onset(system: str, all_streams: Streams, members: _GroupMembers, precedence: dict[tuple, int],
                         spread: dict[str, int]) -> list[dict]:
    """One row per category of the group, earliest first: its first stream, size, spread and precedence counts."""
    rows = []
    for category in np.unique(members.category):
        in_category = members.category == category
        first = int(np.flatnonzero(in_category)[np.argmin(members.start[in_category])])
        first_stream = members.ids[first]
        rows.append({"category": str(category), "name": SHORT_CAT.get(str(category), str(category)),
                     "first_seen": int(members.start[first]), "first_entity": members.entity[first],
                     "first_template": tpl_info(system, int(all_streams.tpl[first_stream]))["template"],
                     "first_line": int(all_streams.first_line[first_stream]),
                     "lines": int(members.lines[in_category].sum()),
                     "entities": int(np.unique(members.entity[in_category].astype(str)).size),
                     "spread_links": spread.get(str(category), 0),
                     "precedes": sum(count for (before, _), count in precedence.items() if before == category),
                     "preceded_by": sum(count for (_, after), count in precedence.items() if after == category)})
    rows.sort(key=lambda row: row["first_seen"])
    return rows


def _score_categories(system: str, categories: list[dict]) -> None:
    """Add upstream_share, score and the reasons (why) to each category row, in place; rows are in onset order."""
    group_onset = categories[0]["first_seen"]
    for rank, row in enumerate(categories):
        links = row["precedes"] + row["preceded_by"]
        row["upstream_share"] = round(row["precedes"] / links, 3) if links else None
        first_bonus = _FIRST_BONUS if rank == 0 else 0.0
        upstream = row["upstream_share"] if links else _NO_LINK_SHARE
        lateness = _LATE_PENALTY * min(1, (row["first_seen"] - group_onset) / _LATE_FULL_S)
        row["score"] = round(first_bonus + upstream - lateness, 3)
        row["why"] = _category_reasons(system, categories, rank, links)


def _category_reasons(system: str, categories: list[dict], rank: int, links: int) -> list[str]:
    """The evidence for one category as short sentences: when it started, what it preceded, how far it spread."""
    row = categories[rank]
    onset = f"first seen {_fmt(row['first_seen'])[11:]} on {row['first_entity']}"
    if rank == 0 and len(categories) > 1:
        lead_min = (categories[1]["first_seen"] - row["first_seen"]) / 60
        onset += f", {lead_min:.0f} min before the next category"
    reasons = [onset]
    kind = ENTITY_KIND[system]
    if links:
        reasons.append(f"preceded another category on the same {kind} {row['precedes']}×, "
                       f"followed one {row['preceded_by']}×")
    if row["spread_links"]:
        reasons.append(f"spread to other {kind}s through {row['spread_links']} same-category links")
    return reasons


def _lines_per_entity_and_service(system: str, all_streams: Streams, members: _GroupMembers
                                  ) -> tuple[dict[str, dict], dict[tuple, int]]:
    """Lines of the group per entity and category ({entity: {category: lines}}) and per (service, category)."""
    entity_lines: dict[str, dict] = {}
    service_lines: dict[tuple, int] = {}
    for row, stream in enumerate(members.ids):
        category, lines = members.category[row], int(members.lines[row])
        per_category = entity_lines.setdefault(members.entity[row], {})
        per_category[category] = per_category.get(category, 0) + lines
        service = service_of(tpl_info(system, int(all_streams.tpl[stream]))["component"])[0]
        service_lines[(service, category)] = service_lines.get((service, category), 0) + lines
    return entity_lines, service_lines


def _service_totals(service_lines: dict[tuple, int]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for (service, _), lines in service_lines.items():
        totals[service] = totals.get(service, 0) + lines
    return totals


def _entity_node(system: str, entity: str, lines_per_category: dict) -> dict:
    return {"entity": entity, "location": location_of(system, entity), "lines": sum(lines_per_category.values()),
            "categories": {str(category): lines for category, lines in lines_per_category.items()}}


def _service_node(service: str, total_lines: int, service_lines: dict[tuple, int]) -> dict:
    per_category = {str(category): lines for (name, category), lines in service_lines.items() if name == service}
    return {"service": service, "lines": total_lines, "categories": per_category}

# ------------------------------------------------------------------ anomaly models (home chart markers)
DETECTOR_NAMES = {
    "D0_error_ratio": "D0 Error ratio (rule)", "D1_novelty": "D1 New message types (rule)",
    "D2_iforest_stat": "D2 Isolation forest · statistics", "D3_iforest_sem": "D3 Isolation forest · stats + semantics",
    "D4_knn_sem": "D4 kNN · semantics", "D5_iforest_sem_normal_only": "D5 Isolation forest · normal-only",
    "D6_knn_stat_sem_normal_only": "D6 kNN · stats + semantics, normal-only",
}


@lru_cache(maxsize=2)
def _detect(system: str):
    df = pl.read_parquet(UI / f"{system}_detect.parquet").sort("bin")
    meta = json.loads((UI / f"{system}_detect_meta.json").read_text(encoding="utf-8"))
    return df, meta


def anomaly_models(system: str) -> dict:
    _check(system)
    rep = json.loads((C.REPORTS / f"detect_{system}.json").read_text(encoding="utf-8"))["detectors"]
    out = []
    if (UI / f"{system}_detect.parquet").exists():
        _, meta = _detect(system)
        for k, name in DETECTOR_NAMES.items():
            out.append({"id": k, "name": name, "kind": "detector", "group": "Detect: is something unusual now?",
                        "ap": round(rep[k]["ap"], 3), "roc_auc": round(rep[k]["roc_auc"], 3),
                        "flag_rate": meta["detectors"][k]["flag_rate_all"]})
    out.append({"id": "forecast", "name": "M5s forecast alarms (LightGBM)", "kind": "forecast",
                "group": "Predict: is an incident coming?"})
    out.append({"id": "groups", "name": "C3 correlated error groups", "kind": "groups", "group": "Correlate: related errors"})
    dets = [m for m in out if m["kind"] == "detector"]
    default = max(dets, key=lambda m: m["ap"])["id"] if dets else "groups"
    return {"system": system, "models": out, "default": default,
            "test_period": _detect(system)[1]["test"] if dets else None}


def _runs(bins: np.ndarray, gap: int = 2) -> list[tuple[int, int, np.ndarray]]:
    """Contiguous runs of flagged bins (gaps of <= `gap` bins bridged): (first bin, last bin, positions)."""
    if bins.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(bins) > gap + 1) + 1
    return [(int(g[0]), int(g[-1]), g) for g in np.split(bins, cuts)]


def anomalies(system: str, model: str, lo: int, hi: int, asof: int | None, horizon: int = 120, limit: int = 300) -> dict:
    """Anomaly regions of one model inside [lo, min(hi, asof)): detector runs, forecast alarm episodes or groups."""
    end = hi if asof is None else min(hi, asof)
    regions = []
    if model in DETECTOR_NAMES:
        df, meta = _detect(system)
        thr = meta["detectors"][model]["threshold"]
        b = df["bin"].to_numpy()
        a, z = np.searchsorted(b, lo // BIN, "left"), np.searchsorted(b, end // BIN, "left")
        sc = df[model].to_numpy()[a:z]
        bb = b[a:z]
        flag = np.flatnonzero(sc >= thr)
        for s0, s1, g in _runs(bb[flag]):
            k = flag[np.searchsorted(bb[flag], s0):np.searchsorted(bb[flag], s1, "right")]
            pk = k[np.argmax(sc[k])]
            regions.append({"start": s0 * BIN, "end": s1 * BIN + BIN, "peak_t": int(bb[pk]) * BIN,
                            "peak_score": round(float(sc[pk]), 4), "bins": int(k.size),
                            "strength": round(float(sc[pk] / thr), 2) if thr > 0 else None})
        info = {"threshold": thr, "rule": meta["rule"], "train": meta["train"], "test": meta["test"],
                "kind": "detector", "name": DETECTOR_NAMES[model]}
    elif model == "forecast":
        r = risk_series(system, horizon, lo, end, asof)
        for ep in r["alarm_episodes"]:
            regions.append({"start": ep["start"], "end": ep["end"] + BIN, "peak_t": ep["start"],
                            "peak_score": ep["peak_prob"], "bins": ep["samples"], "strength": None})
        info = {"kind": "forecast", "name": f"M5s forecast alarms ({horizon} min)", "window": r["window"],
                "rule": "alarm = forecast above the threshold allowing 1 false alarm/day on validation"}
    elif model == "groups":
        L = group_list(system, lo, end, asof, limit=200)
        span = max(end - lo, BIN)
        keep = [g for g in L["shown"] if not g["long_running"] and g["max_severity"] >= 2
                and (g["lines"] >= 50 or g["entities"] >= 5) and g["end"] - g["start"] <= 0.3 * span]
        for g in sorted(keep, key=lambda g: -g["lines"])[:8]:   # the largest few: groups overlap heavily
            regions.append({"start": g["start"], "end": max(g["end"], g["start"] + BIN), "peak_t": g["start"],
                            "peak_score": g["lines"], "bins": g["streams"], "strength": None, "key": g["key"],
                            "category": g["dominant_category"], "entities": g["entities"], "ongoing": g["ongoing"]})
        info = {"kind": "groups", "name": "C3 correlated error groups",
                "rule": "the 8 largest groups with error-level lines (50+ lines or 5+ entities) that are short enough to see in this view"}
    else:
        raise KeyError(f"unknown model {model}")
    regions.sort(key=lambda r: r["start"])
    return {"system": system, "model": model, **info, "regions": regions[-limit:], "total": len(regions), "asof": asof}


# ------------------------------------------------------------------ raw lines
@lru_cache(maxsize=2)
def _raw(system: str) -> pl.DataFrame | None:
    p = UI / f"{system}_rawlines.parquet"
    return pl.read_parquet(p) if p.exists() else None


def raw_line(system: str, line_no: int, show_label: bool) -> dict:
    _check(system)
    df = _raw(system)
    out = {"system": system, "line_no": int(line_no), "text": None, "label": None}
    if df is None:
        out["unavailable"] = "raw-line index not built yet (python -m lp2.uidata rawlines)"
        return out
    i = int(np.searchsorted(df["line_no"].to_numpy(), line_no))
    if i >= df.height or int(df["line_no"][i]) != int(line_no):
        out["unavailable"] = "this line's raw text was not indexed; the line number refers to the original log file"
        return out
    text = df["text"][i]
    head, _, rest = text.partition(" ")
    out["text"] = rest                      # the leading field is the benchmark label: never shown in replay
    if show_label:
        out["label"] = None if head == "-" else head
    return out


# ------------------------------------------------------------------ forecast replay (fold-consistent)
@lru_cache(maxsize=16)
def replay(system: str, H: int) -> tuple[pl.DataFrame, dict]:
    _check(system)
    if H not in HORIZONS:
        raise KeyError(f"unsupported horizon {H}")
    df = pl.read_parquet(UI / f"{system}_replay_H{H}.parquet").sort("e")
    meta = json.loads((UI / f"{system}_replay_H{H}_meta.json").read_text(encoding="utf-8"))
    return df, meta


def available_horizons(system: str) -> list[int]:
    return [H for H in HORIZONS if (UI / f"{system}_replay_H{H}.parquet").exists()]


def _episodes(e: np.ndarray, alarm: np.ndarray, prob: np.ndarray, merge_s: int = 1800) -> list[dict]:
    idx = np.flatnonzero(alarm)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(e[idx]) > merge_s) + 1
    return [{"start": int(e[g[0]]), "end": int(e[g[-1]]), "peak_prob": round(float(prob[g].max()), 3), "samples": int(g.size)}
            for g in np.split(idx, cuts)]


def _peaks_only(times: np.ndarray, probs: np.ndarray, folds: np.ndarray, tiers: list, max_points: int):
    """Thin a long series to about max_points by keeping the highest forecast of each bucket (peaks matter for
    risk), in time order."""
    step = math.ceil(times.size / max_points)
    bucket = np.arange(times.size) // step
    order = np.lexsort((-probs, bucket))
    first = order[np.r_[True, np.diff(bucket[order]) != 0]]
    first.sort()
    return times[first], probs[first], folds[first], [tiers[i] for i in first]


def _fold_thresholds(meta: dict, start: int, until: int) -> list[dict]:
    """The tier and alarm cut-offs of every fold whose test period overlaps [start, until]."""
    out = []
    for fold in meta["folds"]:
        lo, hi = max(fold["test"][0], start), min(fold["test"][1], until)
        if lo < hi:
            out.append({"fold": fold["fold"], "start": lo, "end": hi, "high": fold["thr_prob"]["0.5"],
                        "medium": fold["thr_prob"]["2.0"], "alarm": fold["thr_prob"]["1.0"]})
    return out


def _onsets(replay_rows: pl.DataFrame, meta: dict, horizon: int, start: int, end: int, asof: int | None) -> list[dict]:
    """Benchmark incident onsets in [start, end] before asof, each with whether an alarm came within one horizon
    before it. An incident's end and size are given only once it is over at asof."""
    alarm_times = replay_rows.filter(pl.col("alarm"))["e"].to_numpy()
    out = []
    for incident in meta["onsets"]:
        onset = incident["onset"]
        if not (start <= onset <= end) or (asof is not None and onset >= asof):
            continue
        lo = np.searchsorted(alarm_times, onset - horizon * 60, "left")
        hi = np.searchsorted(alarm_times, onset, "left")
        warned = hi > lo
        row = {"onset": onset, "label": incident["label"], "first_line_no": incident["first_line_no"],
               "warned": bool(warned), "lead_min": round((onset - int(alarm_times[lo])) / 60, 1) if warned else None}
        if asof is None or incident["end"] < asof:
            row.update({"end": incident["end"], "lines": incident["lines"]})
        out.append(row)
    return out


def risk_series(system: str, horizon: int, start: int, end: int, asof: int | None, max_points: int = 6000) -> dict:
    """Replay forecasts in [start, end] up to asof, with alarm episodes, fold cut-offs and benchmark onsets."""
    replay_rows, meta = replay(system, horizon)
    until = end if asof is None else min(end, asof)
    window = replay_rows.filter((pl.col("e") >= start) & (pl.col("e") <= until))
    times, probs, alarms, folds = (window[c].to_numpy() for c in ("e", "prob", "alarm", "fold"))
    tiers = window["tier"].to_list()
    episodes = _episodes(times, alarms, probs)
    if times.size > max_points:
        times, probs, folds, tiers = _peaks_only(times, probs, folds, tiers, max_points)
    return {"system": system, "horizon_min": horizon, "model": MODEL, "e": times.tolist(),
            "prob": np.round(probs, 4).tolist(), "fold": folds.tolist(), "tier": tiers, "alarm_episodes": episodes,
            "thresholds": _fold_thresholds(meta, start, until),
            "onsets": _onsets(replay_rows, meta, horizon, start, end, asof),
            "window": meta["window"], "asof": asof,
            "note": "gaps = no eligible forecast sample (no logs in the last hour, or inside an ongoing incident)"}


@lru_cache(maxsize=48)
def fold_art(system: str, H: int, k: int) -> dict:
    with open(fold_path(system, H, k), "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=2)
def sysdata(system: str):
    from lp2.data import SysData
    return SysData.load(system)


@lru_cache(maxsize=2)
def tpl_bins(system: str) -> pl.DataFrame:
    return pl.read_parquet(C.BINS / f"{system}_tpl.parquet").sort("bin")


def _bin_slice(system: str, b_lo: int, b_hi: int) -> pl.DataFrame:
    tb = tpl_bins(system)
    bins = tb["bin"].to_numpy()
    return tb.slice(int(np.searchsorted(bins, b_lo, "left")), int(np.searchsorted(bins, b_hi, "right") - np.searchsorted(bins, b_lo, "left")))


def evidence(system: str, e: int, top: int = 6) -> list[dict]:
    """Message types most above their usual rate in the hour before e (same rule as serve._evidence)."""
    b = e // BIN - 1
    tb = _bin_slice(system, b - 299, b)
    hour = tb.filter(pl.col("bin") > b - 12).group_by("tpl").agg(pl.col("n").sum().alias("hour"))
    base = tb.filter(pl.col("bin") <= b - 12).group_by("tpl").agg((pl.col("n").sum() / 24).alias("usual_per_hour"))
    t = (hour.join(base, on="tpl", how="left").fill_null(0).filter(pl.col("hour") >= 3)
         .with_columns(((pl.col("hour") + 1) / (pl.col("usual_per_hour") + 1)).alias("ratio")))
    T = templates(system)
    rows = []
    for r in t.iter_rows(named=True):
        info = T.get(r["tpl"])
        if info is None or r["ratio"] < 2:
            continue
        rows.append({"tpl": str(int(r["tpl"])), "template": info["template"], "category": info["category"],
                     "component": info["component"], "last_hour": int(r["hour"]),
                     "usual_per_hour": round(float(r["usual_per_hour"]), 1), "ratio": round(float(r["ratio"]), 1),
                     "severity": int(info["lexsev"]), "example_line_no": int(info["first_line"]),
                     "score": math.log(r["ratio"]) * (1 + int(info["lexsev"]))})
    rows.sort(key=lambda r: -r["score"])
    for r in rows:
        r.pop("score")
    return rows[:top]


def template_series(system: str, tpl: int | str, e: int, hours: int = 24) -> dict:
    tpl = int(tpl)
    b = e // BIN - 1
    tb = _bin_slice(system, b - hours * 12 + 1, b).filter(pl.col("tpl") == tpl)
    grid = np.zeros(hours * 12, np.int64)
    k = tb["bin"].to_numpy() - (b - hours * 12 + 1)
    grid[k] = tb["n"].to_numpy()
    return {"t": [int((b - hours * 12 + 1 + i) * BIN) for i in range(grid.size)], "n": grid.tolist(),
            **tpl_info(system, tpl), "tpl": str(tpl)}


def _driver(n: str, c: float, x: float | None) -> dict:
    short, vtxt = short_feature(n, 0.0 if x is None else float(x))
    if n == "semantic_content":
        meaning = ("what the last hour's messages say (32 summary components of their MiniLM embeddings, "
                   "summed into one driver because single components have no meaning on their own)")
    else:
        meaning = describe_feature(n, float(x))
    return {"feature": n, "contribution": round(c, 4), "value": None if x is None else round(float(x), 3),
            "meaning": meaning, "short": short, "value_text": vtxt, "pattern": pattern_of(n),
            "category": category_of_feature(n)}


def _signed_drivers(names, contrib, x, top_pos: int = 6, top_neg: int = 3) -> list[dict]:
    rows, sem = [], 0.0
    for k, n in enumerate(names):
        c = float(contrib[k])
        if n.startswith(("sem_pc", "err_pc")):
            sem += c
            continue
        rows.append(_driver(n, c, x[k]))
    rows.append(_driver("semantic_content", sem, None))
    pos = sorted([r for r in rows if r["contribution"] > 0], key=lambda r: -r["contribution"])[:top_pos]
    neg = sorted([r for r in rows if r["contribution"] < 0], key=lambda r: r["contribution"])[:top_neg]
    return pos + neg


def risk_patterns(names: list[str], contrib: np.ndarray, x: np.ndarray, top: int = 3) -> list[dict]:
    """Group the positive SHAP contributions by risk pattern (error spike, resource saturation, ...)."""
    by_pattern: dict[str, dict] = {}
    for k, name in enumerate(names):
        contribution = float(contrib[k])
        if contribution <= 0:
            continue
        is_embedding = name.startswith(("sem_pc", "err_pc"))
        pattern = "drift" if is_embedding else pattern_of(name)
        if pattern is None:
            continue
        group = by_pattern.setdefault(pattern, {"pattern": pattern, "name": PATTERNS[pattern], "contribution": 0.0,
                                                "top": None, "_largest": 0.0})
        group["contribution"] += contribution
        if contribution > group["_largest"] and not is_embedding:
            group["_largest"] = contribution
            short, value_text = short_feature(name, float(x[k]))
            group["top"] = f"{short}: {value_text}"
    total = sum(g["contribution"] for g in by_pattern.values()) or 1.0
    out = sorted(by_pattern.values(), key=lambda g: -g["contribution"])[:top]
    for group in out:
        group.pop("_largest")
        group["share"] = round(group["contribution"] / total, 3)
        group["contribution"] = round(group["contribution"], 4)
        if group["top"] is None:
            group["top"] = "what the messages say (embedding summary)"
    return out


@lru_cache(maxsize=16)
def tier_stats(system: str, horizon: int) -> dict:
    """How often each tier was followed by an incident within the horizon, over the whole out-of-sample replay
    (test folds)."""
    replay_rows, _ = replay(system, horizon)
    base_rate = float(replay_rows["y"].mean())
    out = {"base_rate": round(base_rate, 4), "samples": replay_rows.height, "tiers": {}}
    per_tier = replay_rows.group_by("tier").agg(pl.len().alias("n"), pl.col("y").mean().alias("hit"))
    for row in per_tier.iter_rows(named=True):
        out["tiers"][row["tier"]] = {"n": int(row["n"]), "hit_rate": round(float(row["hit"]), 4),
                                     "lift": round(float(row["hit"]) / base_rate, 2) if base_rate else None}
    return out


LIFT_STRONG = 2       # a tier followed by incidents at least twice as often as an average sample
LIFT_MODERATE = 1.3   # at least 30 % more often than average; below that the tier adds little


def confidence_of(system: str, horizon: int, tier: str) -> dict:
    """Confidence of a forecast tier: how often past forecasts at that tier were followed by an incident."""
    stats = tier_stats(system, horizon)
    measured = stats["tiers"].get(tier)
    if not measured:
        return {"kind": "forecast", "level": "Not measured", "text": "no past forecasts at this tier"}
    lift = measured["lift"]
    level = "Strong" if lift and lift >= LIFT_STRONG else "Moderate" if lift and lift >= LIFT_MODERATE else "Weak"
    text = (f"{measured['hit_rate']:.0%} of {measured['n']:,} past {tier} forecasts were followed by an incident "
            f"within {horizon} min (all samples: {stats['base_rate']:.0%})")
    return {"kind": "forecast", "level": level, "hit_rate": measured["hit_rate"], "base_rate": stats["base_rate"],
            "n": measured["n"], "lift": lift, "text": text}


def _no_forecast(system: str, horizon: int, t: int, previous: int | None, window: list[int]) -> dict:
    """Why there is no forecast at t, with the last sample before it."""
    outside = t < window[0] or t >= window[1]
    reason = ("outside the evaluated replay window" if outside else
              "no eligible forecast sample here (no logs in the last hour, or an incident already ongoing)")
    return {"available": False, "system": system, "horizon_min": horizon, "at": t, "previous_sample": previous,
            "reason": reason}


def _recompute(system: str, fold_model: dict, sample_time: int):
    """Feature row, feature names, raw score, per-feature contributions (mean over the fold's boosters) and bias
    of the fold model at one replay sample."""
    from lp2.data import matrix
    data = sysdata(system)
    position = int(np.searchsorted(data.col("e"), sample_time))
    X, names = matrix(data, fold_model["fs"], np.array([position]), fold_model["pca"])
    raw = float(fold_model["est"].predict(X)[0])
    contributions = np.mean([est.booster_.predict(X, pred_contrib=True)[0] for est in fold_model["est"].ests], axis=0)
    return X, names, raw, contributions[:-1], float(contributions[-1])


def _recommendations(evidence_rows: list[dict], drivers: list[dict], top: int = 3) -> list[dict]:
    """One action per category of the evidence, then of the positive drivers (info_other has none)."""
    categories = [r["category"] for r in evidence_rows]
    categories += [r["category"] for r in drivers if r["category"] and r["contribution"] > 0]
    seen, out = set(), []
    for category in categories:
        if category in ACTIONS and category not in seen and category != "info_other":
            seen.add(category)
            out.append({"category": category, "action": ACTIONS[category][0], "checks": ACTIONS[category][1],
                        "next_action": NEXT_ACTION.get(category)})
    return out[:top]


def _model_and_thresholds(fold: dict, n_folds: int) -> tuple[dict, dict]:
    """Which fold model served the sample, and its cut-offs as probabilities and raw scores."""
    model = {"id": f"{MODEL} rolling fold {fold['fold'] + 1} of {n_folds}", "name": "LightGBM, universal + semantic features",
             "fold": int(fold["fold"]), "trained_on": fold["train"], "validated_on": fold["val"], "serves": fold["test"]}
    thresholds = {"high_prob": fold["thr_prob"]["0.5"], "medium_prob": fold["thr_prob"]["2.0"],
                  "alarm_prob": fold["thr_prob"]["1.0"], "high_raw": fold["thr_raw"]["0.5"],
                  "medium_raw": fold["thr_raw"]["2.0"]}
    return model, thresholds


def risk_at(system: str, horizon: int, t: int) -> dict:
    """Forecast and its explanation at time t, from the same fold model, calibrator and thresholds as the replay."""
    replay_rows, meta = replay(system, horizon)
    times = replay_rows["e"].to_numpy()
    i = int(np.searchsorted(times, t, "right") - 1)
    if i < 0 or t - int(times[i]) >= 2 * BIN:
        return _no_forecast(system, horizon, t, None if i < 0 else int(times[i]), meta["window"])
    row = replay_rows.row(i, named=True)
    fold_model = fold_art(system, horizon, int(row["fold"]))
    X, names, raw, contributions, bias = _recompute(system, fold_model, row["e"])
    evidence_rows = evidence(system, int(row["e"]))
    drivers = _signed_drivers(names, contributions, X[0])
    fold = next(x for x in meta["folds"] if x["fold"] == row["fold"])
    model, thresholds = _model_and_thresholds(fold, len(meta["folds"]))
    tier = tier_of(fold_model, raw)
    return {"available": True, "system": system, "horizon_min": horizon, "at": int(row["e"]), "model": model,
            "probability": round(float(calibrate(fold_model, raw)[0]), 4), "raw_score": round(raw, 6), "tier": tier,
            "confidence": confidence_of(system, horizon, tier),
            "patterns": risk_patterns(names, contributions, X[0]),
            "alarm": bool(raw >= fold_model["thr"][1.0]), "thresholds": thresholds,
            "consistency": {"replay_raw": round(float(row["raw"]), 6), "recomputed_raw": round(raw, 6),
                            "match": bool(abs(raw - float(row["raw"])) < 1e-6),
                            "replay_tier": row["tier"], "tier_match": row["tier"] == tier_of(fold_model, raw)},
            "shap": {"base_value": round(bias, 4), "units": "contribution to the model's raw score (log-odds, before calibration)",
                     "drivers": drivers},
            "evidence": evidence_rows, "recommendations": _recommendations(evidence_rows, drivers),
            "scope": "system-level forecast of a new incident onset within the horizon; not a node, fault type or countdown"}


# ------------------------------------------------------------------ actions
TIER_RANK = {"High": 0, "Medium": 1, "Observed": 2, "Low": 3}


@lru_cache(maxsize=2)
def _run_stats(system: str) -> dict:
    """Per category: end time and duration of past error runs (streams with >= 3 lines), sorted by end."""
    S = streams(system)
    keep = S.lines >= 3
    out = {}
    for c in np.unique(S.category[keep]):
        m = keep & (S.category == c)
        o = np.argsort(S.end[m], kind="stable")
        out[str(c)] = (S.end[m][o], (S.end[m] - S.start[m])[o])
    return out


# Fewer past runs than this give no stable median, so the card says "not measured" instead.
MIN_RUNS_FOR_DURATION = 20


def typical_duration(system: str, category: str, asof: int | None) -> dict | None:
    """Median and 75th-percentile duration of past runs of this category that ended before asof."""
    runs = _run_stats(system).get(category)
    if runs is None:
        return None
    ends, durations = runs
    count = int(np.searchsorted(ends, asof, "left")) if asof is not None else ends.size
    if count < MIN_RUNS_FOR_DURATION:
        return None
    minutes = durations[:count] / 60
    median, p75 = float(np.median(minutes)), float(np.percentile(minutes, 75))
    kind = ENTITY_KIND[system]
    name = SHORT_CAT.get(category, category).lower()
    return {"median_min": round(median, 1), "p75_min": round(p75, 1), "runs": count,
            "text": (f"half of {count:,} past {name} runs on one {kind} stopped within {_dur(median)}, "
                     f"three quarters within {_dur(p75)}")}


def _dur(m: float) -> str:
    if m < 1:
        return "a minute"
    if m < 90:
        return f"{m:.0f} min"
    if m % 60 == 0 and m < 48 * 60:
        return f"{m / 60:.0f} h"
    if m < 48 * 60:
        return f"{m / 60:.1f} h"
    return f"{m / 1440:.1f} days"


IMPACT_RULE = ("High: fatal-like messages on 10+ {kind}s, or 100+ {kind}s; Medium: 5+ {kind}s or any fatal-like "
               "message; Low: otherwise")


# Thresholds of IMPACT_RULE, set by hand in the Day 2 rule (not fitted to data) and shown to the operator with
# every impact level. Severity 3 is a fatal-like line (lexical severity).
FATAL_SEVERITY = 3
HIGH_IMPACT_NODES, HIGH_IMPACT_FATAL_NODES, MEDIUM_IMPACT_NODES = 100, 10, 5


def impact_of(system: str, nodes: int, severity: int) -> str:
    """High, Medium or Low impact from the number of affected nodes and the worst severity (IMPACT_RULE)."""
    fatal = severity >= FATAL_SEVERITY
    if (fatal and nodes >= HIGH_IMPACT_FATAL_NODES) or nodes >= HIGH_IMPACT_NODES:
        return "High"
    if nodes >= MEDIUM_IMPACT_NODES or fatal:
        return "Medium"
    return "Low"


# Window of the candidate actions when no region is marked, and the part of it counted as "now".
ACTIONS_WINDOW_S = 6 * 3600
ACTIONS_RECENT_S = 2 * 3600
# Groups listed per action row, reasons per row and entities named per row: enough to act on, short to read.
ACTIONS_MAX_GROUPS, ACTIONS_MAX_REASONS, ACTIONS_MAX_ENTITIES = 5, 4, 12
ERROR_SEVERITY = 2  # lexical severity of an error-like line; lower is warning or info


def _forecast_action_row(risk: dict, H: int, recommendation: dict, top_evidence: dict | None) -> dict:
    """Action row of a category the forecast's evidence or drivers point to."""
    category = recommendation["category"]
    reason = [f"Forecast {risk['tier']} ({risk['probability']:.2f}) for a new incident within {H} min"]
    if top_evidence:
        reason.append(f"'{top_evidence['template'][:70]}' at {top_evidence['ratio']}x its usual rate")
    drivers = [driver for driver in risk["shap"]["drivers"]
               if driver["category"] == category and driver["contribution"] > 0]
    if drivers:
        reason.append(f"model driver: {drivers[0]['short']} {drivers[0]['value_text']}")
    return {"category": category, "title": SHORT_CAT.get(category, category), "priority": risk["tier"],
            "sources": ["forecast"], "action": recommendation["action"], "next_action": NEXT_ACTION.get(category),
            "checks": recommendation["checks"], "reason": reason, "groups": [], "entities": [], "entity_count": 0,
            "max_severity": 0, "evidence": [top_evidence] if top_evidence else [], "forecast_at": risk["at"],
            "patterns": [pattern["name"] for pattern in risk["patterns"]], "confidence": risk["confidence"]}


def _observed_action_row(category: str) -> dict:
    """Empty action row of a category seen in error-like groups but not named by the forecast."""
    return {"category": category, "title": SHORT_CAT.get(category, category), "priority": "Observed", "sources": [],
            "action": ACTIONS[category][0], "next_action": NEXT_ACTION.get(category), "checks": ACTIONS[category][1],
            "reason": [], "groups": [], "entities": [], "entity_count": 0, "max_severity": 0, "evidence": [],
            "patterns": [], "confidence": None}


def _add_observed_group(row: dict, group: dict, kind: str) -> None:
    if "observed" not in row["sources"]:
        row["sources"].append("observed")
    row["max_severity"] = max(row["max_severity"], group["max_severity"])
    if len(row["groups"]) < ACTIONS_MAX_GROUPS:
        row["groups"].append({key: group[key] for key in
                              ("key", "start", "end", "lines", "entities", "top_template", "ongoing")})
    if len(row["reason"]) < ACTIONS_MAX_REASONS:
        row["reason"].append(f"{group['lines']:,} error-like lines on {group['entities']} {kind}(s) "
                             f"since {_fmt(group['start'])}")


def _add_observed_groups(rows: dict, system: str, window_start: int, asof: int, region: bool) -> None:
    """Add the error-like groups of the window (only recent ones unless a region is marked), worst first."""
    listed = group_list(system, window_start, asof, asof, limit=200)
    recent = [group for group in listed["shown"] if group["max_severity"] >= ERROR_SEVERITY
              and (region or group["end"] >= asof - ACTIONS_RECENT_S)]
    kind = ENTITY_KIND[system]
    for group in sorted(recent, key=lambda item: (-item["max_severity"], -item["lines"])):
        category = group["dominant_category"]
        if category not in ACTIONS or category == "info_other":
            continue
        row = rows.setdefault(category, _observed_action_row(category))
        _add_observed_group(row, group, kind)


def _row_entities(row: dict, window_groups: dict, all_streams: Streams) -> tuple[list[str], int]:
    """Entities of the row's groups, busiest first (at most ACTIONS_MAX_ENTITIES), and how many there are."""
    keys = {group["key"] for group in row["groups"]}
    components = {group["comp"] for group in window_groups["groups"] if group["key"] in keys}
    selected = np.isin(window_groups["comp"], list(components))
    entities = all_streams.entity[window_groups["ids"][selected]]
    names, counts = np.unique(entities.astype(str), return_counts=True)
    by_count = sorted(zip(names.tolist(), counts.tolist()), key=lambda pair: -pair[1])
    return [name for name, _ in by_count][:ACTIONS_MAX_ENTITIES], int(names.size)


def _finish_action_row(row: dict, system: str, asof: int, window_groups: dict, all_streams: Streams) -> dict:
    """Fill in entities, confidence, impact and the suspected issue of one action row."""
    kind = ENTITY_KIND[system]
    if row["groups"]:
        row["entities"], row["entity_count"] = _row_entities(row, window_groups, all_streams)
    lines = sum(group["lines"] for group in row["groups"])
    if row["confidence"] is None:
        row["confidence"] = {"kind": "observed", "level": "Observed",
                             "text": f"happening now: {lines:,} error-like lines on {row['entity_count']} {kind}(s) "
                                     f"in the last 2 hours"}
    level = impact_of(system, row["entity_count"], row["max_severity"]) if row["groups"] else "Not yet observed"
    row["impact"] = {"level": level, "scope": row["entity_count"], "severity": row["max_severity"],
                     "rule": IMPACT_RULE.format(kind=kind),
                     "expected_recovery": typical_duration(system, row["category"], asof)}
    row["suspected_issue"] = CAT_NAMES.get(row["category"], row["category"])
    return row


def actions(system: str, H: int, asof: int, lo: int | None = None) -> dict:
    """Recommended checks at asof: forecast-linked categories plus error groups observed recently (last 2 h,
    or inside [lo, asof] when a region is given)."""
    risk = risk_at(system, H, asof)
    rows: dict[str, dict] = {}
    if risk["available"]:
        top_evidence = {item["category"]: item for item in risk["evidence"]}
        for recommendation in risk["recommendations"]:
            category = recommendation["category"]
            rows[category] = _forecast_action_row(risk, H, recommendation, top_evidence.get(category))
    window_start = lo if lo is not None and lo < asof else asof - ACTIONS_WINDOW_S
    _add_observed_groups(rows, system, window_start, asof, region=lo is not None)
    window_groups = window(system, window_start, asof, asof)
    all_streams = streams(system)
    finished = [_finish_action_row(row, system, asof, window_groups, all_streams) for row in rows.values()]
    finished.sort(key=lambda row: (TIER_RANK.get(row["priority"], 9), -sum(group["lines"] for group in row["groups"])))
    return {"system": system, "asof": asof, "horizon_min": H,
            "forecast": {key: risk.get(key) for key in ("available", "tier", "probability", "at")}, "rows": finished,
            "note": "priority = forecast tier when the forecast's evidence or drivers point to the category; "
                    "'Observed' = error-like groups active in the last 2 hours with no forecast link. Suggestions "
                    "for an operator; nothing is changed automatically."}


def _brief_row(horizon: int, risk: dict) -> dict:
    """One horizon of the brief: tier, probability, top pattern and top driver."""
    if not risk["available"]:
        return {"horizon_min": horizon, "available": False, "reason": risk["reason"]}
    positive = [d for d in risk["shap"]["drivers"] if d["contribution"] > 0]
    return {"horizon_min": horizon, "available": True, "at": risk["at"], "tier": risk["tier"],
            "probability": risk["probability"], "alarm": risk["alarm"],
            "pattern": risk["patterns"][0]["name"] if risk["patterns"] else None,
            "top_driver": f"{positive[0]['short']}: {positive[0]['value_text']}" if positive else None,
            "confidence": risk["confidence"]}


def _time_to_incident(rows: list[dict]) -> dict | None:
    """The first horizon at High, else the first at Medium; Low when every available horizon is below Medium."""
    available = [x for x in rows if x["available"]]
    first = (next((x for x in available if x["tier"] == "High"), None)
             or next((x for x in available if x["tier"] == "Medium"), None))
    if first:
        return {"tier": first["tier"], "within_min": first["horizon_min"],
                "text": f"{first['tier']} risk of a new incident within {_dur(first['horizon_min'])}"}
    if available:
        return {"tier": "Low", "within_min": None, "text": "no horizon above its Medium threshold"}
    return None


def risk_brief(system: str, t: int) -> dict:
    """Forecast at every horizon at once (time-to-incident view) with the top risk pattern of each."""
    rows = [_brief_row(horizon, risk_at(system, horizon, t)) for horizon in available_horizons(system)]
    return {"system": system, "t": t, "horizons": rows, "time_to_incident": _time_to_incident(rows),
            "note": "one calibrated model per horizon; probabilities of different horizons come from different models"}


@lru_cache(maxsize=2)
def _tpl_service(system: str) -> pl.DataFrame:
    T = templates(system)
    rows = [(int(k), *service_of(v["component"]), int(v["lexsev"] or 0), v["category"]) for k, v in T.items()]
    return pl.DataFrame(rows, schema=["tpl", "service", "dependency", "lexsev", "category"], orient="row")


def service_health(system: str, asof: int, top: int = 12) -> dict:
    """Error-like lines per service (program named in the message) in the last hour against the 24 h before."""
    b = asof // BIN - 1
    tb = _bin_slice(system, b - 299, b).join(_tpl_service(system), on="tpl").filter(pl.col("lexsev") >= 2)
    g = (tb.group_by("service").agg((pl.col("n") * (pl.col("bin") > b - 12)).sum().alias("hour"),
                                     ((pl.col("n") * (pl.col("bin") <= b - 12)).sum() / 24).alias("usual"),
                                     pl.col("dependency").drop_nulls().first().alias("dependency"),
                                     pl.col("category").mode().first().alias("category")))
    rows = []
    for r in g.iter_rows(named=True):
        ratio = (r["hour"] + 1) / (r["usual"] + 1)
        status = ("critical" if ratio >= 10 and r["hour"] >= 20 else "warning" if ratio >= 3 and r["hour"] >= 5 else
                  "good" if r["hour"] > 0 else "quiet")
        rows.append({"service": r["service"], "dependency": r["dependency"], "category": r["category"],
                     "last_hour": int(r["hour"]), "usual_per_hour": round(float(r["usual"]), 1),
                     "ratio": round(ratio, 1), "status": status})
    rank = {"critical": 0, "warning": 1, "good": 2, "quiet": 3}
    rows.sort(key=lambda x: (rank[x["status"]], -x["last_hour"], -x["usual_per_hour"]))
    return {"system": system, "asof": asof, "services": rows[:top], "total": len(rows),
            "counts": {k: sum(1 for x in rows if x["status"] == k) for k in rank},
            "rule": "critical: 10x the usual hourly rate and 20+ error-like lines in the last hour; warning: 3x and 5+; "
                    "usual = mean hourly rate over the 24 h before"}


# ------------------------------------------------------------------ hadoop root cause
@lru_cache(maxsize=1)
def hadoop() -> dict:
    r = json.loads((C.REPORTS / "rootcause_hadoop.json").read_text(encoding="utf-8"))
    labels = r["confusion_labels"]
    methods = {}
    for name, m in r["methods"].items():
        cm = np.array(m["confusion"], dtype=float)
        col = cm.sum(0)
        methods[name] = {**m, "class_precision": {labels[k]: (None if col[k] == 0 else round(float(cm[k, k] / col[k]), 3))
                                                  for k in range(len(labels))},
                         "class_support_predicted": {labels[k]: int(col[k]) for k in range(len(labels))}}
    return {"applications": r["applications"], "label_counts": r["label_counts"], "labels": labels, "methods": methods,
            "per_app": r["per_app"], "playbook": r["playbook"],
            "note": "confusion rows = true class, columns = predicted (leave-one-application-out for R3/R4)"}


# ------------------------------------------------------------------ evaluation
def _j(name: str):
    p = C.REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@lru_cache(maxsize=1)
def evaluation() -> dict:
    out = {"prediction": {}, "detection": {}, "transfer": {}, "correlation": {}, "rootcause": None, "folds": {}}
    for s in SYSTEMS:
        roll, ens = _j(f"pred_rolling_{s}.json"), _j(f"pred_rolling_ens_{s}.json")
        sig, sig_e = _j(f"significance_{s}.json") or {}, _j(f"significance_ens_{s}.json") or {}
        seeds = _j(f"pred_rolling_neural_s23_{s}.json")
        P = {}
        for H in ("30", "60", "120", "360"):
            src = (ens or {}).get("horizons", {}).get(H) or (roll or {}).get("horizons", {}).get(H)
            if not src:
                continue
            sg = {**sig.get("horizons", {}).get(H, {}).get("models", {}), **sig_e.get("horizons", {}).get(H, {}).get("models", {})}
            best = (sig_e.get("horizons", {}).get(H) or sig.get("horizons", {}).get(H) or {}).get("best_baseline")
            rows = []
            for m, v in src.items():
                a1 = v["at_budget"]["1.0"]
                rows.append({"model": m, "ap": v["ranking"]["ap"], "roc_auc": v["ranking"]["roc_auc"],
                             "base_rate": v["ranking"]["base_rate"], "recall": a1["recall"],
                             "fa_per_day": a1["false_alarms_per_day"], "median_lead_min": a1["median_lead_min"],
                             "detected": a1["detected"], "onsets": a1["onsets"],
                             "beats_best_baseline_ap": sg.get(m, {}).get("beats_best_baseline_ap"),
                             "beats_best_baseline_recall": sg.get(m, {}).get("beats_best_baseline_recall"),
                             "d_ap_ci": sg.get(m, {}).get("d_ap_ci"), "d_recall_ci": sg.get(m, {}).get("d_recall_ci")})
            seed_rows = None
            if seeds and H in seeds.get("horizons", {}):
                seed_rows = {m: {"ap": v["ranking"]["ap"], "recall": v["at_budget"]["1.0"]["recall"]}
                             for m, v in seeds["horizons"][H].items() if m.startswith("N")}
            P[H] = {"rows": rows, "best_baseline": best, "seed_2_3": seed_rows}
        out["prediction"][s] = P
        if roll:
            out["folds"][s] = {"folds": roll["folds"], "pooled": roll["pooled"]}
        det = _j(f"detect_{s}.json")
        if det:
            out["detection"][s] = det
        cor = _j(f"correlation_{s}.json")
        if cor:
            out["correlation"][s] = cor
    for a, b in (("bgl", "thunderbird"), ("thunderbird", "bgl")):
        x = _j(f"pred_cross_{a}_to_{b}.json")
        if x:
            out["transfer"][f"{a}_to_{b}"] = x
    out["rootcause"] = hadoop()
    return out


def pr_curve(system: str, H: int, model: str, points: int = 200) -> dict | None:
    """Precision-recall over the pooled rolling test samples, from the saved per-sample scores."""
    for tag in ("_ens", ""):
        p = C.MODELS / f"scores_rolling{tag}_{system}_H{H}.npz"
        if p.exists():
            z = np.load(p)
            if model in z:
                y, s = z["y"].astype(int), z[model].astype(float)
                o = np.argsort(-s, kind="stable")
                tp = np.cumsum(y[o])
                k = np.arange(1, y.size + 1)
                prec, rec = tp / k, tp / max(y.sum(), 1)
                sel = np.unique(np.linspace(0, y.size - 1, points).astype(int))
                return {"model": model, "precision": np.round(prec[sel], 4).tolist(), "recall": np.round(rec[sel], 4).tolist(),
                        "base_rate": float(y.mean()), "samples": int(y.size),
                        "note": "per-sample precision/recall over pooled out-of-sample scores (not per-incident)"}
    return None


def warm() -> None:
    """Load the large tables once so the first clicks are fast."""
    for s in SYSTEMS:
        try:
            templates(s), activity_df(s), streams(s), tpl_bins(s), sysdata(s), _run_stats(s), _tpl_service(s)
        except FileNotFoundError:
            pass


def meta() -> dict:
    out = {"systems": []}
    for s in SYSTEMS:
        if not (UI / f"{s}_activity.parquet").exists():
            continue
        lo, hi = data_range(s)
        hs = available_horizons(s)
        info = {"id": s, "name": NAMES[s], "entity_kind": ENTITY_KIND[s], "range": [lo, hi], "categories": categories(s),
                "horizons": hs, "streams": (UI / f"{s}_streams.parquet").exists(),
                "rawlines": (UI / f"{s}_rawlines.parquet").exists(), "replay": {}}
        for H in hs:
            _, m = replay(s, H)
            c = m["cases"]
            info["replay"][str(H)] = {"window": m["window"], "check": m["check"],
                                      "cases": {"warned": sorted(c["warned"], key=lambda x: -x["lead_min"])[:12],
                                                "missed": [x for x in c["missed"] if x.get("predictable")][:8],
                                                "false_alarm_episodes": sorted(c["false_alarm_episodes"], key=lambda x: -x["samples"])[:8]},
                                      "counts": {k: len(v) for k, v in c.items()}}
        out["systems"].append(info)
    out["systems"].append({"id": "hadoop", "name": NAMES["hadoop"], "rootcause_only": True})
    return out


# ------------------------------------------------------------------ node watchlist (lp2/noderisk.py, BGL only)
@lru_cache(maxsize=1)
def _noderisk_table() -> pl.DataFrame:
    from lp2.noderisk import TABLE_PATH
    return pl.read_parquet(TABLE_PATH).sort(["t", "rank"])


@lru_cache(maxsize=1)
def _noderisk_report() -> dict:
    from lp2.noderisk import REPORT_PATH
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def _watchlist_reason(at: int, table: pl.DataFrame) -> str:
    """Why the watchlist is empty at hour `at`."""
    if at < int(table["t"].min()):
        return "before the validation period: the node model was trained on this period"
    if at > int(table["t"].max()):
        return "after the end of the data"
    return "no node had a line in the previous 7 days"


def _watchlist_node(system: str, row: dict, tiers: dict) -> dict:
    """One ranked node with its location, tier, the tier's measured hit rates and two reasons."""
    tier = tiers[row["tier"]]
    return {"rank": int(row["rank"]), "node": row["node"], "midplane": row["midplane"],
            "location": f"{row['midplane']} (rack {location_of(system, row['node'])})",
            "tier": row["tier"], "score": round(float(row["score"]), 4),
            "hit_rate": tier["hit_rate_test"], "hit_rate_val": tier["hit_rate_val"],
            "reasons": [x for x in (row["reason1"], row["reason2"]) if x],
            "err_1h": int(row["err_1h"]), "err_24h": int(row["err_24h"])}


def node_watchlist(system: str, asof: int, top: int = 10) -> dict:
    """Nodes most likely to raise an alert in the next 24 h, as ranked at the last full hour strictly before asof.
    Every number in a row was computed from lines at or before that hour; the table holds no label column."""
    _check(system)
    if system != "bgl":
        return {"available": False, "system": system, "asof": asof, "reason": "the node watchlist is built for BGL only"}
    from lp2.noderisk import HOUR, HORIZON_H
    table, report = _noderisk_table(), _noderisk_report()
    at = (int(asof) - 1) // HOUR * HOUR                     # strictly before asof
    rows = table.filter((pl.col("t") == at) & (pl.col("rank") <= int(top)))
    tiers = {name: {"hit_rate_test": test["hit_rate"], "hit_rate_val": report["tiers"]["val"][name]["hit_rate"],
                    "per_hour_test": test["per_hour"]} for name, test in report["tiers"]["test"].items()}
    base_rate = {"val": report["sample"]["base_rate"]["val"], "test": report["sample"]["base_rate"]["test"]}
    out = {"system": system, "asof": int(asof), "at": at, "horizon_h": HORIZON_H, "ranker": report["chosen"],
           "status": report["status"], "versus_random_on_validation": report["versus_random_node_on_validation"],
           "tiers": tiers, "base_rate": base_rate, "tier_rule": report["tiers"]["rule"],
           "scope": "per-node: will this node log an alert line in the next 24 h? Ranked from its own and its "
                    "midplane's error-like lines; the benchmark labels are never an input."}
    if rows.is_empty():
        return {**out, "available": False, "reason": _watchlist_reason(at, table), "nodes": []}
    nodes = [_watchlist_node(system, row, tiers) for row in rows.iter_rows(named=True)]
    return {**out, "available": True, "period": rows["split"][0], "nodes": nodes}


# ------------------------------------------------------------------ pattern warnings (lp2/patterns.py, BGL only)
@lru_cache(maxsize=1)
def _pattern_triggers() -> pl.DataFrame:
    from lp2.patterns import TRIGGERS_PATH
    return pl.read_parquet(TRIGGERS_PATH)


@lru_cache(maxsize=1)
def _pattern_report() -> dict:
    from lp2.patterns import REPORT_PATH
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def _pattern_pairs(report: dict) -> list[dict]:
    """The kept pairs with their validation and test hit rates, case counts and median delays."""
    return [{"a_category": p["a_category"], "b_alert": p["b_alert"],
             "hit_rate_test": p["test"]["hit_rate"], "hit_rate_val": p["val"]["hit_rate"],
             "cases_test": p["test"]["cases"], "cases_val": p["val"]["cases"],
             "median_delay_s_test": p["test"]["median_delay_s"], "median_delay_s_val": p["val"]["median_delay_s"]}
            for p in report["kept"]]


def pattern_warnings(system: str, asof: int) -> dict:
    """Warnings for nodes where an error category A of a kept pair appeared in the last 30 minutes up to asof, with
    the pair's measured hit rate and median delay. Reads only label-free trigger rows at or before asof."""
    _check(system)
    if system != "bgl":
        return {"available": False, "system": system, "asof": asof, "reason": "pattern warnings are built for BGL only"}
    from lp2.patterns import WINDOW_S
    report = _pattern_report()
    pairs = _pattern_pairs(report)
    out = {"system": system, "asof": int(asof), "status": report["status"], "window_min": WINDOW_S // 60,
           "keep_rule": report["keep_rule"], "pairs": pairs}
    if int(asof) < report["periods"]["val"]["from"]:
        return {**out, "available": False, "warnings": [],
                "reason": "before the validation period: the pairs were counted on this period"}
    triggers = _pattern_triggers()
    recent = triggers.filter((pl.col("t") <= int(asof)) & (pl.col("t") > int(asof) - WINDOW_S)).sort("t", descending=True)
    warnings = []
    for row in recent.iter_rows(named=True):
        for pair in pairs:
            if pair["a_category"] != row["a_cat"]:
                continue
            warnings.append({"node": row["node"], "location": location_of(system, row["node"]),
                             "seen_at": int(row["t"]), "minutes_ago": round((int(asof) - int(row["t"])) / 60, 1),
                             **pair})
    return {**out, "available": True, "warnings": warnings}
