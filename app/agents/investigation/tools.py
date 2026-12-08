"""The investigation's read-only tools (plan section 4).

    get_historical_data(start, end)   streams, activity and detector anomaly points of a region
    build_evidence_graph(start, end)  C3 incidents of a region with their initiator candidates
    transformer_inference(start, end) the N2 transformer's recorded scores and alarm runs over a region
    finish(reason, open_questions)    ends the investigation (handled by the graph, not here)

Every tool clips its span to [asof - 100 h, asof] (the time fence), reuses the existing store functions (no new
correlation logic), and returns a compact summary while the full result stays in a cache keyed by
(system, asof, tool, arguments). The summaries carry counts, categories, times and line numbers only: raw log
text never reaches a controller, so instructions hidden in log lines cannot steer it.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from functools import lru_cache

import numpy as np

from app import store
from app.agents.investigation.config import CONFIG
from lp2 import common as C
from lp2.groups import GAP

BIN = store.BIN
TOOLS = ("get_historical_data", "build_evidence_graph", "transformer_inference", "finish")

_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 512
_lock = threading.Lock()


def cache_clear() -> None:
    with _lock:
        _CACHE.clear()


def fmt_t(t: int | None) -> str:
    return "?" if t is None else store._fmt(t)[11:]


def span_text(lo: int, hi: int) -> str:
    a, b = store._fmt(lo), store._fmt(hi)
    return f"{a}–{b[11:] if a[:10] == b[:10] else b}"


class Toolbox:
    """The tools for one (system, asof). Tools are pure functions of their clipped span, so results are cached."""

    def __init__(self, system: str, asof: int, horizon: int = 120, cfg: dict | None = None):
        self.system, self.asof, self.horizon = system, int(asof), int(horizon)
        self.cfg = cfg or CONFIG
        self.cap = self.asof - int(self.cfg["max_lookback_h"] * 3600)
        self.kind = store.ENTITY_KIND[system]

    # ------------------------------------------------------------ fence and cache
    def clip(self, start, end) -> tuple[int, int, list[str]]:
        """Clip a requested span to [asof - max_lookback_h, asof], on 5-minute boundaries."""
        notes = []
        lo, hi = int(start), int(end)
        if hi > self.asof:
            notes.append(f"end clipped to the replay time {fmt_t(self.asof)}")
            hi = self.asof
        if lo < self.cap:
            notes.append(f"start clipped to the {self.cfg['max_lookback_h']} h look-back cap")
            lo = self.cap
        lo, hi = lo // BIN * BIN, min(-(-hi // BIN) * BIN, self.asof)
        if hi - lo < BIN:
            lo = max(self.cap, hi - BIN)
        return lo, hi, notes

    def key(self, tool: str, lo: int, hi: int) -> tuple:
        return (self.system, self.asof, tool, lo, hi, self.horizon if tool == "transformer_inference" else None)

    def call(self, tool: str, start, end) -> dict:
        """Run (or serve from cache) one tool on a span. Returns {summary, full, cached, ms, span, notes, key}."""
        lo, hi, notes = self.clip(start, end)
        k = self.key(tool, lo, hi)
        t0 = time.perf_counter()
        with _lock:
            hit = _CACHE.get(k)
            if hit is not None:
                _CACHE.move_to_end(k)
        cached = hit is not None
        if hit is None:
            fn = {"get_historical_data": self._historical, "build_evidence_graph": self._graph,
                  "transformer_inference": self._transformer}[tool]
            full, summary = fn(lo, hi)
            hit = {"full": full, "summary": summary}
            with _lock:
                _CACHE[k] = hit
                while len(_CACHE) > _CACHE_MAX:
                    _CACHE.popitem(last=False)
        return {"summary": hit["summary"], "full": hit["full"], "cached": cached,
                "ms":round((time.perf_counter() - t0) * 1000, 1), "span": [lo, hi], "notes": notes, "key": k}

    def get(self, tool: str, lo: int, hi: int) -> dict | None:
        with _lock:
            return _CACHE.get(self.key(tool, lo, hi))

    # ------------------------------------------------------------ get_historical_data
    def _anomaly_runs(self, lo: int, hi: int) -> tuple[list[dict], list[str]]:
        """Detector runs (D0 error-spike rule and the best detector by AP) inside [lo, hi)."""
        try:
            models = store.anomaly_models(self.system)
        except Exception as e:  # detector tables not built: the investigation goes on without anomaly points
            return [], [f"detector scores unavailable ({e})"]
        dets = [m["id"] for m in models["models"] if m["kind"] == "detector"]
        use = [d for d in dict.fromkeys(["D0_error_ratio", models["default"]]) if d in dets]
        runs = []
        for d in use:
            A = store.anomalies(self.system, d, lo, hi, self.asof)
            for r in A["regions"]:
                runs.append({"detector": d, "name": store.DETECTOR_NAMES[d], "start": int(r["start"]),
                             "end": int(min(r["end"], self.asof)), "t": int(r["peak_t"]), "strength": r["strength"],
                             "bins": int(r["bins"])})
        return sorted(runs, key=lambda r: r["t"]), [] if use else ["no detector scores for this system"]

    def _historical(self, lo: int, hi: int):
        S = store.streams(self.system)
        W = store.window(self.system, lo, hi, self.asof)
        ids = W["ids"]
        m = (W["end"] >= lo) & (W["start"] < hi)
        ent, cat = S.entity[ids][m], S.category[ids][m]
        st, en, ln = W["start"][m], W["end"][m], W["lines"][m]
        fl, sev = S.first_line[ids][m], S.sev[ids][m]
        A = store.activity_df(self.system)
        b = A["bin"].to_numpy()
        a, z = np.searchsorted(b, lo // BIN, "left"), np.searchsorted(b, hi // BIN, "left")  # bins ending <= hi
        total, err = int(A["total"].to_numpy()[a:z].sum()), int(A["err"].to_numpy()[a:z].sum())
        cats = []
        for c in np.unique(cat.astype(str)) if cat.size else []:
            k = cat == c
            first = int(np.argmin(st[k]))
            cats.append({"category": str(c), "name": store.SHORT_CAT.get(str(c), str(c)), "lines": int(ln[k].sum()),
                         "nodes": int(np.unique(ent[k].astype(str)).size), "first_seen": int(max(st[k][first], lo)),
                         "active_at_start": bool(st[k][first] < lo), "first_line": int(fl[k][first])})
        cats.sort(key=lambda c: -c["lines"])
        runs, notes = self._anomaly_runs(lo, hi)
        lead = lo + self.cfg["quiet_lead_in_min"] * 60
        quiet = not any(r["start"] < lead and r["end"] > lo for r in runs)
        pts = sorted(sorted(runs, key=lambda r: -(r["strength"] or 0))[: self.cfg["max_anomaly_points"]], key=lambda r: r["t"])
        full = {"span": [lo, hi], "streams": {"entity": ent.astype(str).tolist(), "category": cat.astype(str).tolist(),
                                              "start": st.tolist(), "end": en.tolist(), "lines": ln.tolist(),
                                              "first_line": fl.tolist(), "severity": sev.tolist()},
                "bins": {"bin": b[a:z].tolist(), "total": A["total"].to_numpy()[a:z].tolist(),
                         "err": A["err"].to_numpy()[a:z].tolist()},
                "anomaly_runs": runs, "categories": cats}
        summary = {"start": lo, "end": hi, "hours": round((hi - lo) / 3600, 2), "lines": total, "error_lines": err,
                   "error_like_streams": int(m.sum()), "nodes": int(np.unique(ent.astype(str)).size) if ent.size else 0,
                   "top_categories": [{k: c[k] for k in ("category", "name", "lines", "nodes", "first_seen", "active_at_start")}
                                      for c in cats[:6]],
                   "anomalies": [{"detector": r["detector"], "t": r["t"], "strength": r["strength"]} for r in pts],
                   "anomaly_runs_total": len(runs), "quiet_lead_in": quiet, "notes": notes}
        return full, summary

    # ------------------------------------------------------------ build_evidence_graph
    def _node_firsts(self, W: dict, comp: int) -> dict:
        """Per category: on how many nodes with 2+ error categories it came first, plus same-node examples.
        Counts over the group's streams (first start per node and category); no new grouping."""
        S = store.streams(self.system)
        mem = np.flatnonzero(W["comp"] == comp)
        ids = W["ids"][mem]
        first: dict[tuple, tuple] = {}
        for e, c, s, l in zip(S.entity[ids].astype(str), S.category[ids].astype(str), W["start"][mem], S.first_line[ids]):
            k = (e, c)
            if k not in first or s < first[k][0]:
                first[k] = (int(s), int(l))
        by_node: dict[str, dict] = {}
        for (e, c), v in first.items():
            by_node.setdefault(e, {})[c] = v
        out: dict[str, dict] = {}
        for e, d in by_node.items():
            if len(d) < 2:
                continue
            seq = sorted(d.items(), key=lambda kv: kv[1][0])
            t0 = seq[0][1][0]
            winners = [c for c, v in seq if v[0] == t0]
            for i, (c, (t, l)) in enumerate(seq):
                o = out.setdefault(c, {"multi_nodes": 0, "first_on": 0, "led": [], "followed": []})
                o["multi_nodes"] += 1
                if len(winners) == 1 and c == winners[0]:
                    o["first_on"] += 1
                    nc, (nt, nl) = seq[1]
                    o["led"].append({"entity": e, "from": c, "t_from": t, "line_from": l, "to": nc, "t_to": nt, "line_to": nl})
                elif c not in winners or len(winners) > 1:
                    pc = winners[0] if winners[0] != c else winners[1]
                    pt, pline = d[pc]
                    o["followed"].append({"entity": e, "from": pc, "t_from": pt, "line_from": pline, "to": c, "t_to": t, "line_to": l})
        for o in out.values():
            o["led"] = sorted(o["led"], key=lambda x: x["t_from"])[:40]
            o["followed"] = sorted(o["followed"], key=lambda x: x["t_from"])[:40]
        return out

    def significant(self, g: dict) -> bool:
        c = self.cfg
        return (g["max_severity"] >= c["incident_min_severity"] and not g["long_running"]
                and (g["lines"] >= c["incident_min_lines"] or g["entities"] >= c["incident_min_entities"]))

    def _graph(self, lo: int, hi: int):
        H = self.call("get_historical_data", lo, hi)["full"]
        L = store.group_list(self.system, lo, hi, self.asof, limit=1000)
        sig = [g for g in L["shown"] if self.significant(g)]
        main = pick_main(sig, H["anomaly_runs"], self.asof)
        order = sorted(sig, key=lambda g: (g["key"] != (main or {}).get("key"), not g["ongoing"], -g["entities"], -g["lines"]))
        W = store.window(self.system, lo, hi, self.asof)
        incidents = []
        for g in order[: self.cfg["top_incidents"]]:
            E = store.evidence_graph(self.system, lo, hi, self.asof, g["key"])
            D = store.group_detail(self.system, lo, hi, self.asof, g["key"])
            nf = self._node_firsts(W, g["comp"])
            cats = []
            for c in E["categories"]:
                f = nf.get(c["category"], {"multi_nodes": 0, "first_on": 0, "led": [], "followed": []})
                cats.append({k: c[k] for k in ("category", "name", "first_seen", "first_entity", "first_line", "lines",
                                               "entities", "spread_links", "precedes", "preceded_by", "score", "why")}
                            | {"multi_nodes": f["multi_nodes"], "first_on": f["first_on"],
                               "led": f["led"], "followed": f["followed"]})
            ctxd = D["context"] if D else {}
            incidents.append({
                "key": g["key"], "comp": g["comp"], "main": bool(main and g["key"] == main["key"]),
                "category": g["dominant_category"], "name": store.SHORT_CAT.get(g["dominant_category"], g["dominant_category"]),
                "title": f"{store.SHORT_CAT.get(g['dominant_category'], g['dominant_category'])} on {g['entities']} "
                         f"{self.kind}{'s' if g['entities'] != 1 else ''}",
                "start": g["start"], "end": g["end"], "ongoing": g["ongoing"], "duration_min": g["duration_min"],
                "entities": g["entities"], "lines": g["lines"], "severity": g["max_severity"],
                "category_lines": g["category_lines"],
                "starts_at_region_edge": bool(g["start"] < lo + self.cfg["edge_min"] * 60),
                "categories": cats, "candidates": [c["category"] for c in E["candidates"]],
                "precedence": E["precedence"][:12],
                "services": [s["service"] for s in ctxd.get("services", [])[:4]],
                "dependencies": [d["name"] for d in ctxd.get("dependencies", [])[:4]],
                "locations": ctxd.get("locations", [])[:4]})
        full = {"span": [lo, hi], "groups_total": L["total_groups"], "entities": L["entities"],
                "significant": len(sig), "active_significant": sum(1 for g in sig if g["ongoing"]),
                "small_active": sum(1 for g in L["shown"] if g["ongoing"] and not self.significant(g)),
                "main": main["key"] if main else None, "incidents": incidents}
        summary = {"start": lo, "end": hi, "groups": L["total_groups"], "significant_incidents": len(sig),
                   "main_incident": main["key"] if main else None,
                   "incidents": [graph_incident_summary(i) for i in incidents]}
        return full, summary

    # ------------------------------------------------------------ transformer_inference
    def transformer_horizon(self) -> int:
        hs = self.cfg["transformer_horizons"]
        return min(hs, key=lambda h: (abs(h - self.horizon), -h))

    def _transformer(self, lo: int, hi: int):
        H = self.transformer_horizon()
        z = _scores(self.system, H)
        name = self.cfg["transformer_model"]
        base = {"model": name, "horizon_min": H, "source": "recorded inference from the rolling evaluation",
                "input_window": "the 24 five-minute bins (2 h) before each sample time; some per-bin features compare "
                                "with the trailing 24 h",
                "alarm_rule": "score above that fold's validation threshold for 1 false alarm/day",
                "scores_are": "raw scores, not calibrated probabilities"}
        if z is None:
            full = {"span": [lo, hi], "available": False, "e": [], "score": [], "alarm": [], "runs": [], **base}
            return full, {"start": lo, "end": hi, "available": False, "samples": 0,
                          "why_missing": "no recorded transformer scores for this system and horizon", **base}
        e, s, a = z
        k = (e >= lo) & (e <= hi) & (e <= self.asof)
        e, s, a = e[k], s[k], a[k]
        cov = [int(z[0].min()), int(z[0].max())]
        runs = alarm_runs(e, a, s, self.cfg["alarm_gap_min"] * 60)
        avail = bool(e.size)
        full = {"span": [lo, hi], "available": avail, "e": e.tolist(), "score": s.tolist(), "alarm": a.tolist(),
                "runs": runs, "recorded_period": cov, **base}
        summary = {"start": lo, "end": hi, "available": avail, "samples": int(e.size),
                   "alarm_runs": [{k2: r[k2] for k2 in ("start", "end", "max_score", "max_t", "samples", "open_start")}
                                  for r in runs[-6:]],
                   "alarm_runs_total": len(runs), **base}
        if avail:
            i = int(np.argmax(s))
            summary.update({"max_score": round(float(s[i]), 4), "max_t": int(e[i])})
        else:
            summary["why_missing"] = ("recorded scores exist only for the rolling test period "
                                      f"{span_text(*cov)}, at sampled times")
        return full, summary


# ---------------------------------------------------------------- helpers
@lru_cache(maxsize=8)
def _scores(system: str, H: int):
    p = C.MODELS / f"scores_rolling_neural_{system}_H{H}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    name = CONFIG["transformer_model"]
    if name not in z.files:
        return None
    o = np.argsort(z["e"], kind="stable")      # the labels (y) in this file are never read
    return z["e"][o].astype(np.int64), z[name][o].astype(np.float64), z[f"alarm1_{name}"][o].astype(bool)


def alarm_runs(e: np.ndarray, alarm: np.ndarray, score: np.ndarray, gap_s: int) -> list[dict]:
    """Runs of alarmed samples; alarmed samples less than gap_s apart belong to one run. `open_start`: the run
    begins at the first sample of the span, so the alarm may have begun earlier."""
    idx = np.flatnonzero(alarm)
    runs = []
    if idx.size == 0:
        return runs
    cut = np.flatnonzero(np.diff(e[idx]) > gap_s) + 1
    for g in np.split(idx, cut):
        j = g[np.argmax(score[g])]
        runs.append({"start": int(e[g[0]]), "end": int(e[g[-1]]), "max_score": round(float(score[j]), 4),
                     "max_t": int(e[j]), "samples": int(g.size), "open_start": bool(g[0] == 0)})
    return runs


def pick_main(sig: list[dict], runs: list[dict], asof: int) -> dict | None:
    """The main incident: the significant incident overlapping the latest anomaly point (latest first), else the
    largest one still active at asof, else none."""
    for r in sorted(runs, key=lambda r: -r["t"]):
        hit = [g for g in sig if g["start"] <= r["t"] + BIN and g["end"] + GAP >= r["t"]]
        if hit:
            return max(hit, key=lambda g: (g["entities"], g["lines"]))
    act = [g for g in sig if g["ongoing"]]
    return max(act, key=lambda g: (g["entities"], g["lines"])) if act else None


def graph_incident_summary(i: dict) -> dict:
    """What a controller sees of one incident: counts, times, categories and line numbers, never raw text."""
    by = {c["category"]: c for c in i["categories"]}
    top = [by[k] for k in i["candidates"] if k in by][:3]
    return {"key": i["key"], "title": i["title"], "main": i["main"], "start": i["start"], "end": i["end"],
            "ongoing": i["ongoing"], "nodes": i["entities"], "lines": i["lines"],
            "categories": [c["name"] for c in sorted(i["categories"], key=lambda c: -c["lines"])],
            "starts_at_region_edge": i["starts_at_region_edge"],
            "initiators": [{"category": c["category"], "name": c["name"], "first_seen": c["first_seen"],
                            "first_node": c["first_entity"], "came_before": c["precedes"], "came_after": c["preceded_by"],
                            "spread_links": c["spread_links"], "first_on_nodes": c["first_on"],
                            "multi_type_nodes": c["multi_nodes"], "line": c["first_line"]} for c in top]}
