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
def window(system: str, lo: int, hi: int, asof: int | None):
    """Streams overlapping [lo, min(hi, asof)) cut at asof, merged into C3 groups."""
    S = streams(system)
    cut = hi if asof is None else min(hi, asof)
    n_cand = int(np.searchsorted(S.start, cut, "left"))
    ids = np.flatnonzero(S.end[:n_cand] >= lo - GAP)
    st, en, ln = S.start[ids].copy(), S.end[ids].copy(), S.lines[ids].copy()
    keep = np.ones(ids.size, bool)
    if asof is not None:
        for j in np.flatnonzero(en >= asof):
            r = S.bins_of(int(ids[j]), asof)
            if r.size == 0:
                keep[j] = False
                continue
            en[j], ln[j] = int(S.b_t1[r].max()), int(S.b_n[r].sum())
    ids, st, en, ln = ids[keep], st[keep], en[keep], ln[keep]
    if ids.size == 0:
        return {"ids": ids, "start": st, "end": en, "lines": ln, "comp": np.zeros(0, np.int64), "edges": [], "groups": []}
    comp, edges = merge(st, en, S.cat_code[ids], S.ent_code[ids])
    df = pl.DataFrame({"comp": comp, "j": np.arange(ids.size), "sid": S.sid[ids], "start": st, "end": en, "lines": ln,
                       "entity": S.entity[ids].tolist(), "category": S.category[ids].tolist(), "sev": S.sev[ids]})
    dom = (df.group_by(["comp", "category"]).agg(pl.col("lines").sum().alias("cl"))
             .sort(["comp", "cl"], descending=[False, True]).group_by("comp", maintain_order=True)
             .agg(pl.col("category").first().alias("dominant"), pl.col("category").alias("cats"), pl.col("cl")))
    top = df.sort("lines", descending=True).group_by("comp", maintain_order=True).agg(pl.col("j").first().alias("top_j"))
    g = (df.group_by("comp").agg(pl.col("sid").min().alias("key_sid"), pl.col("start").min(), pl.col("end").max(),
                                  pl.col("lines").sum(), pl.len().alias("streams"), pl.col("entity").n_unique().alias("entities"),
                                  pl.col("category").n_unique().alias("n_categories"), pl.col("sev").max().alias("max_sev"))
           .join(dom, on="comp").join(top, on="comp")
           .filter((pl.col("end") >= lo) & (pl.col("start") < cut)))
    groups = []
    for r in g.iter_rows(named=True):
        j = int(r["top_j"])
        groups.append({"key": f"G{r['key_sid']}", "comp": int(r["comp"]), "start": int(r["start"]), "end": int(r["end"]),
                       "duration_min": round((r["end"] - r["start"]) / 60, 1), "lines": int(r["lines"]),
                       "streams": int(r["streams"]), "entities": int(r["entities"]), "categories": int(r["n_categories"]),
                       "dominant_category": r["dominant"],
                       "category_lines": dict(zip(r["cats"], [int(x) for x in r["cl"]])),
                       "max_severity": int(r["max_sev"]),
                       "top_template": tpl_info(system, int(S.tpl[ids[j]]))["template"],
                       "ongoing": bool(asof is not None and r["end"] >= asof - GAP),
                       "long_running": bool(r["end"] - r["start"] > LONG_S)})
    return {"ids": ids, "start": st, "end": en, "lines": ln, "comp": comp, "edges": edges, "groups": groups}


def group_list(system: str, lo: int, hi: int, asof: int | None, limit: int = 40, min_lines: int = 1) -> dict:
    W = window(system, lo, hi, asof)
    gs = [g for g in W["groups"] if g["lines"] >= min_lines]
    shown = sorted(gs, key=lambda g: -g["lines"])[:limit]
    ents = set()
    S = streams(system)
    keys = {g["comp"] for g in gs}
    if W["ids"].size:
        sel = np.isin(W["comp"], list(keys))
        ents = set(S.entity[W["ids"][sel]].tolist())
    return {"total_groups": len(gs), "total_lines": int(sum(g["lines"] for g in gs)), "entities": len(ents),
            "shown": sorted(shown, key=lambda g: g["start"]), "limit": limit,
            "scope": ("groups recomputed from error-like lines observed before the replay cursor" if asof is not None else
                      "groups computed over the selected range with all observations (retrospective)")}


def _fmt(t: int) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def group_detail(system: str, lo: int, hi: int, asof: int | None, key: str, max_lanes: int = 16) -> dict | None:
    W = window(system, lo, hi, asof)
    g = next((x for x in W["groups"] if x["key"] == key), None)
    if g is None:
        return None
    S = streams(system)
    mem = np.flatnonzero(W["comp"] == g["comp"])
    ids = W["ids"][mem]
    rows = []
    for j, i in zip(mem, ids):
        rows.append({"sid": int(S.sid[i]), "entity": S.entity[i], "category": S.category[i], "start": int(W["start"][j]),
                     "end": int(W["end"][j]), "lines": int(W["lines"][j]), "first_line": int(S.first_line[i]),
                     "severity": int(S.sev[i]), **{k: v for k, v in tpl_info(system, int(S.tpl[i])).items()
                                                     if k in ("template", "component")}})
    ent_lines: dict[str, int] = {}
    for r in rows:
        ent_lines[r["entity"]] = ent_lines.get(r["entity"], 0) + r["lines"]
    lanes = sorted(ent_lines, key=lambda e: -ent_lines[e])
    shown, rest = lanes[:max_lanes], lanes[max_lanes:]
    other = "other entities" if rest else None
    marks = []
    for r, i in zip(rows, ids):
        lane = r["entity"] if r["entity"] in shown else other
        for b in S.bins_of(int(i), asof):
            marks.append({"lane": lane, "sid": r["sid"], "category": r["category"], "t": int(S.b_t0[b]),
                          "t_last": int(S.b_t1[b]), "n": int(S.b_n[b]), "first_line": int(S.b_first[b]),
                          "tpl": str(int(S.b_tpl[b]))})
    if len(marks) > 6000:          # very large groups: aggregate per lane, category and 5-minute bin
        agg: dict[tuple, dict] = {}
        for m in marks:
            k = (m["lane"], m["category"], m["t"] // BIN)
            a = agg.setdefault(k, {**m, "n": 0})
            a["n"] += m["n"]
            a["first_line"] = min(a["first_line"], m["first_line"])
        marks = list(agg.values())
    pos = {int(j): n for n, j in enumerate(mem)}
    E = [(a, b, rule) for a, b, rule in W["edges"] if a in pos and b in pos]
    by_rule = {"entity": 0, "category": 0}
    edges = []
    for a, b, rule in E:
        by_rule[rule] += 1
        if len(edges) < 40:
            ra, rb = rows[pos[a]], rows[pos[b]]
            if rule == "entity":
                why = (f"same {ENTITY_KIND[system]} {ra['entity']}: the {CAT_NAMES.get(rb['category'], rb['category'])} stream "
                       f"started {_fmt(rb['start'])} while the {CAT_NAMES.get(ra['category'], ra['category'])} stream was "
                       f"active (or within 30 min of its last line)")
            else:
                gap = (rb["start"] - ra["start"]) / 60
                why = (f"same category ({CAT_NAMES.get(ra['category'], ra['category'])}) on {ra['entity'] or '?'} and "
                       f"{rb['entity'] or '?'}, starting {gap:.1f} min apart")
            edges.append({"a": ra["sid"], "b": rb["sid"], "rule": rule, "why": why})
    tpls = {m["tpl"] for m in marks}
    return {**g, "entity_kind": ENTITY_KIND[system], "context": _context(system, rows),
            "streams_detail": sorted(rows, key=lambda r: r["start"])[:400],
            "lanes": shown + ([other] if other else []), "other_entities": len(rest), "marks": marks,
            "templates": {t: {**tpl_info(system, int(t)), "tpl": t} for t in tpls},
            "edges": edges, "edges_by_rule": by_rule, "edges_total": len(E)}


_HOST = re.compile(r"^([A-Za-z]+(?:-[A-Za-z]+)?)\d*$")


def location_of(system: str, entity: str) -> str:
    """Where an entity sits: BGL rack (R02 of R02-M1), Thunderbird host group (cn of cn914, tbird-admin of tbird-admin1)."""
    if not entity:
        return "unknown"
    if system == "bgl":
        return entity.split("-")[0]
    m = _HOST.match(entity)
    return f"{m.group(1)}*" if m else "other"


def _context(system: str, rows: list[dict]) -> dict:
    """Enrichment of a group: services (programs named in the messages), dependencies, locations."""
    svc: dict[str, dict] = {}
    deps: dict[str, int] = {}
    loc: dict[str, set] = {}
    for r in rows:
        name, dep = service_of(r.get("component"))
        a = svc.setdefault(name, {"service": name, "dependency": dep, "lines": 0})
        a["lines"] += r["lines"]
        for d in (dep, CAT_DEPENDENCY.get(r["category"])):
            if d:
                deps[d] = deps.get(d, 0) + r["lines"]
        loc.setdefault(location_of(system, r["entity"]), set()).add(r["entity"])
    return {"services": sorted(svc.values(), key=lambda x: -x["lines"])[:8],
            "dependencies": [{"name": k, "lines": v} for k, v in sorted(deps.items(), key=lambda kv: -kv[1])],
            "locations": [{"name": k, "count": len(v)} for k, v in sorted(loc.items(), key=lambda kv: -len(kv[1]))][:8],
            "location_kind": "rack" if system == "bgl" else "host group",
            "environment": NAMES[system], "version": None,
            "note": "services from the program named in each message; dependencies from service and message category; "
                    "software versions are not recorded in these logs"}


def evidence_graph(system: str, lo: int, hi: int, asof: int | None, key: str, max_entities: int = 12) -> dict | None:
    """Root-cause evidence graph of one group: which category came first, which preceded which on the same entity,
    how far each spread, and the services and entities involved. A temporal-precedence heuristic, not proof."""
    W = window(system, lo, hi, asof)
    g = next((x for x in W["groups"] if x["key"] == key), None)
    if g is None:
        return None
    S = streams(system)
    mem = np.flatnonzero(W["comp"] == g["comp"])
    ids = W["ids"][mem]
    pos = {int(j): k for k, j in enumerate(mem)}
    cat, ent = S.category[ids], S.entity[ids]
    st, ln = W["start"][mem], W["lines"][mem]
    comp = [tpl_info(system, int(S.tpl[i]))["component"] for i in ids]
    prec: dict[tuple, int] = {}
    spread: dict[str, int] = {}
    for a, b, rule in W["edges"]:
        if a in pos and b in pos:
            ca, cb = cat[pos[a]], cat[pos[b]]
            if rule == "entity" and ca != cb:
                prec[(ca, cb)] = prec.get((ca, cb), 0) + 1
            elif rule == "category":
                spread[ca] = spread.get(ca, 0) + 1
    cats = []
    for c in np.unique(cat):
        m = cat == c
        k = int(np.flatnonzero(m)[np.argmin(st[m])])
        cats.append({"category": str(c), "name": SHORT_CAT.get(str(c), str(c)), "first_seen": int(st[k]),
                     "first_entity": ent[k], "first_template": tpl_info(system, int(S.tpl[ids[k]]))["template"],
                     "first_line": int(S.first_line[ids[k]]), "lines": int(ln[m].sum()),
                     "entities": int(np.unique(ent[m].astype(str)).size), "spread_links": spread.get(str(c), 0),
                     "precedes": sum(v for (x, _), v in prec.items() if x == c),
                     "preceded_by": sum(v for (_, y), v in prec.items() if y == c)})
    cats.sort(key=lambda x: x["first_seen"])
    t0 = cats[0]["first_seen"]
    for i, c in enumerate(cats):
        tot = c["precedes"] + c["preceded_by"]
        c["upstream_share"] = round(c["precedes"] / tot, 3) if tot else None
        c["score"] = round((1.0 if i == 0 else 0.0) + (c["upstream_share"] if tot else 0.5) - 0.5 * min(1, (c["first_seen"] - t0) / 3600), 3)
        why = [f"first seen {_fmt(c['first_seen'])[11:]} on {c['first_entity']}"
               + ("" if i else (f", {(cats[1]['first_seen'] - c['first_seen']) / 60:.0f} min before the next category"
                                if len(cats) > 1 else ""))]
        if tot:
            why.append(f"preceded another category on the same {ENTITY_KIND[system]} {c['precedes']}×, followed one {c['preceded_by']}×")
        if c["spread_links"]:
            why.append(f"spread to other {ENTITY_KIND[system]}s through {c['spread_links']} same-category links")
        c["why"] = why
    cand = sorted(cats, key=lambda c: -c["score"])[:3]
    # entities and services for the graph
    e_lines: dict[str, dict] = {}
    s_lines: dict[tuple, int] = {}
    for k in range(ids.size):
        d = e_lines.setdefault(ent[k], {})
        d[cat[k]] = d.get(cat[k], 0) + int(ln[k])
        sv = service_of(comp[k])[0]
        s_lines[(sv, cat[k])] = s_lines.get((sv, cat[k]), 0) + int(ln[k])
    top_e = sorted(e_lines, key=lambda e: -sum(e_lines[e].values()))[:max_entities]
    svc_tot: dict[str, int] = {}
    for (sv, _), v in s_lines.items():
        svc_tot[sv] = svc_tot.get(sv, 0) + v
    top_s = sorted(svc_tot, key=lambda x: -svc_tot[x])[:6]
    return {"key": key, "system": system, "entity_kind": ENTITY_KIND[system], "categories": cats, "candidates": cand,
            "precedence": [{"from": a, "to": b, "count": v} for (a, b), v in sorted(prec.items(), key=lambda kv: -kv[1])],
            "entities": [{"entity": e, "location": location_of(system, e), "lines": sum(e_lines[e].values()),
                          "categories": {str(c): v for c, v in e_lines[e].items()}} for e in top_e],
            "other_entities": max(0, len(e_lines) - len(top_e)),
            "services": [{"service": sv, "lines": svc_tot[sv],
                          "categories": {str(c): v for (x, c), v in s_lines.items() if x == sv}} for sv in top_s],
            "method": "candidates ranked by who came first, how often a category preceded others on the same "
                      f"{ENTITY_KIND[system]} (merge links), and how late it started; association in time and place, "
                      "not proven cause"}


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


def risk_series(system: str, H: int, lo: int, hi: int, asof: int | None, max_points: int = 6000) -> dict:
    df, meta = replay(system, H)
    end = hi if asof is None else min(hi, asof)
    sub = df.filter((pl.col("e") >= lo) & (pl.col("e") <= end))
    e, p, al, fold = (sub[c].to_numpy() for c in ("e", "prob", "alarm", "fold"))
    tier = sub["tier"].to_list()
    eps = _episodes(e, al, p)
    if e.size > max_points:                     # keep the per-bucket maximum (peaks matter for risk)
        step = math.ceil(e.size / max_points)
        k = np.arange(e.size) // step
        order = np.lexsort((-p, k))
        first = order[np.r_[True, np.diff(k[order]) != 0]]
        first.sort()
        e, p, fold = e[first], p[first], fold[first]
        tier = [tier[i] for i in first]
    thresholds = []
    for f in meta["folds"]:
        a, b = max(f["test"][0], lo), min(f["test"][1], end)
        if a < b:
            thresholds.append({"fold": f["fold"], "start": a, "end": b, "high": f["thr_prob"]["0.5"],
                               "medium": f["thr_prob"]["2.0"], "alarm": f["thr_prob"]["1.0"]})
    ons = []
    ae = df.filter(pl.col("alarm"))["e"].to_numpy()
    for o in meta["onsets"]:
        t = o["onset"]
        if not (lo <= t <= hi) or (asof is not None and t >= asof):
            continue
        a_lo, a_hi = np.searchsorted(ae, t - H * 60, "left"), np.searchsorted(ae, t, "left")
        row = {"onset": t, "label": o["label"], "first_line_no": o["first_line_no"],
               "warned": bool(a_hi > a_lo), "lead_min": round((t - int(ae[a_lo])) / 60, 1) if a_hi > a_lo else None}
        if asof is None or o["end"] < asof:
            row.update({"end": o["end"], "lines": o["lines"]})
        ons.append(row)
    return {"system": system, "horizon_min": H, "model": MODEL, "e": e.tolist(), "prob": np.round(p, 4).tolist(),
            "fold": fold.tolist(), "tier": tier, "alarm_episodes": eps, "thresholds": thresholds, "onsets": ons,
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


def risk_patterns(names, contrib, x, top: int = 3) -> list[dict]:
    """Group the positive SHAP contributions by risk pattern (error spike, resource saturation, ...)."""
    acc: dict[str, dict] = {}
    for k, n in enumerate(names):
        c = float(contrib[k])
        if c <= 0:
            continue
        pat = "drift" if n.startswith(("sem_pc", "err_pc")) else pattern_of(n)
        if pat is None:
            continue
        a = acc.setdefault(pat, {"pattern": pat, "name": PATTERNS[pat], "contribution": 0.0, "top": None, "_c": 0.0})
        a["contribution"] += c
        if c > a["_c"] and not n.startswith(("sem_pc", "err_pc")):
            a["_c"] = c
            sh, vt = short_feature(n, float(x[k]))
            a["top"] = f"{sh}: {vt}"
    tot = sum(a["contribution"] for a in acc.values()) or 1.0
    out = sorted(acc.values(), key=lambda a: -a["contribution"])[:top]
    for a in out:
        a.pop("_c")
        a["share"] = round(a["contribution"] / tot, 3)
        a["contribution"] = round(a["contribution"], 4)
        if a["top"] is None:
            a["top"] = "what the messages say (embedding summary)"
    return out


@lru_cache(maxsize=16)
def tier_stats(system: str, H: int) -> dict:
    """How often each tier was followed by an incident within H, over the whole out-of-sample replay (test folds)."""
    df, _ = replay(system, H)
    base = float(df["y"].mean())
    out = {"base_rate": round(base, 4), "samples": df.height, "tiers": {}}
    for r in df.group_by("tier").agg(pl.len().alias("n"), pl.col("y").mean().alias("hit")).iter_rows(named=True):
        out["tiers"][r["tier"]] = {"n": int(r["n"]), "hit_rate": round(float(r["hit"]), 4),
                                   "lift": round(float(r["hit"]) / base, 2) if base else None}
    return out


def confidence_of(system: str, H: int, tier: str) -> dict:
    ts = tier_stats(system, H)
    t = ts["tiers"].get(tier)
    if not t:
        return {"kind": "forecast", "level": "Not measured", "text": "no past forecasts at this tier"}
    lvl = "Strong" if t["lift"] and t["lift"] >= 2 else "Moderate" if t["lift"] and t["lift"] >= 1.3 else "Weak"
    return {"kind": "forecast", "level": lvl, "hit_rate": t["hit_rate"], "base_rate": ts["base_rate"], "n": t["n"],
            "lift": t["lift"],
            "text": (f"{t['hit_rate']:.0%} of {t['n']:,} past {tier} forecasts were followed by an incident within "
                     f"{H} min (all samples: {ts['base_rate']:.0%})")}


def risk_at(system: str, H: int, t: int) -> dict:
    """Forecast and its explanation at time t, from the same fold model, calibrator and thresholds as the replay."""
    df, meta = replay(system, H)
    e_all = df["e"].to_numpy()
    i = int(np.searchsorted(e_all, t, "right") - 1)
    if i < 0 or t - int(e_all[i]) >= 2 * BIN:
        prev = None if i < 0 else int(e_all[i])
        return {"available": False, "system": system, "horizon_min": H, "at": t, "previous_sample": prev,
                "reason": ("outside the evaluated replay window" if t < meta["window"][0] or t >= meta["window"][1] else
                           "no eligible forecast sample here (no logs in the last hour, or an incident already ongoing)")}
    row = df.row(i, named=True)
    art = fold_art(system, H, int(row["fold"]))
    d = sysdata(system)
    from lp2.data import matrix
    j = int(np.searchsorted(d.col("e"), row["e"]))
    X, names = matrix(d, art["fs"], np.array([j]), art["pca"])
    raw = float(art["est"].predict(X)[0])
    contrib = np.mean([est.booster_.predict(X, pred_contrib=True)[0] for est in art["est"].ests], axis=0)
    bias, contrib = float(contrib[-1]), contrib[:-1]
    prob = float(calibrate(art, raw)[0])
    ev = evidence(system, int(row["e"]))
    drivers = _signed_drivers(names, contrib, X[0])
    patterns = risk_patterns(names, contrib, X[0])
    cats, seen, recs = [r["category"] for r in ev], set(), []
    cats += [r["category"] for r in drivers if r["category"] and r["contribution"] > 0]
    for c in cats:
        if c in ACTIONS and c not in seen and c != "info_other":
            seen.add(c)
            recs.append({"category": c, "action": ACTIONS[c][0], "checks": ACTIONS[c][1],
                         "next_action": NEXT_ACTION.get(c)})
    f = next(x for x in meta["folds"] if x["fold"] == row["fold"])
    tier = tier_of(art, raw)
    return {"available": True, "system": system, "horizon_min": H, "at": int(row["e"]),
            "model": {"id": f"{MODEL} rolling fold {row['fold'] + 1} of {len(meta['folds'])}", "name": "LightGBM, universal + semantic features",
                      "fold": int(row["fold"]), "trained_on": f["train"], "validated_on": f["val"], "serves": f["test"]},
            "probability": round(prob, 4), "raw_score": round(raw, 6), "tier": tier,
            "confidence": confidence_of(system, H, tier), "patterns": patterns,
            "alarm": bool(raw >= art["thr"][1.0]),
            "thresholds": {"high_prob": f["thr_prob"]["0.5"], "medium_prob": f["thr_prob"]["2.0"], "alarm_prob": f["thr_prob"]["1.0"],
                           "high_raw": f["thr_raw"]["0.5"], "medium_raw": f["thr_raw"]["2.0"]},
            "consistency": {"replay_raw": round(float(row["raw"]), 6), "recomputed_raw": round(raw, 6),
                            "match": bool(abs(raw - float(row["raw"])) < 1e-6),
                            "replay_tier": row["tier"], "tier_match": row["tier"] == tier_of(art, raw)},
            "shap": {"base_value": round(bias, 4), "units": "contribution to the model's raw score (log-odds, before calibration)",
                     "drivers": drivers},
            "evidence": ev, "recommendations": recs[:3],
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


def typical_duration(system: str, category: str, asof: int | None) -> dict | None:
    """Median and 75th-percentile duration of past runs of this category that ended before asof."""
    rs = _run_stats(system).get(category)
    if rs is None:
        return None
    end, dur = rs
    n = int(np.searchsorted(end, asof, "left")) if asof is not None else end.size
    if n < 20:
        return None
    d = dur[:n] / 60
    return {"median_min": round(float(np.median(d)), 1), "p75_min": round(float(np.percentile(d, 75)), 1), "runs": n,
            "text": (f"half of {n:,} past {SHORT_CAT.get(category, category).lower()} runs on one "
                     f"{ENTITY_KIND[system]} stopped within {_dur(float(np.median(d)))}, three quarters within "
                     f"{_dur(float(np.percentile(d, 75)))}")}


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


def impact_of(system: str, nodes: int, severity: int) -> str:
    if (severity >= 3 and nodes >= 10) or nodes >= 100:
        return "High"
    if nodes >= 5 or severity >= 3:
        return "Medium"
    return "Low"


def actions(system: str, H: int, asof: int, lo: int | None = None) -> dict:
    """Recommended checks at asof: forecast-linked categories plus error groups observed recently (last 2 h,
    or inside [lo, asof] when a region is given)."""
    r = risk_at(system, H, asof)
    kind = ENTITY_KIND[system]
    rows: dict[str, dict] = {}
    if r["available"]:
        top_ev = {e["category"]: e for e in r["evidence"]}
        for rec in r["recommendations"]:
            c = rec["category"]
            ev = top_ev.get(c)
            drv = [d for d in r["shap"]["drivers"] if d["category"] == c and d["contribution"] > 0]
            reason = [f"Forecast {r['tier']} ({r['probability']:.2f}) for a new incident within {H} min"]
            if ev:
                reason.append(f"'{ev['template'][:70]}' at {ev['ratio']}x its usual rate")
            if drv:
                reason.append(f"model driver: {drv[0]['short']} {drv[0]['value_text']}")
            rows[c] = {"category": c, "title": SHORT_CAT.get(c, c), "priority": r["tier"], "sources": ["forecast"],
                       "action": rec["action"], "next_action": NEXT_ACTION.get(c), "checks": rec["checks"],
                       "reason": reason, "groups": [], "entities": [], "entity_count": 0, "max_severity": 0,
                       "evidence": [ev] if ev else [], "forecast_at": r["at"],
                       "patterns": [p["name"] for p in r["patterns"]],
                       "confidence": r["confidence"]}
    wlo = lo if lo is not None and lo < asof else asof - 6 * 3600
    W = group_list(system, wlo, asof, asof, limit=200)
    recent = [g for g in W["shown"] if g["max_severity"] >= 2 and (lo is not None or g["end"] >= asof - 2 * 3600)]
    for g in sorted(recent, key=lambda g: (-g["max_severity"], -g["lines"])):
        c = g["dominant_category"]
        if c not in ACTIONS or c == "info_other":
            continue
        row = rows.setdefault(c, {"category": c, "title": SHORT_CAT.get(c, c), "priority": "Observed", "sources": [],
                                  "action": ACTIONS[c][0], "next_action": NEXT_ACTION.get(c), "checks": ACTIONS[c][1],
                                  "reason": [], "groups": [], "entities": [], "entity_count": 0, "max_severity": 0,
                                  "evidence": [], "patterns": [], "confidence": None})
        if "observed" not in row["sources"]:
            row["sources"].append("observed")
        row["max_severity"] = max(row["max_severity"], g["max_severity"])
        if len(row["groups"]) < 5:
            row["groups"].append({"key": g["key"], "start": g["start"], "end": g["end"], "lines": g["lines"],
                                  "entities": g["entities"], "top_template": g["top_template"], "ongoing": g["ongoing"]})
        if len(row["reason"]) < 4:
            row["reason"].append(f"{g['lines']:,} error-like lines on {g['entities']} {kind}(s) since {_fmt(g['start'])}")
    det = []
    W2 = window(system, wlo, asof, asof)
    S = streams(system)
    for row in rows.values():
        if row["groups"]:
            comps = {g["comp"] for g in W2["groups"] if g["key"] in {x["key"] for x in row["groups"]}}
            sel = np.isin(W2["comp"], list(comps))
            ent = S.entity[W2["ids"][sel]]
            u, cnt = np.unique(ent.astype(str), return_counts=True)
            row["entities"] = [x for x, _ in sorted(zip(u.tolist(), cnt.tolist()), key=lambda t: -t[1])][:12]
            row["entity_count"] = int(u.size)
        lines = sum(g["lines"] for g in row["groups"])
        if row["confidence"] is None:
            row["confidence"] = {"kind": "observed", "level": "Observed",
                                 "text": f"happening now: {lines:,} error-like lines on {row['entity_count']} {kind}(s) "
                                         f"in the last 2 hours"}
        row["impact"] = {"level": impact_of(system, row["entity_count"], row["max_severity"]) if row["groups"] else "Not yet observed",
                         "scope": row["entity_count"], "severity": row["max_severity"],
                         "rule": IMPACT_RULE.format(kind=kind),
                         "expected_recovery": typical_duration(system, row["category"], asof)}
        row["suspected_issue"] = CAT_NAMES.get(row["category"], row["category"])
        det.append(row)
    det.sort(key=lambda x: (TIER_RANK.get(x["priority"], 9), -sum(g["lines"] for g in x["groups"])))
    return {"system": system, "asof": asof, "horizon_min": H,
            "forecast": {k: r.get(k) for k in ("available", "tier", "probability", "at")}, "rows": det,
            "note": "priority = forecast tier when the forecast's evidence or drivers point to the category; "
                    "'Observed' = error-like groups active in the last 2 hours with no forecast link. Suggestions "
                    "for an operator; nothing is changed automatically."}


def risk_brief(system: str, t: int) -> dict:
    """Forecast at every horizon at once (time-to-incident view) with the top risk pattern of each."""
    rows = []
    for H in available_horizons(system):
        r = risk_at(system, H, t)
        if not r["available"]:
            rows.append({"horizon_min": H, "available": False, "reason": r["reason"]})
            continue
        pos = [d for d in r["shap"]["drivers"] if d["contribution"] > 0]
        rows.append({"horizon_min": H, "available": True, "at": r["at"], "tier": r["tier"], "probability": r["probability"],
                     "alarm": r["alarm"], "pattern": r["patterns"][0]["name"] if r["patterns"] else None,
                     "top_driver": f"{pos[0]['short']}: {pos[0]['value_text']}" if pos else None,
                     "confidence": r["confidence"]})
    ok = [x for x in rows if x["available"]]
    first = next((x for x in ok if x["tier"] == "High"), None) or next((x for x in ok if x["tier"] == "Medium"), None)
    tti = ({"tier": first["tier"], "within_min": first["horizon_min"],
            "text": f"{first['tier']} risk of a new incident within {_dur(first['horizon_min'])}"} if first else
           {"tier": "Low", "within_min": None, "text": "no horizon above its Medium threshold"} if ok else None)
    return {"system": system, "t": t, "horizons": rows, "time_to_incident": tti,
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
