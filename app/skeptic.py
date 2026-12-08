"""Skeptic: checks every anomaly region a detector flags before the dashboard shows it ("are you sure?").

The logic is ported from the BSGWin Skeptic (src/day1/skeptic_agent.py): the same four checks and the same verdict
rule, applied here to the detector regions of `store.anomalies` (runs of 5-minute bins above a detector's threshold).

    persistence   passes when the region covers at least 2 five-minute bins
    agreement     passes when a second detector (D0; D2 when the region's own detector is D0) flags a bin inside it
    daily rhythm  passes when the peak bin's line count or error-like line count is at or above the 95th percentile
                  for that hour of day, computed over training-period bins only
    noise         FAILS when one message type makes up 50% or more of the region's lines, that type is not
                  error-like, and under 5% of the region's lines are error-like

Verdict: noise fails -> rejected. Otherwise 3 passes -> confirmed, 2 -> downgraded, fewer -> rejected.

Honesty: every check reads only bins that ended at or before the replay time `asof` (`Tables.until` cuts every table
there first), the rhythm percentiles use training-period bins only (period from the detector metadata), and no
label is read. Labels are read in one place only, `report`, which scores the Skeptic on the test period:

    python -m app.skeptic report bgl                    # writes reports/day1_skeptic_<system>.json
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lp2 import common as C  # noqa: E402

BIN = C.BIN_S

# Every threshold the Skeptic uses. Values follow the Build 0 brief and the BSGWin config (config.yaml: skeptic).
CONFIG = {
    "persistence_min_bins": 2,              # a region must cover at least this many 5-minute bins
    "agreement_detector": "D0_error_ratio",  # the second opinion ...
    "agreement_fallback": "D2_iforest_stat",  # ... and the one asked when the region's own detector is D0
    "rhythm_percentile": 95,                # the peak must reach this percentile of its hour of day, over the
                                            # training bins that have log lines (the detectors' own training bins)
    "rhythm_min_history": 12,               # fewer training bins at that hour: compare with all training bins
    "noise_top_share": 0.50,                # one message type making up this share of the region's lines ...
    "noise_error_share": 0.05,              # ... with under this share of error-like lines is routine noise
    "error_lexsev": 2,                      # error-like = lexical severity 2+ (error, fatal), as on the Home plot
}
RUN_GAP = 2   # store._runs: flagged bins with gaps of up to 2 bins form one region (the store's rule, not a threshold)
VERDICTS = ("confirmed", "downgraded", "rejected")
RULE = ("noise fails -> rejected; otherwise persistence + agreement + daily rhythm: "
        "3 passes -> confirmed, 2 -> downgraded, fewer -> rejected")


# ------------------------------------------------------------------ inputs
@dataclass(frozen=True)
class Tables:
    """What the checks read, as arrays sorted by 5-minute bin index (bin = epoch seconds // 300). No labels."""
    det_bin: np.ndarray      # bins of the detector score table
    scores: dict             # detector id -> score per det_bin
    thresholds: dict         # detector id -> flag threshold (label-free: 95th percentile of its training scores)
    train: tuple             # training period [start, end) in epoch seconds, from the detector metadata
    act_bin: np.ndarray      # bins with log lines ...
    act_total: np.ndarray    # ... their line count ...
    act_err: np.ndarray      # ... and error-like line count
    tpl_bin: np.ndarray      # (bin, message type, lines) rows, sorted by bin
    tpl_id: np.ndarray
    tpl_n: np.ndarray
    tpl_keys: np.ndarray     # message type ids (hashes), sorted ...
    tpl_sev: np.ndarray      # ... and their lexical severity (from the message text, not from counts)
    tpl_text: dict           # message type id -> template text (for the notes)
    cut: int | None = None   # first bin NOT visible (asof // 300); None = retrospective view

    def until(self, cut: int | None) -> "Tables":
        """The same tables with every bin at or after `cut` removed: bins that had not ended at the replay time."""
        if cut is None:
            return self
        cut = int(cut) if self.cut is None else min(int(cut), self.cut)
        d = int(np.searchsorted(self.det_bin, cut, "left"))
        a = int(np.searchsorted(self.act_bin, cut, "left"))
        t = int(np.searchsorted(self.tpl_bin, cut, "left"))
        return replace(self, det_bin=self.det_bin[:d], scores={k: v[:d] for k, v in self.scores.items()},
                       act_bin=self.act_bin[:a], act_total=self.act_total[:a], act_err=self.act_err[:a],
                       tpl_bin=self.tpl_bin[:t], tpl_id=self.tpl_id[:t], tpl_n=self.tpl_n[:t], cut=cut)


@lru_cache(maxsize=2)
def tables(system: str) -> Tables:
    """Load the Skeptic's inputs for one system from the dashboard's own tables (no label column is read)."""
    from app import store
    df, meta = store._detect(system)
    dets = [k for k in store.DETECTOR_NAMES if k in df.columns]
    act = store.activity_df(system).select("bin", "total", "err").sort("bin")
    tb = store.tpl_bins(system)
    T = store.templates(system)
    keys = np.array(sorted(T), dtype=tb["tpl"].to_numpy().dtype)
    sev = np.array([int(T[int(k)]["lexsev"] or 0) for k in keys], np.int8)
    return Tables(det_bin=df["bin"].to_numpy(), scores={k: df[k].to_numpy() for k in dets},
                  thresholds={k: float(meta["detectors"][k]["threshold"]) for k in dets},
                  train=(int(meta["train"][0]), int(meta["train"][1])),
                  act_bin=act["bin"].to_numpy(), act_total=act["total"].to_numpy(), act_err=act["err"].to_numpy(),
                  tpl_bin=tb["bin"].to_numpy(), tpl_id=tb["tpl"].to_numpy(), tpl_n=tb["n"].to_numpy(),
                  tpl_keys=keys, tpl_sev=sev, tpl_text={k: r["template"] for k, r in T.items()})


# ------------------------------------------------------------------ the four checks
def _n(x) -> str:
    return f"{int(round(float(x))):,}"


def _hhmm(t: int) -> str:
    return f"{t // 3600 % 24:02d}:{t // 60 % 60:02d}"


def rhythm_thresholds(T: Tables, cfg: dict = CONFIG) -> dict:
    """Per hour of day (UTC): the percentile of lines and of error-like lines over the training-period bins in T.

    T is already cut at the replay time, so a replay inside the training period sees only the training bins before
    it. An hour with fewer than `rhythm_min_history` such bins falls back to all training bins (any hour)."""
    t0, t1 = T.train
    m = (T.act_bin >= t0 // BIN) & (T.act_bin < t1 // BIN)
    b, tot, err = T.act_bin[m], T.act_total[m], T.act_err[m]
    hours = (b * BIN // 3600) % 24
    q = cfg["rhythm_percentile"]
    every = None
    if b.size:
        every = {"lines": float(np.percentile(tot, q)), "err": float(np.percentile(err, q)), "n": int(b.size),
                 "scope": "all hours of the training period (little training history at this hour)"}
    out = {}
    for h in range(24):
        k = hours == h
        if k.sum() >= cfg["rhythm_min_history"]:
            out[h] = {"lines": float(np.percentile(tot[k], q)), "err": float(np.percentile(err[k], q)),
                      "n": int(k.sum()), "scope": f"{h:02d}:00-{h:02d}:59 in the training period"}
        else:
            out[h] = every
    return out


def _span(T: Tables, r: dict) -> tuple[int, int]:
    """The region's bins [lo, hi), never past the replay cut."""
    lo, hi = int(r["start"]) // BIN, int(r["end"]) // BIN
    if T.cut is not None:
        hi = min(hi, T.cut)
    return lo, max(hi, lo)


def check_persistence(T: Tables, r: dict, cfg: dict = CONFIG) -> tuple[bool, str]:
    lo, hi = _span(T, r)
    n = hi - lo
    ok = n >= cfg["persistence_min_bins"]
    return ok, (f"{'Passed' if ok else 'Failed'}: the anomaly covers {n} five-minute bin{'s' if n != 1 else ''} "
                f"({n * 5} min); at least {cfg['persistence_min_bins']} are needed.")


def check_agreement(T: Tables, r: dict, model: str, names: dict, cfg: dict = CONFIG) -> tuple[bool, str]:
    other = cfg["agreement_detector"] if model != cfg["agreement_detector"] else cfg["agreement_fallback"]
    name = names.get(other, other)
    if other not in T.scores:
        return False, f"Failed: the second detector ({name}) has no scores here."
    lo, hi = _span(T, r)
    i, j = np.searchsorted(T.det_bin, lo, "left"), np.searchsorted(T.det_bin, hi, "left")
    hits = int((T.scores[other][i:j] >= T.thresholds[other]).sum())
    if hits:
        return True, f"Passed: {name} also flags {hits} of the region's {hi - lo} bins."
    return False, f"Failed: {name} flags none of the region's {hi - lo} bins."


def check_rhythm(T: Tables, r: dict, rhythm: dict, cfg: dict = CONFIG) -> tuple[bool, str]:
    pb = int(r["peak_t"]) // BIN
    if T.cut is not None and pb >= T.cut:
        return False, "Failed: the peak bin had not ended at the replay time."
    i = int(np.searchsorted(T.act_bin, pb, "left"))
    seen = i < T.act_bin.size and int(T.act_bin[i]) == pb
    tot, err = (int(T.act_total[i]), int(T.act_err[i])) if seen else (0, 0)
    h = int(pb * BIN // 3600 % 24)
    th = rhythm.get(h)
    if th is None:
        return False, "Failed: no training-period bins before the replay time to compare with."
    ok = (tot > 0 and tot >= th["lines"]) or (err > 0 and err >= th["err"])   # an empty count is never unusual
    return ok, (f"{'Passed' if ok else 'Failed'}: the peak bin ({_hhmm(pb * BIN)} UTC) had {_n(tot)} lines and "
                f"{_n(err)} error-like lines; the {cfg['rhythm_percentile']}th percentiles for {th['scope']} are {_n(th['lines'])} and "
                f"{_n(th['err'])}.")


def severity(T: Tables, ids: np.ndarray) -> np.ndarray:
    """Lexical severity of each message type id (0 for an id missing from the catalogue)."""
    if T.tpl_keys.size == 0:
        return np.zeros(ids.shape, np.int8)
    i = np.clip(np.searchsorted(T.tpl_keys, ids), 0, T.tpl_keys.size - 1)
    return np.where(T.tpl_keys[i] == ids, T.tpl_sev[i], 0)


def check_noise(T: Tables, r: dict, cfg: dict = CONFIG) -> tuple[bool, str, dict]:
    """Returns (passes, note, facts). Passes unless one routine message type floods the region."""
    lo, hi = _span(T, r)
    i, j = np.searchsorted(T.tpl_bin, lo, "left"), np.searchsorted(T.tpl_bin, hi, "left")
    ids, n = T.tpl_id[i:j], T.tpl_n[i:j].astype(np.int64)
    total = int(n.sum())
    if total == 0:
        return True, "Passed: the region has no log lines that could be routine noise.", {"lines": 0}
    u, inv = np.unique(ids, return_inverse=True)
    per = np.bincount(inv, weights=n)
    k = int(np.argmax(per))
    top, share = int(u[k]), float(per[k] / total)
    err_share = float(n[severity(T, ids) >= cfg["error_lexsev"]].sum() / total)
    top_err = bool(severity(T, u[k:k + 1])[0] >= cfg["error_lexsev"])
    noisy = share >= cfg["noise_top_share"] and not top_err and err_share < cfg["noise_error_share"]
    facts = {"lines": total, "top_tpl": top, "top_share": round(share, 4), "top_error_like": top_err,
             "error_share": round(err_share, 4)}
    text = str(T.tpl_text.get(top) or f"type {top}")
    text = text if len(text) <= 70 else text[:67] + "..."
    if noisy:
        return False, (f"Failed: one routine message type (\"{text}\") makes up {share:.0%} of the region's "
                       f"{_n(total)} lines, and only {err_share:.1%} of the lines are error-like."), facts
    return True, (f"Passed: the most common message type makes up {share:.0%} of the region's {_n(total)} lines "
                  f"({'error-like' if top_err else 'not error-like'}), and {err_share:.1%} of the lines are "
                  f"error-like."), facts


def verdict_of(checks: dict) -> str:
    """The documented rule: noise fails -> rejected; else 3 passes -> confirmed, 2 -> downgraded, fewer -> rejected."""
    if not checks["noise"]:
        return "rejected"
    passes = int(checks["persistence"]) + int(checks["agreement"]) + int(checks["daily_rhythm"])
    return "confirmed" if passes == 3 else "downgraded" if passes == 2 else "rejected"


def check_region(T: Tables, r: dict, model: str, rhythm: dict, names: dict, cfg: dict = CONFIG) -> dict:
    p_ok, p_note = check_persistence(T, r, cfg)
    a_ok, a_note = check_agreement(T, r, model, names, cfg)
    d_ok, d_note = check_rhythm(T, r, rhythm, cfg)
    n_ok, n_note, facts = check_noise(T, r, cfg)
    checks = {"persistence": p_ok, "agreement": a_ok, "daily_rhythm": d_ok, "noise": n_ok}
    return {"verdict": verdict_of(checks), "checks": checks,
            "notes": [f"Persistence. {p_note}", f"Agreement. {a_note}", f"Daily rhythm. {d_note}",
                      f"Noise. {n_note}"], "noise_facts": facts}


def whole_run(T: Tables, r: dict, fb: np.ndarray, flag: np.ndarray, score: np.ndarray) -> dict:
    """The whole anomaly a region belongs to: its full run of flagged bins, as far as the replay cut allows.

    The dashboard clips regions at the edges of the view, so without this the same anomaly could get a different
    verdict when the chart is panned. `fb` are the bins the model flags (already cut at the replay time), `flag`
    their positions in T.det_bin, `score` the model's scores. Runs follow the store's rule (RUN_GAP)."""
    lo, hi = _span(T, r)
    i, j = int(np.searchsorted(fb, lo, "left")), int(np.searchsorted(fb, hi, "left")) - 1
    if j < i:                                        # no flagged bin inside: judge the region as given
        return r
    while i > 0 and fb[i] - fb[i - 1] <= RUN_GAP + 1:
        i -= 1
    while j + 1 < fb.size and fb[j + 1] - fb[j] <= RUN_GAP + 1:
        j += 1
    k = flag[i:j + 1]
    pk = int(k[np.argmax(score[k])])
    return {**r, "start": int(fb[i]) * BIN, "end": int(fb[j]) * BIN + BIN, "peak_t": int(T.det_bin[pk]) * BIN}


# ------------------------------------------------------------------ entry point used by the API
def review(system: str, result: dict, asof: int | None, T: Tables | None = None, names: dict | None = None,
           cfg: dict = CONFIG) -> dict:
    """Add `verdict`, `skeptic_notes`, `skeptic_checks` and `skeptic_span` (the whole anomaly that was judged) to
    every detector region of a `store.anomalies` result.

    Forecast alarms and correlated groups are returned unchanged (the Skeptic checks detector flags only)."""
    if result.get("kind") != "detector":
        return result
    if names is None:
        from app.store import DETECTOR_NAMES as names
    T = (T if T is not None else tables(system)).until(None if asof is None else int(asof) // BIN)
    rhythm = rhythm_thresholds(T, cfg)
    model = result["model"]
    score = T.scores.get(model)
    flag = np.flatnonzero(score >= T.thresholds[model]) if score is not None else np.zeros(0, np.int64)
    fb = T.det_bin[flag]
    for r in result["regions"]:
        w = whole_run(T, r, fb, flag, score) if score is not None else r
        out = check_region(T, w, model, rhythm, names, cfg)
        r["verdict"], r["skeptic_notes"], r["skeptic_checks"] = out["verdict"], out["notes"], out["checks"]
        r["skeptic_span"] = [int(w["start"]), int(min(w["end"], T.cut * BIN) if T.cut is not None else w["end"])]
    cnt = Counter(r["verdict"] for r in result["regions"])
    result["skeptic"] = {"counts": {v: cnt.get(v, 0) for v in VERDICTS}, "rule": RULE,
                         "checks": ["persistence", "agreement", "daily rhythm", "noise"]}
    return result


if __name__ == "__main__":
    from app.skeptic_report import main
    sys.exit(main(sys.argv[1:]))
