"""Node risk for BGL: which nodes will raise an alert in the next 24 hours.

    python -m lp2.noderisk          # features, candidate rankers, tiers, model, report and watchlist table (~2 min)

Reads the per-line BGL events and the template table (LP2_DATA) and the period split in reports/features_bgl.json.
Writes the model, the report and the watchlist table listed under Outputs.

The system forecast (features.py, uidata.py) says whether a new incident starts anywhere, and on BGL it is weak.
Past analysis of BGL showed that the signal is local: a node that alerts tends to alert again within a day.
This module ranks nodes.

Sample   One per node per hour t (t on the hour, epoch seconds), for nodes with at least one line in (t - 7 d, t].
         A node is a BGL location with a midplane prefix (Rxx-Mx...). Lines without one (NULL, UNKNOWN_LOCATION,
         '-', a bare rack such as R63) are not nodes and are left out.
Features Only lines at or before t; the label field is never read for them. A line is error-like when its template
         has lexical severity >= 2 or BGL's own level field is FATAL, FAILURE, SEVERE or ERROR.
         err_1h, err_24h, err_7d        the node's error-like lines in the last 1 h / 24 h / 7 days
         err_cats_24h                   distinct categories of those error-like lines in the last 24 h
         hours_since_err                hours since the node's last error-like line (CAP_H when there is none)
         lines_24h                      all of the node's lines in the last 24 h
         mp_err_1h, mp_err_24h, mp_err_7d   error-like lines of the OTHER nodes on the same midplane (Rxx-Mx)
         err_prev_week                  the node's error-like lines in the week before the last 24 h (its usual level)
         err_24h_above_usual            how far the last 24 h is above its usual day (err_prev_week / 7), 0 if not
         new_err_cats_24h               error categories of the last 24 h that the week before did not show
Target   y = 1 when the node has at least one alert (labelled) line in (t, t + 24 h]. Labels are used for training
         and scoring only.
Split    The train / validation / test periods of reports/features_bgl.json. A sample is scored only when its 24 h
         target window ends before the next period starts (for test: before the last line of the data).
Rankers  baseline  error-like lines in the last 24 h.
         logreg    logistic regression on log1p of the features (standardised), fitted on a fixed-seed uniform
                   sample of TRAIN_ROWS training rows, once per feature set in CANDIDATE_FEATURE_SETS.
         On validation only, the candidate with the best precision of the top 10 among those that beat the baseline
         in both precision of the top 10 and average precision is chosen; if none does, the baseline is the
         watchlist. Test is scored afterwards.
Tiers    Two cut-offs on the chosen ranker's score, set on validation as a watch budget: on average HIGH_PER_HOUR
         nodes per hour at or above the High cut-off, MEDIUM_PER_HOUR at or above the Medium cut-off. A tier's
         confidence is its measured hit rate on test (share of its node-hours followed by an alert within 24 h),
         as tier_stats does for the system forecast.
Ties     Nodes with equal scores are ordered by a fixed hash of (node, hour), so the top 10 does not depend on
         file order.

How: DuckDB reduces the per-line parquet files to one row per (node, hour) with counts. A window sum is then a
difference of cumulative sums over those rows (numpy), computed in chunks of hours.

Outputs
    day2/models/noderisk_bgl.pkl             chosen ranker, scaler and coefficients, cut-offs, tier hit rates
    day2/reports/noderisk_bgl.json           candidates on validation, both rankers on validation and test, tiers
    data/day2/ui/bgl_noderisk_top.parquet    top TOP_N nodes per hour from the start of validation on, with score,
                                             tier, measured hit rate and the two largest reasons (no label column)
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np

from . import common
from .semantic import NAMES as CATEGORIES

SYSTEM = "bgl"
HOUR = 3600
WEEK_H = 168                         # the longest look-back of a feature, and of "has a line": 7 days
DAY_H = 24
HORIZON_H = 24                       # the question: an alert within the next 24 hours
PREV_WEEK_H = 7 * 24                 # the node's usual level: the week before the last 24 h
CAP_H = 720.0                        # hours_since_err when the node has had no error-like line (and the cap): 30 days
NODE_RE = r"^R[0-9A-Z]{2}-M[0-9]"     # a node name starts with its midplane, e.g. R02-M1 of R02-M1-N0-C:J12-U11
MP_RE = r"^(R[0-9A-Z]{2}-M[0-9])"     # the midplane part of a node name
ERROR_LEVELS = ("FATAL", "FAILURE", "SEVERE", "ERROR")   # BGL's own level field; such a line is error-like even
                                                        # when its words are not ("KERNEL FATAL data storage interrupt")
LEVEL_RE = r"^[A-Z_]+ ([A-Z]+)\b"                      # BGL templates start with "<COMPONENT> <LEVEL> ..."
FEATURES = ["err_1h", "err_24h", "err_7d", "err_cats_24h", "hours_since_err", "lines_24h",
            "mp_err_1h", "mp_err_24h", "mp_err_7d", "err_prev_week", "err_24h_above_usual", "new_err_cats_24h"]
FEATURE_TEXT = {
    "err_1h": "error-like lines of the node in the last hour",
    "err_24h": "error-like lines of the node in the last 24 h",
    "err_7d": "error-like lines of the node in the last 7 days",
    "err_cats_24h": "distinct categories of the node's error-like lines in the last 24 h",
    "hours_since_err": f"hours since the node's last error-like line (capped at {CAP_H:.0f})",
    "lines_24h": "all lines of the node in the last 24 h",
    "mp_err_1h": "error-like lines of the other nodes on the same midplane in the last hour",
    "mp_err_24h": "error-like lines of the other nodes on the same midplane in the last 24 h",
    "mp_err_7d": "error-like lines of the other nodes on the same midplane in the last 7 days",
    "err_prev_week": "the node's error-like lines in the week before the last 24 h (its usual level)",
    "err_24h_above_usual": "error-like lines in the last 24 h above the node's usual day (week before / 7), 0 if not above",
    "new_err_cats_24h": "error categories in the last 24 h that the node did not show in the week before",
}
REASON_TEXT = {
    "err_1h": "{v:,.0f} error-like lines in the last hour",
    "err_24h": "{v:,.0f} error-like lines in the last 24 h",
    "err_7d": "{v:,.0f} error-like lines in the last 7 days",
    "err_cats_24h": "error categories in the last 24 h: {v:,.0f}",
    "hours_since_err": "last error-like line {v:,.0f} h ago",
    "lines_24h": "{v:,.0f} lines in the last 24 h",
    "mp_err_1h": "{v:,.0f} error-like lines on other nodes of its midplane in the last hour",
    "mp_err_24h": "{v:,.0f} error-like lines on other nodes of its midplane in the last 24 h",
    "mp_err_7d": "{v:,.0f} error-like lines on other nodes of its midplane in the last 7 days",
    "err_prev_week": "{v:,.0f} error-like lines in the week before",
    "err_24h_above_usual": "{v:,.0f} more error-like lines in the last 24 h than on its usual day",
    "new_err_cats_24h": "error categories not seen in the week before: {v:,.0f}",
}
TOP_K = 10                           # precision / recall of the top 10 nodes per hour: a list one person can check
TOP_N = 20                           # rows per hour in the precomputed watchlist table (the route shows up to 20)
HIGH_PER_HOUR = 5                    # watch budget on validation: on average 5 nodes per hour at or above High
MEDIUM_PER_HOUR = 20                 # and 20 at or above Medium
TIERS = ("High", "Medium", "Low")
TRAIN_ROWS = 3_000_000               # a uniform sample of the ~55 M training node-hours: ample for 12 coefficients
CHUNK_H = 96                         # hours scored at a time after training, to bound memory
SEED = 0
UI = common.OUT / "ui"
MODEL_PATH = common.MODELS / f"noderisk_{SYSTEM}.pkl"
REPORT_PATH = common.REPORTS / f"noderisk_{SYSTEM}.json"
TABLE_PATH = UI / f"{SYSTEM}_noderisk_top.parquet"


# ------------------------------------------------------------------ per (node, hour) counts
def node_hour_sql(events: str, templates: str) -> str:
    """One row per (node, hour bucket k). A line at ts falls in bucket k = ceil(ts / 3600), i.e. (3600(k-1), 3600k],
    so the features of the sample at t = 3600k use buckets <= k: lines at or before t.
    `alert` counts labelled lines; it is used for the target only and never for a feature."""
    category_case = " ".join(f"WHEN '{c}' THEN {i}" for i, c in enumerate(CATEGORIES))
    levels = ", ".join(f"'{x}'" for x in ERROR_LEVELS)
    return f"""
        WITH t AS (SELECT tpl, CASE WHEN lexsev >= 2 OR regexp_extract(template, '{LEVEL_RE}', 1) IN ({levels})
                                    THEN 2 ELSE lexsev END AS lexsev,
                          CASE category {category_case} ELSE -1 END AS ci FROM {templates}),
             e AS (SELECT ev.node, (ev.ts + {HOUR - 1}) // {HOUR} AS k, ev.ts, ev.label, t.lexsev, t.ci
                   FROM {events} ev JOIN t USING (tpl) WHERE regexp_matches(ev.node, '{NODE_RE}'))
        SELECT node, regexp_extract(node, '{MP_RE}', 1) AS mp, k::BIGINT AS k, count(*)::BIGINT AS n,
               count(*) FILTER (WHERE lexsev >= 2)::BIGINT AS err,
               coalesce(max(ts) FILTER (WHERE lexsev >= 2), -1)::BIGINT AS last_err_ts,
               coalesce(bit_or(CASE WHEN lexsev >= 2 AND ci >= 0 THEN (1::BIGINT << ci) END), 0)::BIGINT AS catmask,
               max(ts)::BIGINT AS last_ts,
               count(label)::BIGINT AS alert
        FROM e GROUP BY node, k"""


def cumulative(values: np.ndarray) -> np.ndarray:
    """Cumulative sum along rows with a leading zero row, so the sum of rows [lo, hi) is out[hi] - out[lo]."""
    zero_row = np.zeros((1,) + values.shape[1:], np.int64)
    return np.concatenate([zero_row, np.cumsum(values, axis=0, dtype=np.int64)])


class NodeHours:
    """Sparse (node, hour) rows sorted by node then hour, with cumulative sums for window queries.

    A row is addressed by the key node * span + (hour - hour_origin); span leaves room for every look-back and
    look-ahead, so the rows of one node in an hour range are one contiguous slice found by binary search."""

    def __init__(self, rows: dict):
        node_names, node_of_row = np.unique(np.asarray(rows["node"], dtype=object).astype(str), return_inverse=True)
        midplane_names, midplane_of_row = np.unique(np.asarray(rows["mp"], dtype=object).astype(str),
                                                    return_inverse=True)
        hour = np.asarray(rows["k"], np.int64)
        order = np.lexsort((hour, node_of_row))
        node_of_row, hour, midplane_of_row = node_of_row[order], hour[order], midplane_of_row[order]
        self.nodes, self.midplanes = node_names, midplane_names
        self.midplane_of_node = np.zeros(node_names.size, np.int64)
        self.midplane_of_node[node_of_row] = midplane_of_row
        self.node_of_row, self.hour_of_row = node_of_row.astype(np.int64), hour
        self.hour_origin = int(hour.min()) - WEEK_H - 2
        self.span = int(hour.max()) - self.hour_origin + WEEK_H + HORIZON_H + 4
        self.key = self.node_of_row * self.span + (hour - self.hour_origin)

        errors = np.asarray(rows["err"], np.int64)[order]
        alerts = np.asarray(rows["alert"], np.int64)[order]
        category_mask = np.asarray(rows["catmask"], np.int64)[order]
        self.cum_errors = cumulative(errors)
        self.cum_lines = cumulative(np.asarray(rows["n"], np.int64)[order])
        self.cum_alerts = cumulative(alerts)
        category_bits = ((category_mask[:, None] >> np.arange(len(CATEGORIES))[None, :]) & 1).astype(np.int8)
        self.cum_categories = cumulative(category_bits).astype(np.int32)
        self.last_err_ts = self._last_error_ts(errors, np.asarray(rows["last_err_ts"], np.int64)[order])
        self.next_hour = self._next_hour_of_same_node()
        self._midplane_sums(midplane_of_row, errors)
        self.alert_rows = (self.node_of_row[alerts > 0], hour[alerts > 0])
        self.last_ts = int(np.asarray(rows["last_ts"], np.int64).max())

    def _last_error_ts(self, errors: np.ndarray, last_err_ts_in_row: np.ndarray) -> np.ndarray:
        """Last error-like timestamp at or before each row, within the same node (-1: none yet)."""
        last_error_row = np.maximum.accumulate(np.where(errors > 0, np.arange(errors.size), -1))
        safe_row = np.maximum(last_error_row, 0)
        same_node = (last_error_row >= 0) & (self.node_of_row[safe_row] == self.node_of_row)
        return np.where(same_node, last_err_ts_in_row[safe_row], -1)

    def _next_hour_of_same_node(self) -> np.ndarray:
        """Hour of the node's next row ("never" after its last row)."""
        following = np.r_[self.hour_of_row[1:], np.iinfo(np.int64).max]
        same_node_follows = np.r_[self.node_of_row[1:] == self.node_of_row[:-1], False]
        return np.where(same_node_follows, following, np.iinfo(np.int64).max // 4)

    def _midplane_sums(self, midplane_of_row: np.ndarray, errors: np.ndarray) -> None:
        """Error-like lines per (midplane, hour), addressed like the node rows, with their cumulative sums."""
        midplane_key_of_row = midplane_of_row.astype(np.int64) * self.span + (self.hour_of_row - self.hour_origin)
        self.midplane_key, row_to_key = np.unique(midplane_key_of_row, return_inverse=True)
        self.cum_midplane_errors = cumulative(np.bincount(row_to_key, weights=errors).astype(np.int64))

    @classmethod
    def from_duckdb(cls, con, events: str, templates: str) -> "NodeHours":
        """Build from the per-line events and the template table (SQL table expressions)."""
        return cls(con.execute(node_hour_sql(events, templates)).fetchnumpy())

    # -------------------------------------------------------------- samples, features, target
    def samples(self, first_hour: int, end_hour: int) -> tuple[np.ndarray, np.ndarray]:
        """(node id, hour j) of every node with a row in (j - 168, j], for every hour j in [first_hour, end_hour)."""
        start = np.maximum(self.hour_of_row, first_hour)
        stop = np.minimum(np.minimum(self.next_hour, self.hour_of_row + WEEK_H), end_hour)
        covers = stop > start
        hours_per_row = (stop - start)[covers]
        if hours_per_row.size == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        node = np.repeat(self.node_of_row[covers], hours_per_row)
        offset_in_row = np.arange(hours_per_row.sum()) - np.repeat(np.cumsum(hours_per_row) - hours_per_row, hours_per_row)
        hour = np.repeat(start[covers], hours_per_row) + offset_in_row
        return node, hour

    def row_range(self, owner: np.ndarray, first_hour: np.ndarray, last_hour: np.ndarray,
                  key: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Row range [lo, hi) of the owner's rows with first_hour <= hour <= last_hour (owner: node, or midplane
        with key=self.midplane_key)."""
        key = self.key if key is None else key
        base = owner.astype(np.int64) * self.span - self.hour_origin
        lo = np.searchsorted(key, base + np.maximum(first_hour, self.hour_origin), "left")
        hi = np.searchsorted(key, base + last_hour, "right")
        return lo, hi

    def features(self, node: np.ndarray, hour: np.ndarray) -> np.ndarray:
        """Feature matrix (len(node), len(FEATURES)) at t = 3600 * hour: only rows up to that hour (lines at or
        before t)."""
        node, hour = np.asarray(node, np.int64), np.asarray(hour, np.int64)
        lo_1h, hi = self.row_range(node, hour, hour)
        lo_24h, _ = self.row_range(node, hour - DAY_H + 1, hour)
        lo_7d, _ = self.row_range(node, hour - WEEK_H + 1, hour)
        err_1h, err_24h, err_7d = (self.cum_errors[hi] - self.cum_errors[lo] for lo in (lo_1h, lo_24h, lo_7d))
        lines_24h = self.cum_lines[hi] - self.cum_lines[lo_24h]
        categories_24h = (self.cum_categories[hi] - self.cum_categories[lo_24h]) > 0
        own_week = self._own_previous_week(node, hour, err_24h, categories_24h)
        midplane = self._other_nodes_on_midplane(node, hour, {1: err_1h, DAY_H: err_24h, WEEK_H: err_7d})
        columns = [err_1h, err_24h, err_7d, categories_24h.sum(axis=1), self._hours_since_error(node, hour, hi),
                   lines_24h, *midplane, *own_week]
        return np.column_stack(columns).astype(np.float64)

    def _hours_since_error(self, node: np.ndarray, hour: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Hours since the node's last error-like line at or before t, capped at CAP_H (also when there is none)."""
        last_row = np.maximum(hi - 1, 0)
        has_row = (hi > 0) & (self.node_of_row[last_row] == node)
        last_error = np.where(has_row, self.last_err_ts[last_row], -1)
        return np.where(last_error >= 0, (hour * HOUR - last_error) / HOUR, CAP_H).clip(0, CAP_H)

    def _own_previous_week(self, node: np.ndarray, hour: np.ndarray, err_24h: np.ndarray,
                           categories_24h: np.ndarray) -> list[np.ndarray]:
        """err_prev_week, err_24h_above_usual and new_err_cats_24h: the last 24 h against hours
        (hour - 24 - 168, hour - 24], the week before it."""
        lo, hi = self.row_range(node, hour - DAY_H - PREV_WEEK_H + 1, hour - DAY_H)
        err_prev_week = self.cum_errors[hi] - self.cum_errors[lo]
        above_usual = np.maximum(err_24h - err_prev_week / 7.0, 0.0)
        absent_last_week = (self.cum_categories[hi] - self.cum_categories[lo]) == 0
        new_categories = (categories_24h & absent_last_week).sum(axis=1)
        return [err_prev_week, above_usual, new_categories]

    def _other_nodes_on_midplane(self, node: np.ndarray, hour: np.ndarray, own: dict) -> list[np.ndarray]:
        """Error-like lines of the other nodes on the node's midplane in the last 1 h, 24 h and 7 days."""
        midplane = self.midplane_of_node[node]
        _, hi = self.row_range(midplane, hour, hour, self.midplane_key)
        out = []
        for window_h in (1, DAY_H, WEEK_H):
            lo, _ = self.row_range(midplane, hour - window_h + 1, hour, self.midplane_key)
            out.append(self.cum_midplane_errors[hi] - self.cum_midplane_errors[lo] - own[window_h])
        return out

    def target(self, node: np.ndarray, hour: np.ndarray) -> np.ndarray:
        """1 when the node has an alert line in (t, t + 24 h], i.e. in hour buckets hour+1 .. hour+24."""
        hour = np.asarray(hour, np.int64)
        lo, hi = self.row_range(np.asarray(node, np.int64), hour + 1, hour + HORIZON_H)
        return (self.cum_alerts[hi] - self.cum_alerts[lo]) > 0

    def alerting_nodes_per_hour(self) -> np.ndarray:
        """For each hour j (index j - hour_origin): how many nodes have an alert line in (t, t + 24 h], sampled
        or not."""
        alert_node, alert_hour = self.alert_rows
        hours_before = (alert_hour[:, None] - np.arange(1, HORIZON_H + 1)[None, :]).ravel()
        keys = np.unique(np.repeat(alert_node, HORIZON_H) * self.span + (hours_before - self.hour_origin))
        return np.bincount(keys % self.span, minlength=self.span)


# ------------------------------------------------------------------ rankers
CANDIDATE_FEATURE_SETS = {
    # compared on validation; the watchlist uses the set with the best precision of the top 10 there
    "all_12": FEATURES,
    "first_version_9": FEATURES[:9],
    "without_absolute_24h_7d": [f for f in FEATURES if f not in ("err_24h", "err_7d")],
}
BASELINE_FEATURE = "err_24h"


def tie_break(node: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Fixed pseudo-random order of (node, hour), used only to order equal scores."""
    mixed = (node.astype(np.uint64) * np.uint64(2654435761) + hour.astype(np.uint64) * np.uint64(40503)) % np.uint64(2 ** 32)
    return mixed.astype(np.int64)


def baseline_score(X: np.ndarray) -> np.ndarray:
    """The baseline ranker: error-like lines in the last 24 h (X: feature matrix, one row per sample)."""
    return X[:, FEATURES.index(BASELINE_FEATURE)].astype(np.float64)


def _model_columns(model: dict) -> list[int]:
    return [FEATURES.index(f) for f in model["features"]]


def lr_contrib(model: dict, X: np.ndarray) -> np.ndarray:
    """Per-feature contribution to the logit: coefficient x standardised log1p value (0 = training average)."""
    standardised = (np.log1p(X[:, _model_columns(model)]) - model["mu"]) / model["sd"]
    return standardised * model["coef"][None, :]


def lr_logit(model: dict, X: np.ndarray) -> np.ndarray:
    """Logit of the logistic regression for every row of the full feature matrix X."""
    return lr_contrib(model, X).sum(axis=1) + model["intercept"]


def reasons(model: dict, X: np.ndarray, top: int = 2) -> list[list[tuple[str, str]]]:
    """The two largest reasons per row as (feature, text): for logreg the largest positive contributions, for the
    baseline its ranking feature and then the last hour."""
    out = []
    if model["ranker"] == "baseline":
        for i in range(X.shape[0]):
            shown = (BASELINE_FEATURE, "err_1h")[:top]
            out.append([(f, REASON_TEXT[f].format(v=X[i, FEATURES.index(f)])) for f in shown])
        return out
    contributions = lr_contrib(model, X)
    names = model["features"]
    for i in range(X.shape[0]):
        largest = [k for k in np.argsort(-contributions[i]) if contributions[i, k] > 0][:top]
        out.append([(names[k], REASON_TEXT[names[k]].format(v=X[i, FEATURES.index(names[k])])) for k in largest])
    return out


def tier_of(model: dict, raw_scores: np.ndarray) -> np.ndarray:
    """High / Medium / Low from the model's two cut-offs (raw score units: logit for logreg, count for baseline)."""
    cut = model["thresholds"]
    return np.where(raw_scores >= cut["High"], "High", np.where(raw_scores >= cut["Medium"], "Medium", "Low"))


def to_probability(model: dict, raw: np.ndarray) -> np.ndarray:
    """Displayed score: probability for logreg, the count itself for the baseline."""
    raw = np.asarray(raw, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-raw)) if model["ranker"] == "logreg" else raw


# ------------------------------------------------------------------ periods and metrics
def periods(info: dict, last_ts: int) -> dict:
    """Hours of each period, and the last hour whose 24 h target window still ends inside the period's reach."""
    split_bins = info["split_bins"]
    lo = {s: split_bins[s][0] * common.BIN_S for s in split_bins}
    hi = {s: (split_bins[s][1] + 1) * common.BIN_S for s in split_bins}
    reach = {"train": lo["val"], "val": lo["test"], "test": last_ts}
    out = {}
    for name in ("train", "val", "test"):
        first_hour = -(-lo[name] // HOUR)
        end_hour = hi[name] // HOUR + 1                    # exclusive
        end_scored = min(end_hour, (reach[name] - HORIZON_H * HOUR) // HOUR + 1)
        out[name] = {"j": [int(first_hour), int(end_hour)], "scored_j": [int(first_hour), int(end_scored)],
                     "from": int(first_hour * HOUR), "to": int((end_hour - 1) * HOUR)}
    return out


def top_per_hour(hour: np.ndarray, scores: np.ndarray, ties: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the n best rows per hour (highest score, ties by `ties`), and their rank (0-based)."""
    order = np.lexsort((ties, -scores, hour))
    sorted_hours = hour[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_hours)) + 1]
    first_of_hour = np.repeat(starts, np.diff(np.r_[starts, sorted_hours.size]))
    rank = np.arange(sorted_hours.size) - first_of_hour
    keep = rank < n
    return order[keep], rank[keep]


def hourly_metrics(top_hours: np.ndarray, rank: np.ndarray, top_y: np.ndarray, alerting: np.ndarray,
                   hour_origin: int, hours: np.ndarray, k: int = TOP_K) -> dict:
    """Precision and recall of the top k per hour, averaged over hours. Recall counts every node that alerts in
    the next 24 h, including nodes with no line in the last 7 days (which cannot be ranked)."""
    in_top = rank < k
    hour_index = np.searchsorted(hours, top_hours[in_top])
    hits = np.bincount(hour_index, weights=top_y[in_top], minlength=hours.size)
    shown = np.bincount(hour_index, minlength=hours.size)
    n_alerting = alerting[hours - hour_origin]
    precision = hits / np.maximum(shown, 1)
    has_alerting = n_alerting > 0
    recall = hits[has_alerting] / n_alerting[has_alerting]
    best = np.minimum(k, n_alerting[has_alerting]) / n_alerting[has_alerting]
    any_alerting = has_alerting.any()
    return {"hours": int(hours.size), "hours_with_alerting_nodes": int(has_alerting.sum()),
            "precision_at_10": round(float(precision.mean()), 4),
            "recall_at_10": round(float(recall.mean()), 4) if any_alerting else None,
            "best_possible_recall_at_10": round(float(best.mean()), 4) if any_alerting else None,
            "alerting_nodes_per_hour_median": float(np.median(n_alerting[has_alerting])) if any_alerting else 0.0}


def pooled_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    """Average precision and ROC AUC over every node-hour of a period, next to its base rate."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {"samples": int(y.size), "positives": int(y.sum()), "base_rate": round(float(y.mean()), 5),
            "average_precision": round(float(average_precision_score(y, scores)), 4),
            "roc_auc": round(float(roc_auc_score(y, scores)), 4)}


def tier_table(y: np.ndarray, tiers: np.ndarray, n_hours: int) -> dict:
    """Node-hours, nodes per hour, hit rate and lift of each tier."""
    base_rate = float(y.mean())
    out = {}
    for tier in TIERS:
        in_tier = tiers == tier
        hit_rate = float(y[in_tier].mean()) if in_tier.any() else None
        out[tier] = {"node_hours": int(in_tier.sum()), "per_hour": round(float(in_tier.sum()) / max(n_hours, 1), 2),
                     "hit_rate": None if hit_rate is None else round(hit_rate, 4),
                     "lift": None if hit_rate is None or not base_rate else round(hit_rate / base_rate, 2)}
    return out


def beats(a: dict, b: dict) -> bool:
    """True when ranker metrics a are better than b in both precision of the top 10 and average precision."""
    return a["precision_at_10"] > b["precision_at_10"] and a["average_precision"] > b["average_precision"]


# ------------------------------------------------------------------ run, step by step
def fit_logreg(X: np.ndarray, y: np.ndarray, features: list[str]) -> dict:
    """Logistic regression on standardised log1p of the given features (columns of the full matrix X)."""
    from sklearn.linear_model import LogisticRegression
    logged = np.log1p(X[:, [FEATURES.index(f) for f in features]])
    mu, sd = logged.mean(0), logged.std(0) + 1e-9
    fitted = LogisticRegression(C=1.0, max_iter=1000).fit((logged - mu) / sd, y)
    return {"ranker": "logreg", "features": list(features), "mu": mu, "sd": sd,
            "coef": fitted.coef_[0].astype(np.float64), "intercept": float(fitted.intercept_[0])}


def load(system: str) -> tuple[NodeHours, dict]:
    """Node-hour table from the per-line events, and how many alert lines each error rule counts (for the report)."""
    con = common.duck(4.0)
    events = f"read_parquet('{common.events_glob(system)}')"
    templates = f"read_parquet('{(common.TEMPLATES / f'{system}.parquet').as_posix()}')"
    node_hours = NodeHours.from_duckdb(con, events, templates)
    levels = ", ".join(f"'{x}'" for x in ERROR_LEVELS)
    by_text, by_text_or_level, alerts = con.execute(f"""
        SELECT count(*) FILTER (WHERE t.lexsev >= 2),
               count(*) FILTER (WHERE t.lexsev >= 2 OR regexp_extract(t.template, '{LEVEL_RE}', 1) IN ({levels})),
               count(*)
        FROM {events} e JOIN {templates} t USING (tpl) WHERE e.label IS NOT NULL""").fetchone()
    con.close()
    rule_check = {"alert_lines": int(alerts), "error_like_by_text_rule": int(by_text),
                  "error_like_by_text_or_level": int(by_text_or_level),
                  "share_by_text_rule": round(by_text / max(alerts, 1), 4),
                  "share_by_text_or_level": round(by_text_or_level / max(alerts, 1), 4)}
    return node_hours, rule_check


def training_sample(node_hours: NodeHours, period_hours: dict) -> dict:
    """Features and targets of a fixed-seed uniform sample of TRAIN_ROWS training node-hours, plus the full counts."""
    node, hour = node_hours.samples(*period_hours["train"]["scored_j"])
    step = 5_000_000
    positives = int(sum(node_hours.target(node[i:i + step], hour[i:i + step]).sum() for i in range(0, node.size, step)))
    pick = np.sort(np.random.default_rng(SEED).choice(node.size, min(TRAIN_ROWS, node.size), replace=False))
    return {"X": node_hours.features(node[pick], hour[pick]), "y": node_hours.target(node[pick], hour[pick]).astype(np.int8),
            "node_hours": int(node.size), "positives": positives}


def score_after_training(node_hours: NodeHours, period_hours: dict, scorers: dict) -> tuple[dict, dict]:
    """Score every node-hour from the start of validation to the end of the data with every ranker, in chunks of
    hours. Returns the scored validation/test rows per ranker and the top TOP_N rows per hour per ranker."""
    first_hour, end_hour = period_hours["val"]["j"][0], node_hours.last_ts // HOUR + 1
    scored = {name: period_hours[name]["scored_j"] for name in ("val", "test")}
    kept = {name: {"y": [], "j": [], "past_alert": [], **{n: [] for n in scorers}} for name in scored}
    tops = {n: [] for n in scorers}
    for chunk_start in range(first_hour, end_hour, CHUNK_H):
        node, hour = node_hours.samples(chunk_start, min(chunk_start + CHUNK_H, end_hour))
        if node.size == 0:
            continue
        X = node_hours.features(node, hour)
        y = node_hours.target(node, hour).astype(np.int8)
        scores = {n: score(X) for n, score in scorers.items()}
        lo, hi = node_hours.row_range(node, hour - DAY_H + 1, hour)    # reference only: the node's alert lines
        past_alert = (node_hours.cum_alerts[hi] - node_hours.cum_alerts[lo]) > 0
        for name, (lo_hour, hi_hour) in scored.items():
            in_period = (hour >= lo_hour) & (hour < hi_hour)
            if not in_period.any():
                continue
            kept[name]["y"].append(y[in_period])
            kept[name]["j"].append(hour[in_period])
            kept[name]["past_alert"].append(past_alert[in_period])
            for n, s in scores.items():
                kept[name][n].append(s[in_period].astype(np.float32))
        ties = tie_break(node, hour)
        for n, s in scores.items():
            rows, rank = top_per_hour(hour, s, ties, TOP_N)
            tops[n].append({"node": node[rows], "j": hour[rows], "rank": rank, "score": s[rows], "y": y[rows],
                            "X": X[rows]})
    kept = {name: {c: np.concatenate(v) for c, v in columns.items()} for name, columns in kept.items()}
    top = {n: {c: np.concatenate([t[c] for t in chunks]) for c in chunks[0]} for n, chunks in tops.items()}
    return kept, top


def evaluate(name: str, period: str, kept: dict, top: dict, period_hours: dict, alerting: np.ndarray,
             hour_origin: int) -> dict:
    """Pooled and per-hour metrics of one ranker on one period."""
    lo, hi = period_hours[period]["scored_j"]
    ranked = top[name]
    in_period = (ranked["j"] >= lo) & (ranked["j"] < hi)
    return {**pooled_metrics(kept[period]["y"], kept[period][name]),
            **hourly_metrics(ranked["j"][in_period], ranked["rank"][in_period], ranked["y"][in_period], alerting,
                             hour_origin, np.arange(lo, hi))}


def choose(candidates_val: dict, baseline_val: dict) -> str | None:
    """The candidate with the best validation precision of the top 10 among those that beat the baseline on
    validation; None when none does (the baseline is then the watchlist)."""
    better = [n for n, metrics in candidates_val.items() if beats(metrics, baseline_val)]
    if not better:
        return None
    return max(better, key=lambda n: (candidates_val[n]["precision_at_10"], candidates_val[n]["average_precision"]))


def set_tiers(scores_val: np.ndarray, n_val_hours: int) -> dict:
    """Cut-offs on validation as a watch budget: on average HIGH_PER_HOUR and MEDIUM_PER_HOUR nodes per hour."""
    ranked = np.sort(scores_val.astype(np.float64))[::-1]
    return {"High": float(ranked[min(HIGH_PER_HOUR * n_val_hours, ranked.size) - 1]),
            "Medium": float(ranked[min(MEDIUM_PER_HOUR * n_val_hours, ranked.size) - 1])}


def watchlist_table(model: dict, top: dict, node_hours: NodeHours, period_hours: dict, hit: dict):
    """Top TOP_N nodes per hour of the chosen ranker, with tier, measured hit rate and two reasons. No label column."""
    import polars as pl
    raw = top["score"].astype(np.float64)
    tiers = tier_of(model, raw)
    row_reasons = reasons(model, top["X"])
    hours = top["j"]
    split = np.where(hours < period_hours["val"]["j"][1], "val",
                     np.where(hours < period_hours["test"]["j"][0], "gap", "test"))
    return pl.DataFrame({
        "t": (hours * HOUR).astype(np.int64), "split": split, "rank": (top["rank"] + 1).astype(np.int8),
        "node": node_hours.nodes[top["node"]],
        "midplane": node_hours.midplanes[node_hours.midplane_of_node[top["node"]]],
        "score": to_probability(model, raw).astype(np.float32), "tier": tiers,
        "hit_rate": np.array([hit[x] if hit[x] is not None else np.nan for x in tiers], np.float32),
        "reason1": [r[0][1] if len(r) > 0 else "" for r in row_reasons],
        "reason2": [r[1][1] if len(r) > 1 else "" for r in row_reasons],
        "reason1_feature": [r[0][0] if len(r) > 0 else "" for r in row_reasons],
        "reason2_feature": [r[1][0] if len(r) > 1 else "" for r in row_reasons],
        **{f: top["X"][:, i].astype(np.float32) for i, f in enumerate(FEATURES)},
    }).sort(["t", "rank"])


def compare_rankers(models: dict, train: dict, kept: dict, top: dict, period_hours: dict, alerting: np.ndarray,
                    hour_origin: int) -> tuple[dict, dict, str | None, dict]:
    """Candidates and baseline on validation, the choice, then the baseline and the chosen ranker on test.
    Returns the rankers section of the report, the candidates' validation metrics, the chosen feature set and model."""
    def measure(name: str, period: str) -> dict:
        return evaluate(name, period, kept, top, period_hours, alerting, hour_origin)

    baseline_val = measure("baseline", "val")
    candidates_val = {n: measure(n, "val") for n in models}
    feature_set = choose(candidates_val, baseline_val)
    model = dict(models[feature_set]) if feature_set else {"ranker": "baseline", "features": [BASELINE_FEATURE]}
    rankers = {"baseline": {"definition": f"rank nodes by {FEATURE_TEXT[BASELINE_FEATURE]}", "val": baseline_val,
                            "test": measure("baseline", "test")}}
    if feature_set:
        rankers["logreg"] = {"definition": "logistic regression on log1p of the features, standardised",
                             "feature_set": feature_set, "train_rows": int(train["y"].size),
                             "train_rows_positive": int(train["y"].sum()),
                             "coefficients": {f: round(float(c), 4) for f, c in zip(model["features"], model["coef"])},
                             "intercept": round(model["intercept"], 4), "val": candidates_val[feature_set],
                             "test": measure(feature_set, "test")}
    return rankers, candidates_val, feature_set, model


def finish_model(model: dict, kept: dict, key: str, period_hours: dict, system: str,
                 feature_set: str | None) -> tuple[dict, dict]:
    """Set the tier cut-offs on validation, measure the tiers on validation and test, and complete the saved model.
    Returns the tier tables and the test hit rate of each tier."""
    n_hours = {name: int(np.unique(kept[name]["j"]).size) for name in ("val", "test")}
    model["thresholds"] = set_tiers(kept["val"][key], n_hours["val"])
    tiers = {name: tier_table(kept[name]["y"], tier_of(model, kept[name][key].astype(np.float64)), n_hours[name])
             for name in n_hours}
    hit = {t: tiers["test"][t]["hit_rate"] for t in TIERS}
    model.update({"system": system, "feature_set": feature_set, "cap_h": CAP_H, "horizon_h": HORIZON_H,
                  "tier_hit_rate": hit, "base_rate_test": kept["test"]["y"].mean().item(),
                  "thresholds_score": {t: float(to_probability(model, x)) for t, x in model["thresholds"].items()},
                  "budgets_per_hour": {"High": HIGH_PER_HOUR, "Medium": MEDIUM_PER_HOUR},
                  "trained_on": [period_hours["train"]["from"], period_hours["train"]["to"]],
                  "tiers_set_on": [period_hours["val"]["from"], period_hours["val"]["to"]]})
    return tiers, hit


def versus_random(val_metrics: dict) -> dict:
    """Precision of the top 10 on validation against the hit rate of a random node (the validation base rate)."""
    top10, random_node = val_metrics["precision_at_10"], val_metrics["base_rate"]
    return {"precision_at_10": top10, "random_node": random_node,
            "times_random": round(top10 / random_node, 2) if random_node else None,
            "beats_random": bool(top10 > random_node)}


def sample_section(node_hours: NodeHours, train: dict, kept: dict) -> dict:
    """Sizes and base rates of the samples, for the report."""
    return {"unit": "one node at one hour t, for nodes with at least one line in the previous 7 days",
            "node_rule": f"location with a midplane prefix ({NODE_RE}); NULL, UNKNOWN_LOCATION, '-' and bare "
                         "racks are not nodes",
            "nodes": int(node_hours.nodes.size), "midplanes": int(node_hours.midplanes.size),
            "node_hours_with_lines": int(node_hours.hour_of_row.size),
            "node_hours": {"train": train["node_hours"], "val": int(kept["val"]["y"].size),
                           "test": int(kept["test"]["y"].size)},
            "positives": {"train": train["positives"], "val": int(kept["val"]["y"].sum()),
                          "test": int(kept["test"]["y"].sum())},
            "base_rate": {"train": round(train["positives"] / max(train["node_hours"], 1), 5),
                          "val": round(float(kept["val"]["y"].mean()), 5),
                          "test": round(float(kept["test"]["y"].mean()), 5)}}


def persistence_section(kept: dict) -> dict:
    """Reference only (reads labels): how often a node with an alert in the last 24 h alerts again within 24 h."""
    out = {"what": "share of node-hours whose node had an alert line in the last 24 h that are followed by another "
                   "alert within 24 h. Reads labels, so it is NOT a ranker the watchlist may use; it shows how much "
                   "signal label-free features could reach"}
    for name in ("val", "test"):
        past = kept[name]["past_alert"]
        rate = round(float(kept[name]["y"][past].mean()), 4) if past.any() else None
        out[name] = {"node_hours": int(past.sum()), "next_24h_alert_rate": rate,
                     "base_rate": round(float(kept[name]["y"].mean()), 5)}
    return out


REPORT_NOTES = [
    "equal scores are ordered by a fixed hash of (node, hour)",
    "recall counts every node that alerts in the next 24 h, including nodes without a line in the previous "
    "7 days, which are not ranked; best_possible_recall_at_10 is the recall of a perfect top 10",
    "samples whose 24 h target window reaches into the next period (or past the last line) are not scored",
    "the watchlist covers validation and test only (from the start of validation); for earlier replay times "
    "the model has seen the period, so no watchlist is shown",
]


def build_report(system: str, parts: dict) -> dict:
    """The report written to REPORT_PATH, from the results of every step."""
    rankers, model, chosen, train, tiers = parts["rankers"], parts["model"], parts["chosen"], parts["train"], parts["tiers"]
    return {
        "system": system,
        "status": "experimental",
        "question": "which nodes will raise an alert (labelled line) in the next 24 hours?",
        "sample": sample_section(parts["node_hours"], train, parts["kept"]),
        "target": "1 when the node has at least one alert line in (t, t + 24 h]; labels are used for training and scoring only",
        "features": [{"name": f, "definition": FEATURE_TEXT[f]} for f in FEATURES],
        "error_like": ("template lexical severity >= 2 (lp2.textnorm.lexical_severity, from the message words) OR the "
                       f"line's BGL level field is one of {', '.join(ERROR_LEVELS)}"),
        "error_rule_check": parts["rule_check"],
        "periods": parts["period_hours"],
        "candidates_on_validation": {n: {"features": CANDIDATE_FEATURE_SETS[n], **m}
                                     for n, m in parts["candidates_val"].items()},
        "rankers": rankers,
        "table": [{"ranker": n, "period": s, **{k: rankers[n][s][k] for k in
                   ("precision_at_10", "recall_at_10", "best_possible_recall_at_10", "average_precision", "base_rate",
                    "roc_auc")}} for s in ("val", "test") for n in rankers],
        "chosen": chosen,
        "feature_set": parts["feature_set"],
        "choice_rule": "on validation only: the candidate feature set with the best precision of the top 10, among those "
                       "that beat the baseline in both precision of the top 10 and average precision; if none does, the "
                       "baseline is the watchlist. Test is scored afterwards for the baseline and the chosen ranker only",
        "versus_random_node_on_validation": versus_random(rankers[chosen]["val"]),
        "tiers": {"rule": f"cut-offs on the {chosen} score set on validation: on average {HIGH_PER_HOUR} node(s) per "
                          f"hour at or above High and {MEDIUM_PER_HOUR} at or above Medium; confidence = hit rate "
                          "measured on test",
                  "thresholds_raw": model["thresholds"], "thresholds_score": model["thresholds_score"],
                  "val": tiers["val"], "test": tiers["test"]},
        "reference_alert_persistence": persistence_section(parts["kept"]),
        "watchlist_table": {"path": f"ui/{TABLE_PATH.name}", "rows": int(parts["table"].height), "per_hour": TOP_N,
                            "from": int(parts["table"]["t"].min()), "to": int(parts["table"]["t"].max()),
                            "columns": parts["table"].columns, "label_columns": []},
        "notes": [f"each logistic regression is fitted on a fixed-seed uniform sample of {train['y'].size:,} of the "
                  f"{train['node_hours']:,} training node-hours", *REPORT_NOTES],
        "seconds": round(time.time() - parts["started"], 1),
    }


def run(system: str = SYSTEM) -> dict:
    """Build the node watchlist for BGL: features, rankers, choice on validation, tiers, model, table and report."""
    if system != SYSTEM:
        raise SystemExit("node risk is built for BGL only")
    started = time.time()
    node_hours, rule_check = load(system)
    common.log(f"noderisk {system}: {node_hours.hour_of_row.size:,} node-hours with lines, {node_hours.nodes.size:,} "
               f"nodes ({time.time() - started:.0f}s)")
    split_info = json.loads((common.REPORTS / f"features_{system}.json").read_text(encoding="utf-8"))
    period_hours = periods(split_info, node_hours.last_ts)
    alerting = node_hours.alerting_nodes_per_hour()

    train = training_sample(node_hours, period_hours)
    models = {n: fit_logreg(train["X"], train["y"], cols) for n, cols in CANDIDATE_FEATURE_SETS.items()}
    common.log(f"noderisk: {len(models)} candidates fitted on {train['y'].size:,} of {train['node_hours']:,} training "
               f"node-hours ({time.time() - started:.0f}s)")
    scorers = {"baseline": baseline_score, **{n: (lambda X, m=m: lr_logit(m, X)) for n, m in models.items()}}
    kept, top = score_after_training(node_hours, period_hours, scorers)
    common.log(f"noderisk: scored validation {kept['val']['y'].size:,} and test {kept['test']['y'].size:,} node-hours "
               f"({time.time() - started:.0f}s)")

    rankers, candidates_val, feature_set, model = compare_rankers(models, train, kept, top, period_hours, alerting,
                                                                  node_hours.hour_origin)
    chosen, key = ("logreg", feature_set) if feature_set else ("baseline", "baseline")
    tiers, hit = finish_model(model, kept, key, period_hours, system, feature_set)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    table = watchlist_table(model, top[key], node_hours, period_hours, hit)
    UI.mkdir(parents=True, exist_ok=True)
    table.write_parquet(TABLE_PATH)

    report = build_report(system, {
        "rankers": rankers, "model": model, "chosen": chosen, "train": train, "tiers": tiers, "kept": kept,
        "node_hours": node_hours, "rule_check": rule_check, "period_hours": period_hours,
        "candidates_val": candidates_val, "feature_set": feature_set, "table": table, "started": started})
    common.write_json(REPORT_PATH, report)
    common.log(f"noderisk {system}: chosen {chosen} ({feature_set}); " + "; ".join(
        f"{n} val P@10 {rankers[n]['val']['precision_at_10']} AP {rankers[n]['val']['average_precision']} | test P@10 "
        f"{rankers[n]['test']['precision_at_10']} AP {rankers[n]['test']['average_precision']}" for n in rankers)
        + f"; random node val {rankers[chosen]['val']['base_rate']} test {report['sample']['base_rate']['test']} "
          f"({report['seconds']}s)")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", nargs="?", default=SYSTEM)
    run(parser.parse_args().system)
