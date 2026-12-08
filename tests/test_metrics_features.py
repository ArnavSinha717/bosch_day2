import numpy as np
import scipy.sparse as sp

from lp2 import metrics as M
from lp2.correlate import _merge, _streams
from lp2.features import _cs, _shift_sum, _win, incidents, onsets


def test_window_sums_only_look_backwards():
    x = np.arange(10, dtype=float)
    cs = _cs(x)
    assert _win(cs, np.array([4]), 3)[0] == 2 + 3 + 4
    assert _win(cs, np.array([1]), 3)[0] == 0 + 1            # clipped at the start
    # targets use the bins strictly after t: window ending at t + k of length k
    t, k = 4, 2
    assert _win(cs, np.array([t + k]), k)[0] == 5 + 6


def test_sparse_rolling_window_matches_dense():
    m = sp.csr_matrix(np.array([[1, 0], [0, 2], [3, 0], [0, 4]], dtype=float))
    w = _shift_sum(m, 2).toarray()
    assert w.tolist() == [[1, 0], [1, 2], [3, 2], [3, 4]]


def test_onsets_need_thirty_quiet_minutes():
    ts = np.array([0, 60, 1000, 3000, 3100])
    assert onsets(ts).tolist() == [0, 3000]


def test_incidents_need_ten_lines():
    ts = np.r_[np.arange(12) * 10, 5000, 5010]          # one burst of 12 lines, one of 2
    bid, sig, table = incidents(ts)
    assert [r["lines"] for r in table] == [12, 2]
    assert sig[:12].all() and not sig[12:].any()


def test_alarm_must_come_before_the_onset():
    e = np.arange(0, 7200, 300)
    ons = np.array([3600])
    alarm = np.zeros(e.size, bool)
    alarm[e == 3600] = True                                # at the onset: too late
    det, lead, pred = M.onset_hits(e, alarm, ons, H=1800)
    assert not det[0] and pred[0]
    alarm[e == 2400] = True                                # 20 min before
    det, lead, _ = M.onset_hits(e, alarm, ons, H=1800)
    assert det[0] and lead[0] == 1200


def test_false_alarm_episodes_merge_and_count():
    e = np.arange(0, 86400, 300)
    y = np.zeros(e.size, int)
    alarm = np.zeros(e.size, bool)
    alarm[[10, 11, 12]] = True                             # one episode, no incident -> 1 false alarm
    alarm[[200]] = True                                    # second episode, true
    y[200] = 1
    r = M.at_alarm(e, y, alarm, np.array([e[200] + 600]), 1800, 1.0)
    assert r["episodes"] == 2 and r["false_alarms"] == 1 and r["detected"] == 1


def test_budget_threshold_respects_budget_on_validation():
    rng = np.random.default_rng(0)
    e = np.arange(0, 10 * 86400, 300)
    y = np.zeros(e.size, int)
    s = rng.random(e.size)
    thr = M.threshold_for_budget(e, y, s, np.array([]), 1800, 10.0, budget=1.0)
    eps = M.episodes(e, s >= thr)
    assert len(eps) / 10.0 <= 1.0
    thr2 = M.threshold_label_free(e, s, 10.0, budget=2.0)
    assert len(M.episodes(e, s >= thr2)) / 10.0 <= 2.0


def test_correlation_streams_and_merge():
    ts = np.array([0, 100, 5000, 0, 200])
    key = np.array([1, 1, 1, 2, 2])
    cid = _streams(ts, key)
    assert cid[0] == cid[1] != cid[2] and cid[3] == cid[4] != cid[0]
    cat = np.array([1, 1, 1, 2, 2])
    ent = np.array([7, 7, 7, 7, 7])                        # same entity, overlapping in time -> merged
    merged = _merge(cid, ts, cat, ent)
    assert merged[0] == merged[3] and merged[2] != merged[0]
