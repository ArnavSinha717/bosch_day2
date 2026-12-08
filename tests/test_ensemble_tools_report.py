import math

import numpy as np
import pytest

from lp2 import common as C
from lp2.experiments import ensemble
from lp2.serve import _readable_drivers


def test_rank_average_uses_validation_reference_and_stays_in_unit_interval():
    sv1, st1 = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.05, 0.35, 0.9])
    sv2, st2 = np.array([10, 20, 30, 40.0]), np.array([5, 35, 90.0])
    v, t = ensemble([(sv1, st1), (sv2, st2)])
    assert v.min() > 0 and v.max() <= 1 and t.min() >= 0 and t.max() <= 1
    assert np.all(np.diff(t) > 0)                       # monotone in both members -> monotone ensemble
    assert t[2] == 1.0 and t[0] == 0.0                  # above / below every validation score


def test_readable_drivers_merge_semantic_components_and_skip_near_usual_ratios():
    names = ["sem_pc0", "err_pc3", "lr_sev2", "gr_cat_timeout", "novel_h1"]
    contrib = np.array([0.2, 0.1, 0.3, 0.05, 0.02])
    x = np.array([0.4, -0.1, math.log(4.0), math.log(1.2), math.log1p(3)])
    rows = _readable_drivers(names, contrib, x)
    feats = [r["feature"] for r in rows]
    assert "semantic_stream" in feats and "sem_pc0" not in feats
    assert "gr_cat_timeout" not in feats                # 1.2x usual is not a reason
    assert rows[0]["feature"] == "lr_sev2" and "4.0x" in rows[0]["meaning"]


@pytest.mark.skipif(not (C.REPORTS / "pred_rolling_bgl.json").exists(), reason="results not built")
def test_tools_return_measured_numbers_only():
    from lp2 import tools
    b = tools.benchmark("bgl")
    assert b["test_incidents"] > 0
    for H, v in b["horizons"].items():
        assert 0 <= v["base_rate"] <= 1 and 0 <= v["best_ap"] <= 1
    assert tools.explain_metric("ap").startswith("Average precision")
    assert "error" in tools.root_cause("no_such_app")


@pytest.mark.skipif(not (C.REPORTS / "pred_rolling_bgl.json").exists(), reason="results not built")
def test_report_builds():
    from lp2 import report
    report.main()
    text = report.DOC.read_text(encoding="utf-8")
    assert "Incident prediction" in text and "Root cause" in text
