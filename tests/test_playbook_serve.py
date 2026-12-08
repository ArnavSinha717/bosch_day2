import math

import pytest

from lp2 import common as C
from lp2.playbook import ACTIONS, category_of_feature, describe_feature
from lp2.semantic import NAMES


def test_every_category_has_an_action():
    assert set(NAMES) <= set(ACTIONS)


def test_feature_descriptions_are_plain_language():
    assert describe_feature("lr_sev2", math.log(6.2)) == "error-like lines: last hour at 6.2x their usual rate"
    assert describe_feature("gr_cat_network_comm", math.log(3)).startswith("network comm messages: last 15 min at 3.0x")
    assert describe_feature("novel_h1", math.log1p(4)) == "4 never-seen message types in the last hour"
    assert category_of_feature("lr_cat_memory_error") == "memory_error"
    assert category_of_feature("lr_sev2") is None


@pytest.mark.skipif(not (C.MODELS / "final_bgl_M5s_lgbm_US_H120.pkl").exists(), reason="final models not trained")
def test_risk_answer_has_tier_drivers_and_evidence():
    from lp2.data import SysData
    from lp2.serve import risk
    d = SysData.load("bgl")
    t = int(d.col("e", d.idx("test"))[100])
    r = risk("bgl", t, 120)
    assert r["tier"] in {"High", "Medium", "Low"} and 0 <= r["probability"] <= 1
    assert isinstance(r["evidence"], list) and all("example_line_no" in e for e in r["evidence"])
    if not r["evidence"]:
        assert "nothing" in r["evidence_note"]
