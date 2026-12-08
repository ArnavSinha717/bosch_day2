from pathlib import Path

import numpy as np
import pytest

from lp2 import common as C
from lp2.rootcause import parse_labels

HAVE_BGL = (C.FEATURES / "bgl_samples.parquet").exists()


def test_parse_hadoop_labels(tmp_path: Path):
    p = tmp_path / "l.txt"
    p.write_text("### WordCount\nNormal:\n+ application_1\nMachine down:\n+ application_2\n+ application_3\n"
                 "Disk full:\n+ application_4\n")
    assert parse_labels(p) == {"application_1": "normal", "application_2": "machine_down",
                               "application_3": "machine_down", "application_4": "disk_full"}


def test_neural_models_forward_shapes():
    torch = pytest.importorskip("torch")
    from lp2.neural import HZ, L, NEURAL, build_model
    for k in NEURAL:
        m = build_model(k, 44)
        out = m(torch.randn(3, L, 44), torch.randn(3, L, 384), torch.randn(3, L, 384))
        assert out.shape == (3, len(HZ))


@pytest.mark.skipif(not HAVE_BGL, reason="features not built")
def test_chronological_splits_have_gaps_and_order():
    from lp2.data import SysData
    d = SysData.load("bgl")
    b = {s: d.col("bin", d.idx(s)) for s in ("train", "val", "test")}
    assert b["train"].max() + 288 <= b["val"].min()
    assert b["val"].max() + 288 <= b["test"].min()


@pytest.mark.skipif(not HAVE_BGL, reason="features not built")
def test_rolling_folds_never_train_on_the_future():
    from lp2.data import SysData
    from lp2.experiments import rolling_folds
    d = SysData.load("bgl")
    bins = d.col("bin")
    for tr, va, te, _ in rolling_folds(d):
        assert bins[tr].max() + 288 <= bins[va].min()
        assert bins[va].max() + 288 <= bins[te].min()


@pytest.mark.skipif(not HAVE_BGL, reason="features not built")
def test_eligible_samples_are_not_inside_an_incident():
    from lp2.data import SysData
    d = SysData.load("bgl")
    e = d.col("e")
    ons = d.onsets
    # no eligible sample lies within 30 minutes after an incident onset
    j = np.searchsorted(ons, e, side="right") - 1
    since = np.where(j >= 0, e - ons[np.clip(j, 0, None)], 1e9)
    assert (since > 0).all() and (since[j >= 0] >= 300).all()


@pytest.mark.skipif(not HAVE_BGL, reason="features not built")
def test_universal_features_carry_no_template_ids_or_labels():
    from lp2.data import SysData
    d = SysData.load("bgl")
    for c in d.u_cols:
        assert not c.startswith(("p1_", "p15_", "y", "base_")), c
