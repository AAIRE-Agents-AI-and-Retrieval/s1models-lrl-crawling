"""Ceiling C = min(B_L, pages in L), share of the gap closed, V/C, over-oracle counts."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import harvest_statistics as an  # noqa
from test_harvest_statistics import LABELS, make_inputs, two_hosts  # noqa


def test_budget_and_ceilings(tmp_path):
    assert an.budget_L(5000) == 500 and an.budget_L(5001) == 501 and an.budget_L(1) == 1
    panel, jev, ej, em = make_inputs(tmp_path)
    info = an.l_info(str(ej), str(em))
    C = an.ceilings(info, list(LABELS))
    assert C == {"aaa_Latn": 500, "bbb_Latn": 80, "ccc_Latn": 150, "ddd_Latn": 50, "eee_Latn": 500}
    info["ccc_Latn"]["l_pages"] = None
    assert "ccc_Latn" not in an.ceilings(info, list(LABELS))


def test_ceiling_stats_by_hand():
    labels = ["a", "b", "c", "d"]
    C = {"a": 500, "b": 150, "c": 50, "d": 100}
    V = {}
    for arm, vals in {"B": [100, 100, 20, 100], "ORACLE": [400, 300, 40, 90], "ZS": [200, 150, 30, 120],
                      "JEV": [150, None, None, None]}.items():
        for l, v in zip(labels, vals):
            if v is not None:
                V[(l, arm)] = v
    st = an.ceiling_stats(V, labels, C)
    zs = st["arms"]["ZS"]
    # D has C = 100 <= V_B = 100: no gap share. Gaps: a 0.25, b 1.0, c 1/3 -> median 1/3.
    # V/C: 0.4, 1.0, 0.6, 1.2 -> median 0.8
    assert zs["n_gap"] == 3 and zs["n_gap_excluded"] == 1
    assert zs["median_gap_closed"] == pytest.approx(1 / 3)
    assert zs["n_vc"] == 4 and zs["median_V_over_C"] == pytest.approx(0.8)
    assert st["arms"]["B"]["median_gap_closed"] is None
    assert st["arms"]["B"]["median_V_over_C"] == pytest.approx(float(np.median([0.2, 100 / 150, 0.4, 1.0])))
    assert st["arms"]["JEV"]["median_gap_closed"] == pytest.approx(0.125)  # (150-100)/(500-100)
    # ZS is above the label oracle on d only (120 > 90)
    assert st["over_oracle"]["ZS"] == dict(n=4, n_over=1, labels=["d"])
    assert st["over_oracle"]["JEV"]["n_over"] == 0 and st["over_oracle"]["JEV"]["n"] == 1
    assert st["over_oracle"]["PL"]["n"] == 0


def test_ceiling_in_run_and_text(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    out = tmp_path / "c" / "harvest_statistics"
    an.main([h1, h2, "--out", str(out), "--panel", str(panel), "--jev", str(jev), "--test-bed-json", str(ej),
             "--test-bed-md", str(em)])
    d = json.load(open(str(out) + ".json"))
    zs = d["sets"]["D24"]["ceiling"]["arms"]["ZS"]
    # D24 = aaa, ccc, ddd, eee. Gaps 0.25, 1.0, 1/3, 2/3 -> median 0.5. V/C 0.4, 1.0, 0.6, 0.8 -> 0.7
    assert zs["median_gap_closed"] == pytest.approx(0.5) and zs["median_V_over_C"] == pytest.approx(0.7)
    assert d["sets"]["D24"]["ceiling"]["over_oracle"]["ZS"]["n_over"] == 0
    assert "ORACLE" in d["sets"]["D24"]["arms"]  # data keys keep ORACLE
    row = [r for r in d["per_label"] if r["label"] == "ccc_Latn"][0]
    assert row["B_L"] == 500 and row["C"] == 150
    md = (tmp_path / "c" / "harvest_statistics.md").read_text()
    assert "median gap closed" in md and "label oracle" in md
    assert "median V/ORACLE" not in md and "| ORACLE |" not in md
