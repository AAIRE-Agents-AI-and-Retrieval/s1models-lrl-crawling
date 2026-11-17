"""The rule runs analysis: rule arms and ZSL seeds next to the main runs arms (scripts/significance_tests.py)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import significance_tests as rule_runs  # noqa
from tests.test_harvest_statistics import LABELS, make_inputs, two_hosts  # noqa

RULE_V = {"R1": [150, 10, 120, 25, 300], "R2": [180, 10, 140, 28, 350],
        "ZSL1": [200, 11, 150, 35, 450], "ZSL2": [242, 11, 160, 0, 450]}


def rule_file(path, arm, key, tag):
    rows = [dict(label=l, arm=arm, status="done", V_final=v) for l, v in zip(LABELS, RULE_V[key])]
    path.write_text(json.dumps({"meta": {"tag": tag}, "rows": rows}))
    return str(path)


def test_e68_analysis(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    f = [rule_file(tmp_path / "r1.json", "R1", "R1", "r1"), rule_file(tmp_path / "r2.json", "R2", "R2", "r1"),
         rule_file(tmp_path / "s1.json", "ZSL", "ZSL1", "zseed1"), rule_file(tmp_path / "s2.json", "ZSL", "ZSL2", "zseed2")]
    res = rule_runs.run([h1, h2], f, str(panel), str(jev), str(ej), str(em))
    assert res["meta"]["done_rule_runs"] == 20 and res["meta"]["missing"] == []
    a = res["sets"]["all40"]
    assert [c["x"] + "/" + c["y"] for c in a["family"]] == ["R1/B", "R2/B", "ZS/R2", "ZSL/R2"]
    assert all(c["p_holm"] >= c["p"] for c in a["family"])
    assert a["arms"]["R1"]["median_V_over_B"] == pytest.approx(1.25)  # ratios 1.5, 1.0, 1.2, 1.25, 1.5
    sp = a["seed_spread"]
    # Seeds 0/1/2 per label: aaa 220/200/242, bbb 11/11/11, ccc 160/150/160, ddd 35/35/0, eee 450/450/450
    assert sp["per_label"]["bbb_Latn"]["min_over_max"] == 1.0
    assert sp["per_label"]["ddd_Latn"]["min_over_max"] == 0.0
    assert sp["median_min_over_max"] == pytest.approx(150 / 160)
    assert sp["n_below_0_9"] == 2
    assert a["seeds"]["ZSL_s1"]["over_ZS"]["median_ratio"] is not None
    assert res["sets"]["D24"]["n_labels"] == 4  # bbb has N_L < 1000
    out = tmp_path / "o"
    rule_runs.write_md(res, str(out) + ".md")
    assert "Planned comparisons (Holm over 4)" in (tmp_path / "o.md").read_text()


def test_rule_zsl_row_needs_seed_tag(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    bad = rule_file(tmp_path / "s.json", "ZSL", "ZSL1", "r1")
    with pytest.raises(SystemExit):
        rule_runs.run([h1, h2], [bad], str(panel), str(jev), str(ej), str(em))
