import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import harvest_statistics as an  # noqa

# Test labels: aaa (N_L 5000, 500 in L), bbb (N_L 800 -> D24 out), ccc (5000, 150), ddd (5000, 50), eee (5000, 900)
LABELS = {"aaa_Latn": (5000, 500), "bbb_Latn": (800, 700), "ccc_Latn": (5000, 150),
          "ddd_Latn": (5000, 50), "eee_Latn": (5000, 900)}
JEV = ["aaa_Latn", "ccc_Latn", "eee_Latn"]
PL = ["aaa_Latn", "ccc_Latn"]
# V per arm, per label
VV = {"B": [100, 10, 100, 20, 200], "ORACLE": [400, 40, 300, 40, 800], "ZS": [200, 12, 150, 30, 400],
      "ZSL": [220, 11, 160, 35, 450], "JEV": [150, None, 120, None, 300], "PL": [110, None, 90, None, None]}


def make_inputs(tmp_path):
    panel = tmp_path / "panel.tsv"
    rows = ["label\trole\tsite_group\tdata_group"] + ["mni_Beng\tdev\tge10\t"] + [
        "%s\ttest\t%s\t%s" % (l, "ge10" if l in ("aaa_Latn", "eee_Latn") else "lt10",
                               "with" if l in PL else "without") for l in LABELS]
    panel.write_text("\n".join(rows) + "\n")
    jev = tmp_path / "jev.tsv"
    jev.write_text("label\tdata_group\tscript_group\n" + "".join("%s\twith\tLatn\n" % l for l in JEV))
    ej = tmp_path / "e38.json"
    ej.write_text(json.dumps({"labels": {l: {"N_L": n, "store": {"site": {"verified_L": lp - 1},
                                                                  "onehop": {"verified_L": 1}}}
                                         for l, (n, lp) in LABELS.items()}}))
    em = tmp_path / "e38.md"
    # Ddd in the md table with 50; the others only in the JSON fallback (site+onehop = lp)
    em.write_text("| Label | N_L | L in store | V plain |\n|---|---|---|---|\n"
                  "| ddd_Latn | 5000 | 50 | 20 |\n")
    return panel, jev, ej, em


def rows_for(arms_labels):
    out = []
    for arm, vals in VV.items():
        for l, v in zip(LABELS, vals):
            if v is None or (l, arm) not in arms_labels:
                continue
            out.append(dict(label=l, arm=arm, status="done", V_final=v, N_L=LABELS[l][0],
                            removed_share=0.1 * (list(LABELS).index(l) + 1)))
    return out


def write_summary(path, rows):
    path.write_text(json.dumps({"meta": {}, "rows": rows}))
    return str(path)


def two_hosts(tmp_path):
    allk = {(l, a) for a, vals in VV.items() for l, v in zip(LABELS, vals) if v is not None}
    h1 = {k for k in allk if k[0] in ("aaa_Latn", "bbb_Latn")}
    h2 = allk - h1
    return (write_summary(tmp_path / "h1.json", rows_for(h1)), write_summary(tmp_path / "h2.json", rows_for(h2)),
            allk)


def test_merge_and_full(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, allk = two_hosts(tmp_path)
    res = an.run([h1, h2], str(panel), str(jev), str(ej), str(em))
    assert res["meta"]["expected"] == len(allk) == res["meta"]["done"]
    assert res["meta"]["missing_list"] == []


def test_duplicate_fails(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    with pytest.raises(SystemExit, match="twice"):
        an.run([h1, h2, h1], str(panel), str(jev), str(ej), str(em))


def test_missing_and_allow(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        an.run([h1], str(panel), str(jev), str(ej), str(em))
    res = an.run([h1], str(panel), str(jev), str(ej), str(em), allow_missing=True)
    assert ["ccc_Latn", "B"] in res["meta"]["missing_list"]
    # A failed row from one host is replaced by a done row from the other
    bad = write_summary(tmp_path / "bad.json", [dict(label="ccc_Latn", arm="B", status="missing", V_final=None)])
    res = an.run([bad, h1, h2], str(panel), str(jev), str(ej), str(em))
    assert res["meta"]["missing_list"] == []


def test_label_sets(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    labels, _ = an.expected_jobs(str(panel), str(jev))
    info = an.l_info(str(ej), str(em))
    assert info["ddd_Latn"]["l_pages"] == 50 and info["ddd_Latn"]["l_pages_src"] == "test_bed_l_pages.md"
    assert info["ccc_Latn"]["l_pages"] == 150  # JSON fallback: 149 + 1
    s = an.label_sets(labels, info)
    assert len(s["all40"]) == 5
    assert s["D24"] == ["aaa_Latn", "ccc_Latn", "ddd_Latn", "eee_Latn"]
    assert s["D26-A"] == ["aaa_Latn", "ccc_Latn", "eee_Latn"]
    assert s["D26-B"] == ["aaa_Latn", "eee_Latn"]
    assert s["D26-C"] == s["D24"]


def test_expected_jobs(tmp_path):
    panel, jev, _, _ = make_inputs(tmp_path)
    labels, jobs = an.expected_jobs(str(panel), str(jev))
    assert "mni_Beng" not in labels
    assert len(jobs) == 5 * 4 + 3 + 2
    assert ("aaa_Latn", "PL") in jobs and ("eee_Latn", "PL") not in jobs


def test_wilcoxon_by_hand():
    # D = +1,+2,+3: W+ = 6, W- = 0; exact two-sided p = 2/2^3 = 0.25; r_rb = 1
    w = an.wilcoxon_signed_rank([2, 4, 6], [1, 2, 3])
    assert (w["W_plus"], w["W_minus"], w["n"]) == (6, 0, 3)
    assert w["p"] == pytest.approx(0.25) and w["r_rb"] == 1.0
    # Zero dropped, tie ranks: d = 0, +1, -1, +2 -> ranks 1.5, 1.5, 3
    w = an.wilcoxon_signed_rank([5, 6, 4, 7], [5, 5, 5, 5])
    assert w["n_zero"] == 1 and w["W_plus"] == 4.5 and w["W_minus"] == 1.5
    # 8 sign patterns; |W+ - 3| >= 1.5 -> W+ in {4.5, 1.5, 6, 0 ...}: count by hand = 6/8
    assert w["p"] == pytest.approx(0.75)


def test_holm():
    assert an.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    h = an.holm([None, 0.01])
    assert h[0] is None and h[1] == pytest.approx(0.02)


def test_compare_by_hand(tmp_path):
    # D26-B set: aaa, eee. ZS/B ratios 2.0 and 2.0 -> median 2; JEV/B: 1.5, 1.5
    V = {("aaa_Latn", "B"): 100, ("eee_Latn", "B"): 200, ("aaa_Latn", "ZS"): 200, ("eee_Latn", "ZS"): 400,
         ("aaa_Latn", "JEV"): 150}
    c = an.compare(V, ["aaa_Latn", "eee_Latn"], "ZS", "B")
    assert c["n"] == 2 and c["median_ratio"] == 2.0 and (c["wins"], c["losses"]) == (2, 0)
    assert c["p"] == pytest.approx(0.5)  # n=2: 2/4
    j = an.compare(V, ["aaa_Latn", "eee_Latn"], "JEV", "B")
    assert j["n"] == 1 and j["median_ratio"] == 1.5  # shared labels only
    z = an.compare(V, ["aaa_Latn", "eee_Latn"], "ZS", "JEV")
    assert z["labels"] == ["aaa_Latn"] and z["median_ratio"] == pytest.approx(200 / 150)


def test_cli_demo(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    out = tmp_path / "demo" / "harvest_statistics"
    an.main([h1, h2, "--out", str(out), "--panel", str(panel), "--jev", str(jev), "--test-bed-json", str(ej),
             "--test-bed-md", str(em)])
    md = (tmp_path / "demo" / "harvest_statistics.md").read_text()
    assert "## Set D26-A" in md and "## V per label" in md
    d = json.load(open(str(out) + ".json"))
    assert d["sets"]["D26-A"]["n_labels"] == 3
    assert d["sets"]["D24"]["arms"]["ZS"]["median_ratio_B"] == pytest.approx(1.75)  # ratios 2.0, 1.5, 1.5, 2.0


def test_groups_and_holm_family(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    res = an.run([h1, h2], str(panel), str(jev), str(ej), str(em))
    d24 = res["sets"]["D24"]  # aaa, ccc, ddd, eee
    g = d24["groups"]
    assert g["data_group=with"]["labels"] == ["aaa_Latn", "ccc_Latn"]
    assert g["data_group=without"]["labels"] == ["ddd_Latn", "eee_Latn"]
    assert g["site_group=ge10"]["labels"] == ["aaa_Latn", "eee_Latn"]
    assert g["site_group=lt10"]["labels"] == ["ccc_Latn", "ddd_Latn"]
    # PL exists only in the "with" group
    assert g["data_group=without"]["arms"]["PL"]["n"] == 0
    # Holm family: 9 comparisons, ORACLE/B descriptive
    assert len(an.FAMILY) == 9 and ("ORACLE", "B") not in an.FAMILY
    comps = {(c["x"], c["y"]): c for c in d24["comparisons"]}
    assert comps[("ORACLE", "B")]["p_holm"] is None and comps[("ORACLE", "B")]["descriptive"]
    zs = comps[("ZS", "B")]  # all 4 labels: exact p = 2/16 = 0.125; Holm: rank 0 of m=9 at most 9*p
    assert zs["p"] == pytest.approx(0.125)
    assert zs["p_holm"] <= 1.0 and zs["p_holm"] >= zs["p"]
    assert comps[("ZSL", "ZS")]["p_log_secondary"] is None  # only vs B
    # Secondary log test by hand: ZS/B ratios 2, 1.5, 1.5, 2 -> all log > 0 -> p = 0.125
    assert zs["p_log_secondary"] == pytest.approx(0.125)
    # Removed share: median of B-arm values of D24 labels (0.1, 0.3, 0.4, 0.5)
    assert d24["removed_share_median"] == pytest.approx(0.35)
    assert res["per_label"][0]["removed_share"] == pytest.approx(0.1)


def make_confusion(tmp_path, risk=None):
    risk = risk or {"aaa_Latn": "high", "bbb_Latn": "low", "ccc_Latn": "low", "ddd_Latn": "low", "eee_Latn": "low"}
    p = tmp_path / "conf.tsv"
    p.write_text("label\trole\ttier_P\ttier_M\tF1\tprecision\trecall\tmost_confused\ttier_J_note\trisk\n" + "".join(
        "%s\ttest\tn\tn\t\t\t\t\t%s\t%s\n" % (l, "xyz" if l == "ccc_Latn" else "", r) for l, r in risk.items()))
    return str(p)


def test_confusion_descriptive_by_hand(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    res = an.run([h1, h2], str(panel), str(jev), str(ej), str(em), confusion=make_confusion(tmp_path))
    g = res["glotlid_risk"]
    assert g["D26-B_labels"] == ["aaa_Latn", "eee_Latn"]
    hi, lo = g["D26-B_by_risk"]["high"], g["D26-B_by_risk"]["low"]
    # Aaa: ZS/B 200/100 = 2.0, ZSL/B 220/100 = 2.2; eee: ZS/B 400/200 = 2.0, ZSL/B 450/200 = 2.25
    assert (hi["n_labels"], hi["median_ZS_over_B"], hi["median_ZSL_over_B"]) == (1, 2.0, pytest.approx(2.2))
    assert (lo["n_labels"], lo["median_ZS_over_B"], lo["median_ZSL_over_B"]) == (1, 2.0, pytest.approx(2.25))
    assert [r["glotlid_risk"] for r in res["per_label"]][:2] == ["high", "low"]
    assert [r["glotlid_J"] for r in res["per_label"]][2] == "xyz"  # per_label order: aaa, bbb, ccc, ...


def test_confusion_no_high_group_and_missing_label(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    res = an.run([h1, h2], str(panel), str(jev), str(ej), str(em),
                 confusion=make_confusion(tmp_path, {l: "low" for l in LABELS}))
    assert list(res["glotlid_risk"]["D26-B_by_risk"]) == ["low"]
    bad = make_confusion(tmp_path, {"aaa_Latn": "low"})
    with pytest.raises(SystemExit, match="not in the confusion file"):
        an.run([h1, h2], str(panel), str(jev), str(ej), str(em), confusion=bad)


def test_cli_confusion_optional(tmp_path):
    panel, jev, ej, em = make_inputs(tmp_path)
    h1, h2, _ = two_hosts(tmp_path)
    common = ["--panel", str(panel), "--jev", str(jev), "--test-bed-json", str(ej), "--test-bed-md", str(em)]
    an.main([h1, h2, "--out", str(tmp_path / "plain")] + common)
    an.main([h1, h2, "--out", str(tmp_path / "conf"), "--confusion", make_confusion(tmp_path)] + common)
    plain = (tmp_path / "plain.md").read_text()
    conf = (tmp_path / "conf.md").read_text()
    assert "GlotLID risk" not in plain.split("## V per label")[1].split("\n")[4]
    assert "| GlotLID risk |" in conf and "## GlotLID risk, descriptive (set D26-B)" in conf
    assert "high risk (1 labels): median ZS/B 2.000 (n 1), median ZSL/B 2.200 (n 1)." in conf
    assert "glotlid_risk" not in json.load(open(str(tmp_path / "plain.json")))
    # The statistics sections before the new section stay the same
    assert plain.split("## V per label")[0] == conf.split("## GlotLID risk, descriptive")[0]
    p, c = json.load(open(str(tmp_path / "plain.json"))), json.load(open(str(tmp_path / "conf.json")))
    assert p["sets"] == c["sets"]


def test_l_pages_md_with_host_column(tmp_path):
    """The internal table has a text column (run host) after the label; the release table has none."""
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    a.write_text("| Label | Host | N_L | L in store | V plain |\n|---|---|---|---|---|\n| ddd_Latn | hostA | 5000 | 50 | 20 |\n")
    b.write_text("| Label | N_L | L in store | V plain |\n|---|---|---|---|\n| ddd_Latn | 5000 | 50 | 20 |\n")
    assert an.read_l_pages_md(str(a)) == an.read_l_pages_md(str(b)) == {"ddd_Latn": (5000, 50)}
