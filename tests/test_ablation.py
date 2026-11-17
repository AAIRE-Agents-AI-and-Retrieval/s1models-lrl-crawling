"""Tests: feature-set builder and metrics. Small, no network."""
import json
import math

from src import ablation as A
from src.features import build_features

REC = {"dst_url": "https://Sub.Example.bzh/A-b/c.html", "anchor": "Hello\nWorld", "ctx_left": "L",
       "ctx_right": "R", "attrs": {"hreflang": "br"}, "src_lid_label": "bre_Latn", "src_lid_conf": 0.9}


def test_feature_sets_add_fields():
    f = [build_features(REC, i) for i in (1, 2, 3, 4)]
    assert f[0].startswith("__url__ sub example a b c html tld_bzh")
    assert "__anchor__" not in f[0] and "__anchor__ hello world" in f[1]
    assert "__ctx__ l r" in f[2] and "__ctx__" not in f[1]
    assert "__srclang__ src_bre_Latn" in f[3] and "hreflang_br" in f[3]
    for i in range(3):
        assert f[i + 1].startswith(f[i])


def test_srclang_low_conf_is_unk():
    r = dict(REC, src_lid_conf=0.5)
    assert "src_unk" in build_features(r, 4)


def test_ap_hand_case():
    # Ranking by score: pos, neg, pos, neg -> AP = (1/1 + 2/3) / 2
    assert math.isclose(A.average_precision([.9, .8, .7, .1], [1, 0, 1, 0]), (1 + 2 / 3) / 2)
    assert math.isnan(A.average_precision([.1, .2], [0, 0]))
    assert A.average_precision([.5, .5, .5, .5], [1, 0, 0, 0]) == 0.25  # full tie


def test_p_at_k_and_bootstrap():
    assert A.precision_at_k([.9, .8, .7, .1], [1, 0, 1, 0], k=2) == 0.5
    assert A.precision_at_k([.5, .5, .5, .5], [1, 0, 0, 0], k=2) == 0.25
    m, lo, hi = A.bootstrap_ci([0.2, 0.4, 0.6], n_boot=500)
    assert math.isclose(m, 0.4) and lo <= m <= hi


def test_load_eval_run_and_train_end_to_end(tmp_path):
    d = tmp_path / "xxx_Latn"
    d.mkdir()
    fet = [{"lang": "xxx_Latn", "phase": "A", "url": "http://a.org/"},
           {"lang": "xxx_Latn", "phase": "B", "url": "http://a.org/", "lid_label": "xxx_Latn", "lid_conf": .9}]
    links = []
    for i in range(40):
        pos = i % 2 == 0
        u = "http://%s.org/%s/p%d" % ("n" if i == 5 else "a", "xx" if pos else "en", i)
        fet.append({"lang": "xxx_Latn", "phase": "B", "url": u, "lid_label": "xxx_Latn" if pos else "eng_Latn",
                    "lid_conf": .95})
        links.append({"src_url": "http://a.org/", "dst_url": u + "#frag", "anchor": "x", "ctx_left": "",
                      "ctx_right": "", "attrs": {}, "src_lid_label": None, "src_lid_conf": None})
    links.append(dict(links[0]))  # duplicate pair
    (d / "fetches.jsonl").write_text("\n".join(json.dumps(x) for x in fet))
    (d / "links.jsonl").write_text("\n".join(json.dumps(x) for x in links))
    lang, recs, st = A.load_eval_run(str(d))
    assert lang == "xxx_Latn" and st["unique_pairs"] == 40 and st["positives"] == 20
    assert recs[0]["src_lid_label"] == "xxx_Latn" and st["new_host"] == 1
    res = A.run_ablation(lambda lg: recs, {"A": {lang: recs}}, "target", {lang}, str(tmp_path), fsets=(1,),
                         hyper=dict(dim=5, epoch=3))
    assert res["F1"]["A"]["per_lang"][lang]["ap"] > 0.9
    assert res["F1"]["A"]["macro_pos_rate"] == 0.5


def _write_b(tmp_path):
    d = tmp_path / "B" / "xxx_Latn"
    d.mkdir(parents=True)
    fet = [{"lang": "xxx_Latn", "phase": "loop", "fetch_idx": 1, "url": "http://a.org/", "lid_label": "xxx_Latn",
            "lid_conf": .9}]
    links = []
    for i in range(10):
        lbl, conf = [("xxx_Latn", .95), ("eng_Latn", .95), ("xxx_Latn", .5)][i % 3]
        host = "n.org" if i == 0 else "a.org"
        u = "http://%s/p%d" % (host, i)
        fet.append({"lang": "xxx_Latn", "phase": "loop", "fetch_idx": i + 2, "url": u, "lid_label": lbl,
                    "lid_conf": conf})
        links.append({"src_url": "http://a.org/", "dst_url": u + "#f", "anchor": "x", "attrs": {}})
    links.append({"src_url": "http://a.org/", "dst_url": "http://a.org/unfetched", "anchor": "x", "attrs": {}})
    links.append(dict(links[1]))  # duplicate
    (d / "fetches.jsonl").write_text("\n".join(json.dumps(x) for x in fet))
    (d / "links.jsonl").write_text("\n".join(json.dumps(x) for x in links))
    return d


def test_load_eval_run_b(tmp_path):
    lang, recs, st = A.load_eval_run_b(str(_write_b(tmp_path)))
    assert lang == "xxx_Latn" and st["unique_pairs"] == 11 and st["labeled"] == 10
    assert st["dropped_no_label"] == 1
    # I = 0,3,6,9 are xxx with conf .95; i = 2,5,8 have conf .5 -> negative
    assert st["positives"] == 4
    assert recs[0]["src_lid_label"] == "xxx_Latn" and recs[0]["new_host"] == 1 and st["new_host"] == 1


def test_bucket_option(tmp_path):
    assert A.HYPER["bucket"] == 200000
    lines = ["__label__target a b c", "__label__other d e f"] * 20
    m, _ = A.train_model(lines, str(tmp_path), "m", dict(dim=5, epoch=2), thread=1)
    assert m.f.getArgs().bucket == 200000
    m, _ = A.train_model(lines, str(tmp_path), "m", dict(dim=5, epoch=2, bucket=1000), thread=1)
    assert m.f.getArgs().bucket == 1000


def _hard_run(tmp_path, kind):
    """Crawler B style run. Source page S (idx 1) is in the crawl language.

    Targets: old section a.org/old (fetched at idx 1 with S), new host n.org (idx 4),
    new section a.org/new (idx 5), and a mixed host m.org with 10 targets (5 pos, 5 neg).
    """
    d = tmp_path / kind / "xxx_Latn"
    d.mkdir(parents=True)
    L, O = ("xxx_Latn", .95), ("eng_Latn", .95)
    fet = [dict(fetch_idx=1, url="http://a.org/old/s", lid_label="xxx_Latn", lid_conf=.9),
           dict(fetch_idx=2, url="http://z.org/other", lid_label="eng_Latn", lid_conf=.9),  # foreign source
           dict(fetch_idx=3, url="http://a.org/old/p1", lid_label=L[0], lid_conf=L[1]),
           dict(fetch_idx=4, url="http://n.org/x", lid_label=L[0], lid_conf=L[1]),
           dict(fetch_idx=5, url="http://a.org/new/p2", lid_label=L[0], lid_conf=L[1])]
    links = [("http://a.org/old/s", "http://a.org/old/p1"), ("http://a.org/old/s", "http://n.org/x"),
             ("http://a.org/old/s", "http://a.org/new/p2"), ("http://z.org/other", "http://a.org/old/p1")]
    for i in range(10):
        u = "http://m.org/p%d" % i
        lab = L if i % 2 == 0 else O
        fet.append(dict(fetch_idx=10 + i, url=u, lid_label=lab[0], lid_conf=lab[1]))
        links.append(("http://a.org/old/s", u))
    for f in fet:
        f.update(lang="xxx_Latn", phase="loop")
    (d / "fetches.jsonl").write_text("\n".join(json.dumps(x) for x in fet))
    (d / "links.jsonl").write_text("\n".join(json.dumps({"src_url": a, "dst_url": b, "anchor": "x", "attrs": {}})
                                             for a, b in links))
    return d


def test_hard_flags_b(tmp_path):
    lang, recs, st = A.load_eval_run_b(str(_hard_run(tmp_path, "B")))
    by = {(r["src_url"], r["dst_url"]): r for r in recs}
    s = "http://a.org/old/s"
    assert by[(s, "http://a.org/old/p1")]["new_section"] == 0  # section a.org/old fetched at idx 1
    assert by[(s, "http://a.org/new/p2")]["new_section"] == 1  # a.org/new first fetched at idx 5 > 1
    assert by[(s, "http://n.org/x")]["new_section"] == 1 and by[(s, "http://n.org/x")]["new_host"] == 1
    # Foreign source (idx 2): a.org/old was fetched at idx 1, so it is not new
    f = by[("http://z.org/other", "http://a.org/old/p1")]
    assert f["src_not_l"] == 1 and f["new_section"] == 0
    assert by[(s, "http://a.org/old/p1")]["src_not_l"] == 0
    # M.org: leave-one-out rate is 4/9 or 5/9, so it is mixed. Other hosts have < 5 other targets.
    assert all(by[(s, "http://m.org/p%d" % i)]["mixed_host"] == 1 for i in range(10))
    assert by[(s, "http://n.org/x")]["mixed_host"] == 0
    assert st["mixed_host_n"] == 10 and st["src_not_l_n"] == 1 and st["new_section_n"] == 12  # n.org, a.org/new, 10 m.org


def test_hard_flags_a(tmp_path):
    d = _hard_run(tmp_path, "A")
    # Set A layout: phase A fetches (no label), phase B labels; m.org and n.org have no phase A fetch
    rows = [json.loads(x) for x in (d / "fetches.jsonl").read_text().splitlines()]
    out = []
    for r in rows:
        if r["url"].startswith(("http://m.org", "http://n.org")):
            out.append(dict(r, phase="B", fetch_idx=None))
        else:
            out += [dict(r, phase="A", lid_label=None, lid_conf=None), dict(r, phase="B")]
    (d / "fetches.jsonl").write_text("\n".join(json.dumps(x) for x in out))
    lang, recs, st = A.load_eval_run(str(d))
    by = {(r["src_url"], r["dst_url"]): r for r in recs}
    s = "http://a.org/old/s"
    assert by[(s, "http://n.org/x")]["new_section"] == 1 and by[(s, "http://n.org/x")]["new_host"] == 1
    assert by[(s, "http://a.org/old/p1")]["new_section"] == 0
    assert by[(s, "http://a.org/new/p2")]["new_section"] == 1
    assert by[("http://z.org/other", "http://a.org/old/p1")]["src_not_l"] == 1
    assert st["mixed_host_n"] == 10


def test_low_conf_source_is_src_not_l():
    recs = [dict(dst_url="http://a.org/x", src_url="http://s.org/", y=1, src_lid_label="xxx_Latn", src_lid_conf=.5),
            dict(dst_url="http://a.org/y", src_url="http://s.org/", y=1, src_lid_label=None, src_lid_conf=None)]
    A.add_hard_flags(recs, "xxx_Latn", {}, lambda r: 1)
    assert recs[0]["src_not_l"] == 1 and recs[1]["src_not_l"] == 0  # unlabeled source: unknown, not in subset


def test_subset_metrics_threshold():
    import numpy as np
    y = np.array([1, 0] * 30)
    sc = np.arange(60, dtype=float)
    m = A.subset_metrics(sc, y, np.ones(60, dtype=bool))
    assert m["n"] == 60 and m["n_pos"] == 30 and m["random_ap"] == 0.5 and not math.isnan(m["ap"])
    few = np.zeros(60, dtype=bool)
    few[:49] = True
    assert math.isnan(A.subset_metrics(sc, y, few)["ap"])  # n < 50
    y2 = np.zeros(60, dtype=int)
    y2[:4] = 1
    assert math.isnan(A.subset_metrics(sc, y2, np.ones(60, dtype=bool))["ap"])  # n_pos < 5
    mac = A._macro_subset([dict(ap=.8, random_ap=.5), dict(ap=float("nan"), random_ap=.1)])
    assert mac["k_valid"] == 1 and mac["ap"] == .8 and mac["random_ap"] == .5
