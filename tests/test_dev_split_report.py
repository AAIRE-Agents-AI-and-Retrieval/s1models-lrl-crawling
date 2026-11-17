"""One-hop loss scan, shared-host list and dev/test one-hop overlap."""
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import dev_split_scan as hs  # noqa
import dev_split_report as rp  # noqa


def cand(url, norm=None):
    return {"url": url, "norm": norm or url}


def test_selection_rule():
    cs = [cand("http://a.org/%d" % i) for i in range(30)] + [cand("http://b.org/1"), cand("http://s.org/x")]
    sel = hs.selection(cs, {"http://s.org/x"}, per_host=25)
    assert len(sel) == 26 and sel[0] == ("http://a.org/0", "a.org") and sel[-1] == ("http://b.org/1", "b.org")
    out = hs.losses(sel, {u for u, _ in sel[:20]})
    assert out == {"onehop_selected": 26, "onehop_missing": 6, "onehop_missing_netlocs": 2, "onehop_lost": 0,
                   "onehop_lost_netlocs": 0}
    out = hs.losses(sel, {u for u, _ in sel[:20]}, {"b.org"})
    assert (out["onehop_lost"], out["onehop_lost_netlocs"]) == (1, 1)


def test_error_netlocs_and_scan(tmp_path):
    lines = ["onehop error www.x.org OperationalError('unable to open database file')\n", "other\n",
             "onehop error www.x.org OperationalError('x')\n", "onehop error y.org E\n"]
    assert hs.error_netlocs(lines) == {"www.x.org": 2, "y.org": 1}
    con = sqlite3.connect(str(tmp_path / "l.sqlite"))
    con.execute("CREATE TABLE pages (url TEXT, norm TEXT, kind TEXT)")
    con.executemany("INSERT INTO pages VALUES (?,?,?)", [("http://s.org/", "s", "site"),
                                                         ("http://www.x.org/1", "x1", "onehop")])
    con.commit()
    con.close()
    with open(tmp_path / "l.onehop.jsonl", "w") as f:
        for u, n in (("http://s.org/", "s"), ("http://www.x.org/1", "x1"), ("http://www.x.org/2", "x2")):
            f.write(json.dumps({"url": u, "norm": n}) + "\n")
    out = hs.scan(str(tmp_path), "l", {"www.x.org": 2, "z.org": 5})
    assert out == {"onehop_selected": 2, "onehop_missing": 1, "onehop_missing_netlocs": 1, "onehop_lost": 1,
                   "onehop_lost_netlocs": 1, "onehop_error_lines": 2, "onehop_netlocs": ["www.x.org"]}


def test_job_times(tmp_path):
    (tmp_path / "site_l.log").write_text("2026-11-09T14:41:58Z start site_l host=hostB\nx\n"
                                         "2026-11-09T16:00:00Z end site_l rc=0\n")
    assert hs.job_times(str(tmp_path), "l") == {"site_start": "2026-11-09T14:41:58Z", "site_end": "2026-11-09T16:00:00Z"}
    assert rp.hours("2026-11-09T14:00:00Z", "2026-11-09T16:30:00Z") == 2.5


def test_kind_and_shared():
    site = lambda h: ".".join(rp.norm(h).split(".")[-2:])  # noqa
    assert rp.kind("www.a.org", "a.org", site) == "exact"
    assert rp.kind("x.a.org", "a.org", site) == "parent"
    assert rp.kind("x.a.org", "y.a.org", site) == "site"
    assert rp.kind("a.org", "b.org", site) is None
    dev = {"d": {"sampled": [{"host": "a.org"}, {"host": "q.org"}]}}
    test = {"t1": {"sampled": [{"host": "www.a.org"}]}, "t2": {"sampled": [{"host": "x.q.org"}]}}
    assert rp.shared_hosts(dev, test, site) == [("d", "a.org", ["t1"], ["www.a.org"], "exact"),
                                                ("d", "q.org", ["t2"], ["x.q.org"], "parent")]


def test_onehop_overlap():
    ov, tot = rp.onehop_overlap({"d1": ["www.a.org", "b.org"], "d2": ["c.org"]}, {"t1": ["a.org"], "t2": ["a.org", "z"]})
    assert ov["d1"] == {"netlocs": 2, "shared": 1, "share": 0.5, "test_labels": 2}
    assert ov["d2"]["shared"] == 0
    assert tot == {"dev_netlocs": 3, "shared": 1, "share": 0.3333}


def test_shared_file_matches_samples():
    """Results/dev_split_shared_hosts.tsv is the output of the shared command on the committed samples."""
    from src.host_split import site
    p = os.path.join(ROOT, "results", "dev_split_shared_hosts.tsv")
    if not os.path.exists(os.path.join(ROOT, "data", "dev_split", "batch3", "sample.json")) or not os.path.exists(p):
        return
    dev, test = rp.load_samples()
    rows = rp.shared_hosts(dev, test, site)
    lines = open(p).read().splitlines()[1:]
    assert len(lines) == len(rows)
    assert {l.split("\t")[0] for l in lines} >= {"ike_Cans", "xmf_Geor", "kbd_Cyrl", "nah_Latn"}


def test_old_host_file():
    store = {"site": {"rows": 10}, "onehop": {"rows": 4}, "file_bytes": 7}
    sample = {"x_Latn": {"sampled": [{"host": "a"}, {"host": "b"}], "hosts": 9, "n_seeds": 5}}
    run = {"lang": "x_Latn", "arm": "B", "share": 0.1, "store": "e44store", "run": "B_seed_cg_s0.1_w1_r1/x_Latn/s",
           "N_L": 8, "V_at_share": {"0.1": 3}, "fetches": 1, "boundary_rate": 0, "V_final": 3, "seconds": 2,
           "digest": "d"}
    other = [dict(run, store="e34store", N_L=99), dict(run, arm="ORACLE", N_L=98)]
    e44 = {"labels": {"x_Latn": {"store": store, "site_phase": {"seconds": 3600}}}, "runs": other + [run],
           "label_phase": {"x_Latn": [{"seconds": 60}]}}
    v = rp.old_host_file(e44, sample, "hostA")["labels"]["x_Latn"]
    assert (v["N_L"], v["V_B"], v["budget"], v["stored_pages"], v["sampled_sites"]) == (8, 3, 1, 14, 2)
    e52 = {"labels": {"x_Latn": {"store": store, "site_phase": {"seconds": 1}, "N_L": 20, "V_B": 4,
                                 "B": {"digest": "e", "seconds": 1}}}}
    v = rp.old_host_file(e52, sample, "hostA")["labels"]["x_Latn"]
    assert (v["N_L"], v["V_B"], v["budget"], v["label_phase"]) == (20, 4, 2, None)
    # Without a run host (public release): no host field at all
    o = rp.old_host_file(e52, sample)
    assert "host" not in o and "host" not in o["labels"]["x_Latn"]
    row = rp.label_row("x_Latn", o["labels"]["x_Latn"], None, "batch2")
    assert "host" not in row and row["source"] == "batch2"
    assert list(rp.label_row("x_Latn", v, None, "batch2"))[:3] == ["label", "host", "source"]
    row = rp.label_row("x_Latn", v, None, "batch2")
    assert row["source"] == "batch2" and row["B_L"] == 2
