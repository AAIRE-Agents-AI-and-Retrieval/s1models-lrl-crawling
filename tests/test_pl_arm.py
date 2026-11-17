"""Arm PL (per-language fastText scorer, design 6.4 arm 6, 7.3, 8.3) and the main runs runner (scripts/run_many.py)."""
import csv
import importlib.util
import json
import os
import sys
import types

import pytest

from src.loop_crawler import LoopCrawler
from src.pl_train import model_path, pl_class, select_pairs, store_sites, train_lines
from src.store import ReplaySession, Store, open_store
from tests.test_store import LANG, build_store, row, site  # noqa: F401  (site is a fixture)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pair(src, dst, label, conf=0.9, anchor="link"):
    return dict(src_url=src, dst_url=dst, anchor=anchor, ctx_left="", ctx_right="", attrs={}, src_lid_label=None,
                src_lid_conf=None, label=label, lid_conf=conf, host="", crawl_lang=LANG)


# ---------- training data ----------
def test_pl_class():
    assert pl_class(pair("a", "b", LANG, 0.9), LANG) == LANG
    assert pl_class(pair("a", "b", LANG, 0.5), LANG) == "other"
    assert pl_class(pair("a", "b", "fra_Latn", 0.8), LANG) == "fra_Latn"
    assert pl_class(pair("a", "b", None, None), LANG) == "other"


def test_select_pairs_host_rule():
    recs = [pair("https://www.cc1.org/a", "https://cc1.org/b", LANG),          # kept
            pair("https://cc1.org/a", "https://store.org/b", LANG),            # target in store
            pair("https://m.store.org/a", "https://cc1.org/b", "eng_Latn"),    # source in store (m. stripped)
            pair("https://test.org/a", "https://cc1.org/b", LANG),             # test-bed site of the split
            pair("https://cc2.org/a", "https://cc2.org/b", "eng_Latn"),        # source not a training site
            pair("https://cc1.org/c", "https://cc3.org/d", "eng_Latn")]        # kept
    kept, st = select_pairs(recs, LANG, {"store.org"}, {"test.org"}, {"cc1.org"})
    assert [r["src_url"] for r in kept] == ["https://www.cc1.org/a", "https://cc1.org/c"]
    assert st == dict(pairs=6, kept=2, positives_kept=1, drop_store=2, drop_test_split=1, drop_not_train=1,
                      sites_with_positives=1)
    _, st2 = select_pairs(recs, LANG, {"store.org"})  # no split (dev label): store rule only
    assert st2["kept"] == 4 and st2["drop_not_train"] == 0 and st2["drop_test_split"] == 0


def test_store_sites(tmp_path):
    p = str(tmp_path / "s.sqlite")
    con = open_store(p)
    row(con, "https://www.a.org/", body=b"<html></html>")
    row(con, "https://b.org/x", body=b"<html></html>", kind="onehop")
    con.commit()
    con.close()
    assert store_sites(p) == {"a.org", "b.org"}


def test_train_lines_are_seeded():
    recs = [pair("https://a.org/%d" % i, "https://b.org/%d" % i, LANG if i % 2 else "eng_Latn") for i in range(20)]
    a = train_lines(recs, LANG)
    assert a == train_lines(recs, LANG)
    assert all(x.startswith("__label__") for x in a) and sum(x.startswith("__label__" + LANG + " ") for x in a) == 10


# ---------- PL train script + replay in mode CN ----------
def _pairs(root):
    d = os.path.join(root, LANG)
    os.makedirs(d)
    recs = []
    for i in range(60):
        pos = i % 3 == 0
        recs.append(pair("https://cc%d.org/p%d" % (i % 5, i),
                         "https://cc%d.org/%s/%d" % (i % 5, "xx" if pos else "en", i),
                         LANG if pos else "eng_Latn", anchor=("xxword %d" % i) if pos else ("english page %d" % i)))
    recs.append(pair("http://127.0.0.1/a", "https://cc1.org/x", LANG))  # a store site
    with open(os.path.join(d, "h.pairs.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + "\n")


def test_pl_train_and_replay_cn(site, tmp_path):  # noqa: F811
    seeds, sp, sd = build_store(site, tmp_path, cap=100)
    assert "127.0.0.1" in store_sites(sp)
    pr = str(tmp_path / "pairs")
    _pairs(pr)
    tr = load("e58t", "scripts/train_per_language_scorer.py")
    md = str(tmp_path / "pl")
    meta = tr.main(["--label", LANG, "--pairs-root", pr, "--store-dir", sd, "--out", md, "--split-dir", ""])
    assert meta["host_rule"]["drop_store"] == 1 and meta["host_rule"]["positives_kept"] == 20
    assert meta["split_file"] is None and os.path.exists(model_path(md, LANG))
    assert not os.path.exists(model_path(md, LANG) + ".train.txt")
    meta2 = tr.main(["--label", LANG, "--pairs-root", pr, "--store-dir", sd, "--out", str(tmp_path / "pl2"),
                     "--split-dir", ""])
    assert meta2["sha1"] == meta["sha1"]  # 1 thread, seed 0: same model
    with pytest.raises(SystemExit):
        tr.main(["--label", LANG, "--pairs-root", pr, "--store-dir", sd, "--out", str(tmp_path / "pl3"),
                 "--split-dir", "", "--min-pos", "1000"])
    rep = load("e34r_pl", "scripts/replay.py")
    seeds_l = [l.strip() for l in open(seeds) if l.strip()]
    outs = []
    for k in ("a", "b"):
        sc, info = rep.make_pl(LANG, types.SimpleNamespace(pl_model_dir=md))
        assert info["model_sha1"] == meta["sha1"] and info["host_rule"]["drop_store"] == 1
        out = str(tmp_path / k)
        c = LoopCrawler("CN", LANG, seeds_l, 8, out, scorer=sc, lid_predict=lambda t: (LANG, 0.9), blocklist=[],
                        workers=1, host_interval=0.0, session=ReplaySession(Store(sp)))
        assert c.run() == 8
        recs = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
        assert all("novelty" in r for r in recs[1:])
        outs.append([{k2: v for k2, v in r.items() if k2 != "ts"} for r in recs])
    assert outs[0] == outs[1]
    with pytest.raises(SystemExit):
        rep.make_pl(LANG, types.SimpleNamespace(pl_model_dir=str(tmp_path / "none")))


def test_pl_train_split_keeps_train_sources(site, tmp_path):  # noqa: F811
    _, _, sd = build_store(site, tmp_path, cap=100)
    pr = str(tmp_path / "pairs")
    _pairs(pr)
    spd = tmp_path / "split"
    spd.mkdir()
    (spd / (LANG + ".tsv")).write_text("site\trole\ncc0.org\ttest\ncc1.org\ttrain\ncc2.org\ttrain\n")
    tr = load("e58t2", "scripts/train_per_language_scorer.py")
    meta = tr.main(["--label", LANG, "--pairs-root", pr, "--store-dir", sd, "--out", str(tmp_path / "m"),
                    "--split-dir", str(spd)])
    h = meta["host_rule"]
    assert h["drop_store"] == 1 and h["drop_test_split"] == 12 and h["drop_not_train"] == 24 and h["kept"] == 24


# ---------- JEV labels ----------
def test_jev_arm_open_for_jev_test_labels():
    rep = load("e34r_j", "scripts/replay.py")
    rows = {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")}
    jl = rep.jev_labels()
    # The Jev runs on 40 languages (D37): the replay accepts all 40 test labels (config/jev_labels.tsv + config/jev_labels_ext.tsv)
    assert jl == {l for l, r in rows.items() if r["role"] == "test"}


# ---------- runner ----------
def runner():
    return load("e39r", "scripts/run_many.py")


def test_runner_job_list_main(tmp_path):
    m = runner()
    jobs = m.main(["run", "--dry", "--runs-dir", str(tmp_path / "r")])
    per = {}
    for j in jobs:
        per[j["arm"]] = per.get(j["arm"], 0) + 1
    assert len(jobs) == 190 and per == dict(B=40, ORACLE=40, ZS=40, ZSL=40, JEV=20, PL=10)
    rows = m.panel()
    assert all(rows[j["label"]]["role"] == "test" for j in jobs)
    assert {j["label"] for j in jobs if j["arm"] == "PL"} == {l for l, r in rows.items()
                                                                if r["role"] == "test" and r["data_group"] == "with"}
    assert {j["label"] for j in jobs if j["arm"] == "JEV"} == set(m.jev_labels())
    for j in jobs:
        c = j["steps"][-1][1]
        i = c.index("--")
        assert c[i + 1:i + 4] == ["nice", "-n", "10"] and "--closed-graph" in c
        assert c[c.index("--share") + 1] == "0.1" and c[c.index("--workers") + 1] == "1"
        assert c[c.index("--tag") + 1] == "r1" and c[c.index("--mode") + 1] == "CN"
        assert c[c.index("--min-free-gb") + 1] == "40.0" and c[c.index("--max-rss-gb") + 1] == "3.0"
    zs = next(j for j in jobs if j["arm"] == "ZS")["steps"][-1][1]
    assert zs[zs.index("--zs-model-name") + 1] == "zs_final"
    jv = next(j for j in jobs if j["arm"] == "JEV")
    c = jv["steps"][-1][1]
    assert c[c.index("--jev-cache-dir") + 1] == os.path.join(jv["out"], "jev_cache")
    assert c[c.index("--ledger") + 1].endswith(os.path.join("docs", "costs.csv")) and "--jev-cache-only" not in c
    assert [n for n, _, _ in next(j for j in jobs if j["arm"] == "PL")["steps"]] == ["train", "replay"]


def test_runner_dev_labels_filters_and_resume(tmp_path):
    m = runner()
    rd = str(tmp_path / "r")
    base = ["run", "--dry", "--runs-dir", rd, "--labels", "ike_Cans", "bre_Latn", "--jev-mode", "cache-only"]
    jobs = m.main(base)
    assert len(jobs) == 12 and {j["arm"] for j in jobs} == set(m.ARMS)
    jv = next(j for j in jobs if j["arm"] == "JEV")["steps"][-1][1]
    assert "--jev-cache-only" in jv and jv[jv.index("--ledger") + 1] == os.path.join(rd, "nonpaid_costs.csv")
    assert len(m.main(base + ["--arms", "B", "JEV"])) == 4
    zs = next(j for j in m.main(base + ["--zs-model-name", "auto"]) if j["arm"] == "ZS")["steps"][-1][1]
    assert "--zs-model-name" not in zs
    # Resume: a finished summary (with N_L) makes the job done; the first write (no N_L) does not
    j = next(j for j in jobs if j["arm"] == "B" and j["label"] == "ike_Cans")
    assert j["out"] == os.path.join(rd, "B_seed_cg_s0.1_w1_r1", "ike_Cans")
    os.makedirs(j["out"])
    json.dump(dict(V_final=5, budget=10), open(os.path.join(j["out"], "summary.json"), "w"))
    assert m.read_summary(j["out"]) is None
    json.dump(dict(V_final=5, budget=10, N_L=100), open(os.path.join(j["out"], "summary.json"), "w"))
    assert m.read_summary(j["out"])["V_final"] == 5
    os.makedirs(os.path.join(j["out"], "jev_cache"))
    open(os.path.join(j["out"], "fetches.jsonl"), "w").close()
    m.clear_partial(j["out"])
    assert os.listdir(j["out"]) == ["jev_cache"]
    with pytest.raises(SystemExit):
        m.main(["run", "--dry", "--runs-dir", rd, "--labels", "zzz_Latn"])


STUB = '''import json, os, sys
a = sys.argv[1:]
log, cmd = a[a.index("--log") + 1], a[a.index("--") + 1:]
open(log, "a").write("# start\\n# end rc=0 peak_rss_mb=123 reason=-\\n")
script, args = cmd[1], cmd[2:]
g = lambda k: args[args.index(k) + 1]
if script.endswith("train_per_language_scorer.py"):
    os.makedirs(g("--out"), exist_ok=True)
    json.dump({}, open(os.path.join(g("--out"), "pl_%s_F2.bin.json" % g("--label")), "w"))
    sys.exit(0)
lang, arm = g("--lang"), g("--arm")
out = os.path.join(g("--runs-dir"), (arm if arm == "B" else arm + "-CN") + "_seed_cg_s0.1_w1_r1", lang)
os.makedirs(out, exist_ok=True)
assert not os.path.exists(os.path.join(out, "old.txt"))
s = dict(V_final=7, budget=50, N_L=500, fetches=50, seconds=2.0, digest="x", mode="CN")
if arm == "JEV":
    assert os.path.exists(os.path.join(g("--jev-cache-dir"), lang + ".jsonl")) and "--jev-cache-only" in args
    s["jev"] = dict(usd=0.0, judgments=0, cache_hits=3)
json.dump(s, open(os.path.join(out, "summary.json"), "w"))
'''


def test_runner_run_and_summary(tmp_path):
    """Run loop with a stub for watchdog + job: train and replay steps, cleared partial dirs, JEV seed cache, resume
    skip, summary TSV/JSON."""
    m = runner()
    rd = str(tmp_path / "r")
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    seed = tmp_path / "seedcache"
    seed.mkdir()
    (seed / "ike_Cans.jsonl").write_text("{}\n")
    args = ["--runs-dir", rd, "--labels", "ike_Cans", "--jev-mode", "cache-only", "--store-dir", str(tmp_path),
            "--seeds-dir", str(tmp_path), "--jev-seed-cache", str(seed)]
    with pytest.raises(SystemExit):  # no store and seed file yet
        m.main(["run", "--poll", "0.05"] + args)
    (tmp_path / "ike_Cans.sqlite").write_text("")
    (tmp_path / "ike_Cans.txt").write_text("https://a.org/\n")
    part = os.path.join(rd, "ORACLE-CN_seed_cg_s0.1_w1_r1", "ike_Cans")
    os.makedirs(part)
    open(os.path.join(part, "old.txt"), "w").close()  # an unfinished run: cleared before the start
    orig = m._wd
    m._wd = lambda a, log: [sys.executable, str(stub), "--log", log, "--"]
    try:
        assert m.main(["run", "--parallel", "2", "--poll", "0.05"] + args) == 0
        ev = [json.loads(l) for l in open(os.path.join(rd, "run_state.jsonl"))]
        assert sum(e["event"] == "done" for e in ev) == 6 and sum(e["event"] == "start" for e in ev) == 6
        assert m.main(["run", "--parallel", "2", "--poll", "0.05"] + args) == 0  # all done: nothing starts
        ev = [json.loads(l) for l in open(os.path.join(rd, "run_state.jsonl"))]
        assert sum(e["event"] == "start" for e in ev) == 6
    finally:
        m._wd = orig
    rows = m.main(["summary", "--out", str(tmp_path / "sum")] + args)
    assert len(rows) == 6 and all(r["V_final"] == 7 and r["status"] == "done" for r in rows)
    pl = next(r for r in rows if r["arm"] == "PL")
    assert pl["peak_rss_mb"] == 123 and pl["pl_train_peak_rss_mb"] == 123
    assert len(list(csv.DictReader(open(str(tmp_path / "sum.tsv")), delimiter="\t"))) == 6
    assert json.load(open(str(tmp_path / "sum.json")))["v_wide"]["ike_Cans"]["JEV"] == 7
