"""Simple-rule arms R1, R2 (design 6.4 arms 7, 8) and the ZSL seed option."""
import os

import numpy as np
import pytest

from src import zeroshot as Z
from src.rule_scorer import RuleScorer
from src.store import ReplaySession, Store
from src.zs_scorer import OnlineZeroShotScorer
from tests.test_pl_arm import runner
from tests.test_store import build_store, site  # noqa: F401  (site is a fixture)
from tests.test_zs_arm import LANG, FakeLid, LogModel, RecModel, _base, _rec, crawl


def _lr(dst, lab, conf, src="http://a.org/p"):
    return dict(src_url=src, dst_url=dst, anchor="x", src_lid_label=lab, src_lid_conf=conf)


def test_r1_is_src_conf_L():
    sc = RuleScorer("R1", "bre_Latn")
    recs = [_lr("http://a.org/x", "bre_Latn", 0.9), _lr("http://a.org/br/x", "bre_Latn", 0.4),
            _lr("http://a.org/br/y", "fra_Latn", 0.99), _lr("http://a.org/z", None, None)]
    assert sc.score_many(recs) == [0.9, 0.4, 0.0, 0.0]  # no 0.7 limit; other label or no label: 0
    want = [Z.src_feats(r["src_lid_label"], r["src_lid_conf"], "bre_Latn")["src_conf_L"] for r in recs]
    assert sc.score_many(recs) == want
    assert sc.report()["links_scored"] == 8


def test_r2_is_tag_first_then_conf():
    sc = RuleScorer("R2", "bre_Latn")
    recs = [_lr("http://a.org/x", "bre_Latn", 0.9),        # no tag: 0.9
            _lr("http://a.org/br/x", "fra_Latn", 0.99),    # tag br, source not L: 1.0
            _lr("http://br.a.org/x", "bre_Latn", 0.5),     # subdomain tag, source L: 1.5
            _lr("http://a.org/fr/x", "bre_Latn", 0.6)]     # tag of another language: 0.6
    s = sc.score_many(recs)
    assert s == pytest.approx([0.9, 1.0, 1.5, 0.6])
    codes = Z.l_codes("bre_Latn")
    assert [Z.url_feats(r["dst_url"], r["src_url"], codes)["u_tag_is_L"] for r in recs] == [0, 1, 1, 0]
    assert sorted(range(4), key=lambda i: -s[i]) == [2, 1, 0, 3]
    assert sc.report()["links_tag_L"] == 2
    with pytest.raises(ValueError):
        RuleScorer("R3", "bre_Latn")


def test_rule_arm_in_the_crawler(site, tmp_path):  # noqa: F811
    """The rule scorer runs through score_many in mode CN; replays are deterministic."""
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    runs = []
    for i in range(2):
        sc = RuleScorer("R2", LANG)
        n, recs, links, _ = crawl(seeds, str(tmp_path / ("r%d" % i)), 10, sc, ReplaySession(Store(sp)), mode="CN")
        runs.append(recs)
        assert n == 10 and sc.n_links > 0
    assert runs[0] == runs[1]
    assert not any("n_extracted" in r for r in runs[0])  # no link count: fetch records as for ORACLE and JEV


def test_zsl_seed_sets_gbm_random_state():
    bX, by = _base()
    for seed in (0, 1, 2):
        sc = OnlineZeroShotScorer(RecModel(), LANG, FakeLid(), bX, by, seed=seed)
        assert sc.make_model().random_state == seed and sc.report()["seed"] == seed


def test_zsl_seed_0_sample_equals_e39():
    """Seed 0 gives the sample of the main runs code (rng seed = refit number)."""
    bX, by = _base()
    picked = {}
    for seed in (0, 1):
        LogModel.fits = []
        sc = OnlineZeroShotScorer(RecModel(), LANG, FakeLid(), bX, by, k=4, cap=2, make_model=LogModel, seed=seed)
        rows = [_rec("http://a.org/%d" % i, n=i + 1) for i in range(4)]
        sc.score_many(rows)
        from src.urlnorm import normalize_url
        for r in rows:
            sc.observe(normalize_url(r["dst_url"]), dict(lid_label=LANG, lid_conf=0.9))
        picked[seed] = LogModel.fits[-1][2]
    idx0 = np.sort(np.random.default_rng(0).choice(4, size=2, replace=False))
    assert np.allclose(picked[0], np.stack(sc.pairs_X)[idx0[-1]])
    idx1 = np.sort(np.random.default_rng(1000000).choice(4, size=2, replace=False))
    assert np.allclose(picked[1], np.stack(sc.pairs_X)[idx1[-1]])


def test_runner_rule_arms_and_zsl_seed(tmp_path):
    m = runner()
    rd = str(tmp_path / "r")
    jobs = m.main(["run", "--dry", "--runs-dir", rd, "--arms", "R1", "R2"])
    assert len(jobs) == 80 and {j["arm"] for j in jobs} == {"R1", "R2"}
    j = next(j for j in jobs if j["arm"] == "R2")
    assert j["out"] == os.path.join(rd, "R2-CN_seed_cg_s0.1_w1_r1", j["label"])
    c = j["steps"][-1][1]
    assert c[c.index("--arm") + 1] == "R2" and "--zs-model-dir" not in c
    jobs = m.main(["run", "--dry", "--runs-dir", rd, "--arms", "ZSL", "--zsl-seed", "2", "--tag", "zseed2"])
    assert len(jobs) == 40
    c = jobs[0]["steps"][-1][1]
    assert c[c.index("--zsl-seed") + 1] == "2" and jobs[0]["out"].startswith(os.path.join(rd, "ZSL-CN_seed_cg_s0.1_w1_zseed2"))
    c = m.main(["run", "--dry", "--runs-dir", rd, "--arms", "ZSL"])[0]["steps"][-1][1]
    assert "--zsl-seed" not in c  # seed 0: same command as the main runs
