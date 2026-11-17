"""Zero-shot GBM arms in the loop crawler. ZS (fixed) and ZSL (refit during the crawl). Fake GlotLID, no network."""
import hashlib
import json
import math
import os

import numpy as np
import pytest

from src import zeroshot as Z
from src.loop_crawler import LoopCrawler
from src.store import ClosedGraph, ReplaySession, Store
from src.urlnorm import normalize_url
from src.zs_scorer import OnlineZeroShotScorer, ZeroShotScorer, ZSError, gbm
from tests.test_store import build_store, site  # noqa: F401  (site is a fixture)

LANG = "xxx_Latn"


class FakeLid:
    """GlotLID stand-in: predict(list, k) -> (labels, probs). The answer depends on the text only."""

    def __init__(self):
        self.calls = 0

    def predict(self, texts, k=100):
        assert isinstance(texts, list) and all("\n" not in t for t in texts)
        self.calls += 1
        ls, ps = [], []
        for t in texts:
            v = int(hashlib.sha1(t.encode()).hexdigest(), 16) % 100 / 100.0
            if v > 0.5:
                ls.append(["__label__" + LANG, "__label__eng_Latn"])
                ps.append(np.array([0.5 + v / 2, 0.5 - v / 2]))
            else:
                ls.append(["__label__eng_Latn", "__label__" + LANG])
                ps.append(np.array([1 - v / 2, v / 2]))
        return ls, ps


def page_lid(text):
    """Page label by text hash: about half of the pages are in L."""
    h = int(hashlib.sha1(text.encode()).hexdigest(), 16)
    return (LANG, 0.9) if h % 2 else ("eng_Latn", 0.95)


class RecModel:
    """Fake fitted model: score = mean of the row (ordered, deterministic). Logs the rows of each call."""

    def __init__(self):
        self.calls = []

    def predict_proba(self, X):
        self.calls.append(np.array(X))
        s = 1 / (1 + np.exp(-X.mean(axis=1)))
        return np.stack([1 - s, s], axis=1)


def crawl(seeds, out, budget, scorer, session, link_filter=None, lid=page_lid, mode="C"):
    seeds = [l.strip() for l in open(seeds) if l.strip()]
    c = LoopCrawler(mode, LANG, seeds, budget, out, scorer=scorer, lid_predict=lid, blocklist=[], workers=1,
                    host_interval=0.0, session=session, link_filter=link_filter)
    n = c.run()
    recs = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    for r in recs:
        r.pop("ts")
    links = [json.loads(l) for l in open(os.path.join(out, "links.jsonl"))]
    return n, recs, links, c


# ---------- features at link time ----------
def test_features_equal_offline_path():
    """The crawler-side features equal the offline the first zero-shot runs / the feature-set check code path (src.zeroshot functions)."""
    lid = FakeLid()
    sc = ZeroShotScorer(None, "bre_Latn", lid)
    r = dict(src_url="https://br.example.org/br/a", dst_url="https://example.org/de/x", anchor="  Pennad  nevez ",
             ctx_left="a b", ctx_right="", attrs={"hreflang": "br"}, src_lid_label="bre_Latn", src_lid_conf=0.8,
             src_n_extracted=17)
    x = sc.features([r])[0]
    d = {}
    for p, t in (("a", "Pennad nevez"), ("c", "a b")):
        ls, ps = lid.predict([t])
        d.update(Z.lid_feats(p, [l[9:] for l in ls[0]], ps[0], "bre_Latn"))
    d.update(Z.src_feats("bre_Latn", 0.8, "bre_Latn"))
    d.update(Z.url_feats(r["dst_url"], r["src_url"], Z.l_codes("bre_Latn"), r["attrs"]))
    d.update(Z.other_feats(r, version="v2"))
    assert len(x) == 25 == len(Z.FEATURES_V2)
    assert np.allclose(x, [d[k] for k in Z.FEATURES_V2])
    assert x[Z.FEATURES_V2.index("src_n_extracted")] == pytest.approx(math.log1p(17))
    e = sc.features([dict(r, anchor="", ctx_left=None, ctx_right=None)])[0]  # empty text: no GlotLID call
    assert e[Z.FEATURES_V2.index("a_empty")] == 1 and e[Z.FEATURES_V2.index("a_logrank")] == pytest.approx(math.log(2))


def test_missing_link_count_is_an_error():
    sc = ZeroShotScorer(RecModel(), LANG, FakeLid())
    with pytest.raises(ZSError):
        sc.score_many([dict(src_url="http://a.org/", dst_url="http://a.org/x", anchor="x")])
    assert ZSError.fatal


def test_link_count_needs_batch_scorer(tmp_path):
    class NoBatch:
        link_count = True

        def __call__(self, rec):
            return 0.0
    with pytest.raises(ValueError):
        LoopCrawler("C", LANG, ["http://a.org/"], 1, str(tmp_path / "o"), scorer=NoBatch(), lid_predict=page_lid,
                    blocklist=[])


def test_count_is_complete_before_first_score(site, tmp_path):  # noqa: F811
    """Each score_many call holds the links of one page, all with the full count of that page, and the count
    equals the in-scope links of the page (no filter: = n_links)."""
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    m = RecModel()
    sc = ZeroShotScorer(m, LANG, FakeLid())
    n, recs, links, _ = crawl(seeds, str(tmp_path / "zs"), 10, sc, ReplaySession(Store(sp)))
    assert n == 10 and m.calls
    j = Z.FEATURES_V2.index("src_n_extracted")
    by_src = {}
    for l in links:
        by_src.setdefault(l["src_fetch_idx"], 0)
        by_src[l["src_fetch_idx"]] += 1
    counts = [int(round(math.expm1(c[0, j]))) for c in m.calls]
    for c in m.calls:
        assert len(set(c[:, j].tolist())) == 1  # one page per call
    with_links = [r for r in recs if r.get("n_extracted")]
    assert all(r["n_extracted"] == r["n_links"] == by_src[r["fetch_idx"]] for r in with_links)
    assert set(counts) <= {r["n_extracted"] for r in with_links}
    assert sc.n_links == sum(len(c) for c in m.calls)


def test_count_with_closed_graph_is_before_the_filter(site, tmp_path):  # noqa: F811
    """Closed graph: n_links counts the kept links; n_extracted counts all in-scope links (what the live crawler
    sees, as in the training logs)."""
    seeds, sp, _ = build_store(site, tmp_path, cap=3)
    st = Store(sp)
    sc = ZeroShotScorer(RecModel(), LANG, FakeLid())
    _, recs, _, _ = crawl(seeds, str(tmp_path / "cg"), 20, sc, ReplaySession(st),
                          link_filter=ClosedGraph(st, "LRLCrawlResearch/0.1 (test)"))
    with_links = [r for r in recs if "n_extracted" in r]
    assert with_links and all(r["n_extracted"] >= r["n_links"] for r in with_links)
    assert any(r["n_extracted"] > r["n_links"] for r in with_links)


def test_other_arms_keep_their_fetch_record(site, tmp_path):  # noqa: F811
    """Only a link_count scorer adds n_extracted: the digests of B, ORACLE and JEV runs do not change."""
    from src.loop_crawler import ConstantScorer
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    _, recs, _, _ = crawl(seeds, str(tmp_path / "c"), 6, ConstantScorer(0.3), ReplaySession(Store(sp)))
    assert not any("n_extracted" in r for r in recs)


# ---------- ZSL: no look-ahead ----------
def _base(n=300, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 25)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(np.int8)
    return X, y


class LogModel:
    """Make_model stand-in: records the training set of each refit; scores like RecModel."""
    fits = []

    def fit(self, X, y, sample_weight=None):
        LogModel.fits.append((len(y), int(np.sum(sample_weight != 1)), np.array(X[-1])))
        self.n_iter_ = 1
        return self

    def predict_proba(self, X):
        return RecModel().predict_proba(X)


def _rec(dst, n=3):
    return dict(src_url="http://a.org/", dst_url=dst, anchor="x", ctx_left="", ctx_right="", src_n_extracted=n)


def test_label_enters_training_only_after_the_fetch():
    LogModel.fits = []
    bX, by = _base()
    sc = OnlineZeroShotScorer(RecModel(), LANG, FakeLid(), bX, by, k=1, weight=3.0, make_model=LogModel)
    sc.score_many([_rec("http://a.org/x"), _rec("http://a.org/y")])
    sc.observe(normalize_url("http://a.org/other"), dict(lid_label=LANG, lid_conf=0.9))  # fetch 1: not a target
    assert LogModel.fits[-1][:2] == (300, 0)  # refit without crawl pairs: the labels of x and y are not known
    sc.observe(normalize_url("http://a.org/x"), dict(lid_label=LANG, lid_conf=0.9))      # fetch 2: x
    assert LogModel.fits[-1][:2] == (301, 1) and sc.pairs_y == [1] and sc.pairs_at == [2]
    sc.observe(normalize_url("http://a.org/y"), dict(lid_label=None, lid_conf=None))     # no text: no label, no pair
    assert LogModel.fits[-1][:2] == (301, 1) and normalize_url("http://a.org/y") not in sc.pending
    assert [u["at_fetch"] for u in sc.updates] == [1, 2, 3]
    assert all(u["max_label_fetch"] <= u["at_fetch"] for u in sc.updates)


def test_low_confidence_is_negative_and_refit_every_k():
    LogModel.fits = []
    bX, by = _base()
    sc = OnlineZeroShotScorer(RecModel(), LANG, FakeLid(), bX, by, k=3, weight=2.0, make_model=LogModel)
    sc.score_many([_rec("http://a.org/x")])
    for i, u in enumerate(["http://a.org/x", "http://a.org/1", "http://a.org/2", "http://a.org/3"]):
        sc.observe(normalize_url(u), dict(lid_label=LANG, lid_conf=0.5))
    assert sc.pairs_y == [0] and len(sc.updates) == 1 and sc.updates[0]["at_fetch"] == 3


def test_zsl_in_crawl_no_lookahead(site, tmp_path):  # noqa: F811
    """In a replay, every refit uses only pairs whose target was fetched at or before the refit, and the pair label
    is the label of that fetch."""
    LogModel.fits = []
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    bX, by = _base()
    sc = OnlineZeroShotScorer(RecModel(), LANG, FakeLid(), bX, by, k=2, weight=2.0, make_model=LogModel)
    n, recs, _, _ = crawl(seeds, str(tmp_path / "zsl"), 12, sc, ReplaySession(Store(sp)))
    assert sc.n_fetches == n == len(recs)
    assert [u["at_fetch"] for u in sc.updates] == list(range(2, n + 1, 2))
    lab = {r["fetch_idx"]: int(r["lid_label"] == LANG and r["lid_conf"] >= 0.7) for r in recs if r["lid_label"]}
    for at, y in zip(sc.pairs_at, sc.pairs_y):
        assert lab[at] == y  # the pair label is the label of fetch number `at`
    for u in sc.updates:
        assert u["pairs_all"] == sum(1 for a in sc.pairs_at if a <= u["at_fetch"])
    assert sc.pairs_y  # the crawl made pairs


# ---------- determinism ----------
def _zsl(sp, out, seeds):
    bX, by = _base()
    base = gbm().set_params(max_iter=20).fit(bX, by)
    sc = OnlineZeroShotScorer(base, LANG, FakeLid(), bX, by, k=3, weight=5.0, cap=8,
                              make_model=lambda: gbm().set_params(max_iter=20))
    _, recs, _, _ = crawl(seeds, out, 12, sc, ReplaySession(Store(sp)))
    return recs, [{k: v for k, v in u.items() if k != "seconds"} for u in sc.updates]


def test_zsl_replay_is_deterministic(site, tmp_path):  # noqa: F811
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    r1, u1 = _zsl(sp, str(tmp_path / "a"), seeds)
    r2, u2 = _zsl(sp, str(tmp_path / "b"), seeds)
    assert r1 == r2 and u1 == u2 and len(u1) == 4
    assert any(u["pairs_all"] > u["pairs_used"] for u in u1)  # the seeded cap sample was used


# ---------- crawler mode CN (D21 check) ----------
def test_zs_runs_in_mode_cn(site, tmp_path):  # noqa: F811
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    seeds_l = [l.strip() for l in open(seeds) if l.strip()]
    sc = ZeroShotScorer(RecModel(), LANG, FakeLid())
    c = LoopCrawler("CN", LANG, seeds_l, 8, str(tmp_path / "cn"), scorer=sc, lid_predict=page_lid, blocklist=[],
                    workers=1, host_interval=0.0, session=ReplaySession(Store(sp)))
    assert c.run() == 8 and sc.n_links > 0
    recs = [json.loads(l) for l in open(str(tmp_path / "cn" / "fetches.jsonl"))]
    assert all("novelty" in r for r in recs[1:])


def test_jev_cache_only_never_calls_the_api(site, tmp_path):  # noqa: F811
    """A cache-only JEV run gives the same fetches as the run that filled the cache; an empty cache stops the run."""
    import importlib.util
    from src.jev_scorer import JevError
    from tests.test_jev_arm import ScoreSession, mk
    spec = importlib.util.spec_from_file_location("e34r", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                       "replay.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    sc1, _ = mk(tmp_path, ScoreSession())
    _, f1, _, _ = crawl(seeds, str(tmp_path / "j1"), 10, sc1, ReplaySession(Store(sp)), mode="CN")
    assert sc1.n_judged > 0
    sc2, g2 = mk(tmp_path, m.CacheOnlySession(), name="g2")
    _, f2, _, _ = crawl(seeds, str(tmp_path / "j2"), 10, sc2, ReplaySession(Store(sp)), mode="CN")
    assert f1 == f2 and g2.usd == 0.0 and sc2.n_judged == 0 and m.CacheOnlySession.n_posts == 0
    os.remove(str(tmp_path / "cache.jsonl"))
    sc3, _ = mk(tmp_path, m.CacheOnlySession(), name="g3")
    with pytest.raises(JevError):
        crawl(seeds, str(tmp_path / "j3"), 10, sc3, ReplaySession(Store(sp)), mode="CN")
    assert m.CacheOnlySession.n_posts == 1
