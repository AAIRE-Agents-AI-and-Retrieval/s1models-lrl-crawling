"""The Decider runs step 3: the local pplx-decider server (src/decider_server.py) with the fake Decider only.
CPU only, no weights, no torch. The only socket is the loopback server of the test."""
import json
import random
import threading

import pytest
import requests

from src import costguard
from src import decider_server as D
from src import opendm_scorer as O
from src.jev_scorer import JevScorer, cache_key, link_state
from tests.test_jev_scorer import FakeResp
from tests.test_loop import run, site  # noqa: F401  (site is a fixture)

NAMES = {"fra_Latn": "French", "bre_Latn": "Breton", "eng_Latn": "English"}


def rec(i, src_label="fra_Latn"):
    return dict(dst_url="https://x.org/p%d.html" % i, src_url="https://x.org/s%d" % (i % 3), anchor="a%d" % i,
                ctx_left="left %d" % i, ctx_right="right", src_lid_label=src_label)


def items(n, label="bre_Latn"):
    return [O.item("Breton", "Latin", link_state(rec(i), 2, NAMES)) for i in range(n)]


def start(max_batch=64, max_chars=120000, max_wait_ms=5.0, margin="logits", dec=None):
    dec = dec or D.FakeDecider()
    eng = D.Engine(dec, D.FAKE_TEMPERATURE, max_batch=max_batch, max_chars=max_chars, max_wait_ms=max_wait_ms,
                   margin=margin)
    info = {"server_id": "test", "model": O.PPLX_MODEL, "fake": True, "temperature": D.FAKE_TEMPERATURE}
    srv = D.serve(eng, info, "127.0.0.1", 0)
    return srv, eng, dec, "http://127.0.0.1:%d/" % srv.server_address[1]


@pytest.fixture
def server():
    srv, eng, dec, url = start()
    yield srv, eng, dec, url
    srv.shutdown()


def post(url, its, model=O.PPLX_MODEL):
    s = requests.Session()
    s.trust_env = False
    return s.post(url, json={"model": model, "items": its}, timeout=30)


def test_parse_margin_forms():
    T = 1.382
    m = 2.5
    p = D.sigmoid(m / T)
    assert D.parse_margin({"q": {"true": 3.0, "false": 0.5}}, p, T) == pytest.approx(m)
    assert D.parse_margin({"answers": {"q": {"noul": {"true": 3.0, "false": 0.5}}}}, p, T) == pytest.approx(m)
    assert D.parse_margin({"q": [3.0, 0.5]}, p, T) == pytest.approx(m)       # pair, order true/false
    assert D.parse_margin({"q": [0.5, 3.0]}, p, T) == pytest.approx(m)       # pair, order false/true: p decides
    assert D.parse_margin({"q": [[0.5, 3.0]]}, p, T) == pytest.approx(m)
    assert D.parse_margin({"q": 2.5}, p, T) == pytest.approx(m)              # one number = the margin
    assert D.parse_margin({"q": [3.0, 0.5]}, 0.5, T) is None                 # does not fit p: unknown
    assert D.parse_margin({"q": "x"}, p, T) is None
    assert D.parse_margin({"q": [1.0, 2.0, 3.0]}, p, T) is None


def test_fake_decider_card_interface():
    dec = D.FakeDecider()
    reqs = [D.card_request(it) for it in items(3)]
    one = dec.decide(reqs[0])
    assert set(one) == {"answers", "usage"} and 0 < one["answers"]["q"]["noul"] < 1
    lst = dec.decide(reqs)
    assert [r["answers"]["q"]["noul"] for r in lst] == [dec.decide(r)["answers"]["q"]["noul"] for r in reqs]
    lg = dec.logits(reqs)
    for r, x in zip(lst, lg):  # decide applies the temperature once
        assert r["answers"]["q"]["noul"] == pytest.approx(D.sigmoid((x["q"]["true"] - x["q"]["false"]) / 1.382))


def test_card_request_is_the_jev_question():
    it = items(1)[0]
    r = D.card_request(it)
    assert r["state"] == it["state"]
    assert r["questions"] == {"q": {"type": "noul", "instructions": it["question"],
                                    "criteria": {"true": it["true"], "false": it["false"]}}}
    assert "`link_url`" in it["question"]  # JEV wording with {path} = the state path of the link URL


def test_server_batch_invariance_alone_batched_concurrent_shuffled():
    its = items(40)
    srv, _, _, url = start(max_batch=64)
    try:
        whole = post(url, its).json()
        alone = [post(url, [it]).json() for it in its]
        order = list(range(40))
        random.Random(3).shuffle(order)
        shuf = post(url, [its[i] for i in order]).json()
        conc = [None] * 40

        def one(i):
            conc[i] = post(url, [its[i]]).json()
        ts = [threading.Thread(target=one, args=(i,)) for i in order]
        [t.start() for t in ts]
        [t.join() for t in ts]
    finally:
        srv.shutdown()
    srv2, _, _, url2 = start(max_batch=3, max_chars=2000)  # other GPU batch composition
    try:
        small = post(url2, its).json()
    finally:
        srv2.shutdown()
    p, m = whole["p_true"], whole["margin"]
    assert len(p) == 40 and all(x is not None for x in m)
    assert [a["p_true"][0] for a in alone] == p and [a["margin"][0] for a in alone] == m
    assert [c["p_true"][0] for c in conc] == p and [c["margin"][0] for c in conc] == m
    assert [shuf["p_true"][order.index(i)] for i in range(40)] == p
    assert [shuf["margin"][order.index(i)] for i in range(40)] == m
    assert small == whole
    for pi, mi in zip(p, m):
        assert pi == pytest.approx(D.sigmoid(mi / D.FAKE_TEMPERATURE))


def test_micro_batching_merges_concurrent_requests_and_caps():
    dec = D.FakeDecider(delay_per_batch=0.05)
    srv, eng, _, url = start(max_batch=8, max_wait_ms=300, dec=dec)
    try:
        its = items(12)
        ts = [threading.Thread(target=post, args=(url, [it])) for it in its]
        [t.start() for t in ts]
        [t.join() for t in ts]
        st = eng.stats()
    finally:
        srv.shutdown()
    assert sum(dec.calls) == 12 and max(dec.calls) > 1 and max(dec.calls) <= 8  # merged, capped
    assert st["judgments"] == 12 and st["requests"] == 12 and st["gpu_batches"] == len(dec.calls)
    # Character cap: every item alone
    dec2 = D.FakeDecider()
    srv2, _, _, url2 = start(max_batch=64, max_chars=10, dec=dec2)
    try:
        post(url2, items(5))
    finally:
        srv2.shutdown()
    assert dec2.calls == [1] * 5


def test_health_stats_model_check_and_errors(server):
    _, _, _, url = server
    s = requests.Session()
    s.trust_env = False
    h = s.get(url + "health", timeout=5).json()
    assert h["ok"] and h["server_id"] == "test" and h["model"] == O.PPLX_MODEL
    assert post(url, items(2), model="other/model").status_code == 400
    assert post(url, [{"question": "x"}]).status_code == 400
    assert post(url, []).json() == {"p_true": [], "margin": []}
    post(url, items(3))
    st = s.get(url + "stats", timeout=5).json()
    assert st["judgments"] == 3 and st["temperature"] == D.FAKE_TEMPERATURE and st["margin_missing"] == 0
    assert sum(st["hist"].values()) == st["gpu_batches"] and st["peak_gpu_bytes"] is None


def test_engine_error_is_http_500_and_fatal_in_the_backend(tmp_path, monkeypatch):
    class Broken(D.FakeDecider):
        def decide(self, requests, **kw):
            raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr("time.sleep", lambda x: None)
    srv, _, _, url = start(dec=Broken())
    try:
        assert post(url, items(1)).status_code == 500
        be = O.PplxBackend(url=url, retries=1)
        sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"), backend=be, names=NAMES)
        with pytest.raises(O.OpenDMError):
            sc.score([rec(1)])
    finally:
        srv.shutdown()


def test_scorer_through_server_writes_margin_and_threads_do_not_change_scores(server, tmp_path):
    _, _, _, url = server
    recs = [rec(i) for i in range(30)]
    be = O.PplxBackend(url=url, server_id="gpu0")
    assert be.batch_size == 256 and be.session.trust_env is False  # default: all links of a page, no proxy
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "a.jsonl"), backend=be, names=NAMES)
    ps = sc.score(recs)
    assert be.n_requests == 1
    lines = [json.loads(l) for l in open(str(tmp_path / "a.jsonl"))]
    assert [l["p"] for l in lines] == ps and all(isinstance(l["margin"], float) for l in lines)
    assert {l["m"] for l in lines} == {O.PPLX_MODEL + "@pplx:gpu0"}
    for l in lines:
        assert l["p"] == pytest.approx(D.sigmoid(l["margin"] / D.FAKE_TEMPERATURE))
    # Chunks of 4, 8 at a time: same scores, same cache lines (index order)
    be2 = O.PplxBackend(url=url, server_id="gpu0", batch_size=4, threads=8)
    sc2 = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "b.jsonl"), backend=be2, names=NAMES)
    assert sc2.score(recs) == ps and be2.n_requests == 8
    assert open(str(tmp_path / "a.jsonl")).read() == open(str(tmp_path / "b.jsonl")).read()
    # The cache reader keeps p only: a rerun reads the margin lines
    sc3 = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "a.jsonl"), backend=be2, names=NAMES)
    n = be2.n_requests
    assert sc3.score(recs) == ps and be2.n_requests == n and sc3.n_hits == 30


def test_backend_without_margin_field_and_bad_margin(tmp_path):
    class S:
        def __init__(self, extra):
            self.extra = extra

        def post(self, url, json=None, **kw):
            d = {"p_true": [0.5] * len(json["items"])}
            d.update(self.extra)
            return FakeResp(200, d)
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"),
                        backend=O.PplxBackend(url="http://h.test/", session=S({})))
    assert sc.score([rec(1)]) == [0.5]
    assert "margin" not in json.loads(open(str(tmp_path / "c.jsonl")).read())
    for bad in ({"margin": ["x"]}, {"margin": [1.0, 2.0]}, {"margin": [float("inf")]}):
        with pytest.raises(O.OpenDMError):
            O.PplxBackend(url="http://h.test/", session=S(bad), retries=0).p_true(items(1))


def test_opendm_cache_key_equals_jev_v2_key(tmp_path, server):
    """(c): the OPENDM cache key is exactly the JEV v2 key, so the labels compare link by link with the main runs JEV."""
    _, _, _, url = server
    recs = [rec(i, src) for i, src in enumerate(["fra_Latn", "bre_Latn", "eng_Latn", "xyz_Latn", None] * 2)]

    class FakeJev:
        def post(self, url, json=None, **kw):
            ans = {q: {"type": "noul", "noul": 0.5} for q in json["questions"]}
            return FakeResp(200, {"model": "jev", "answers": ans, "usage": {"input_tokens": 1, "output_tokens": 1}})
    g = costguard.Guard("T", "typesafe", "jev", run_cap=1.0, ledger=str(tmp_path / "c.csv"))
    jev = JevScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "jev.jsonl"), g, key="k", session=FakeJev(),
                    state_version=2, names=NAMES)
    od = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "od.jsonl"),
                        backend=O.PplxBackend(url=url), names=NAMES)
    jev.score(recs)
    od.score(recs)
    kj = [json.loads(l)["k"] for l in open(str(tmp_path / "jev.jsonl"))]
    ko = [json.loads(l)["k"] for l in open(str(tmp_path / "od.jsonl"))]
    want = [cache_key("bre_Latn", link_state(r, 2, NAMES), 2) for r in recs]
    assert ko == kj == want and len(set(want)) == len(recs)
    # The main runs JEV cache file answers an OPENDM scorer for the same links (same key space)
    od2 = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "jev.jsonl"),
                         backend=O.PplxBackend(url="http://never.invalid/"), names=NAMES)
    assert od2.score(recs) == [0.5] * len(recs) and od2.n_judged == 0


def test_loop_crawl_through_server_then_cache_only_rerun_same_order(site, tmp_path, server):  # noqa: F811
    _, _, _, url = server

    class CacheOnly:
        def post(self, url, json=None, **kw):
            raise AssertionError("cache miss in the cache-only rerun")
    cache = str(tmp_path / "c.jsonl")
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", cache, backend=O.PplxBackend(url=url, server_id="t"))
    _, n, f1, _, _ = run("C", site, tmp_path, 10, scorer=sc, name="r1")
    sc2 = O.OpenDMScorer("bre_Latn", "Breton", "Latin", cache,
                         backend=O.PplxBackend(url="http://never.invalid/", session=CacheOnly()))
    _, n2, f2, _, _ = run("C", site, tmp_path, 10, scorer=sc2, name="r2")
    assert n == n2 == 10 and sc.n_judged > 0 and sc2.n_judged == 0
    assert [f["url"] for f in f1] == [f["url"] for f in f2]


def test_build_fake_and_main_args():
    a = D.parser().parse_args(["--fake", "--server-id", "x", "--port", "0"])
    eng, info = D.build(a)
    assert info["fake"] and info["temperature"] == D.FAKE_TEMPERATURE and info["server_id"] == "x"
    assert eng.max_batch == 64 and eng.margin == "logits"
    with pytest.raises(SystemExit):
        D.build(D.parser().parse_args(["--server-id", "x"]))  # no --model-dir and no --fake


def test_find_temperature(tmp_path):
    (tmp_path / "decision_config.json").write_text(json.dumps({"calibration": {"temperature": 1.382}}))
    assert D.find_temperature(str(tmp_path)) == 1.382
    assert D.find_temperature(str(tmp_path / "none")) is None


def test_margin_none_mode_skips_logits():
    class NoLogits(D.FakeDecider):
        def logits(self, requests, **kw):
            raise AssertionError("logits called")
    srv, _, _, url = start(margin="none", dec=NoLogits())
    try:
        r = post(url, items(3)).json()
    finally:
        srv.shutdown()
    assert r["margin"] == [None] * 3 and len(r["p_true"]) == 3


def test_bench_client_with_fake_server(server, tmp_path):
    from src import decider_bench as B
    _, _, _, url = server
    links = tmp_path / "links.jsonl"
    with open(str(links), "w") as f:
        for i in list(range(20)) + [3, 4]:  # duplicates count once
            f.write(json.dumps(rec(i)) + "\n")
    out = tmp_path / "bench.json"
    B.main(["--url", url, "--links", str(links), "--label", "bre_Latn", "--n", "15", "--batches", "1,4,16",
            "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["n"] == 15 and set(r["batches"]) == {"1", "4", "16"}
    assert all(v["max_abs_dp_vs_batch_1"] == 0 for v in r["batches"].values())  # fake: no composition effect
    assert r["margin_known"] == 15 and r["temperature"] == D.FAKE_TEMPERATURE
    assert r["max_abs_p_minus_sigmoid_margin_over_T"] < 1e-12 < r["max_abs_p_minus_sigmoid_margin"]
    assert 0 <= r["tie_share"] <= 1 and r["distinct_p_margin"] >= r["distinct_p"]


def test_check_manifest(tmp_path):
    import hashlib
    (tmp_path / "a.bin").write_bytes(b"abc")
    (tmp_path / "b.bin").write_bytes(b"xyz")
    h = hashlib.sha256(b"abc").hexdigest()
    (tmp_path / "release-manifest.json").write_text(json.dumps(
        {"files": [{"path": "a.bin", "sha256": h}, {"path": "b.bin", "sha256": h}, {"path": "c.bin", "sha256": h}]}))
    assert D.check_manifest(str(tmp_path)) == (3, ["b.bin"], ["c.bin"])
    (tmp_path / "release-manifest.json").write_text(json.dumps({"a.bin": h}))
    assert D.check_manifest(str(tmp_path)) == (1, [], [])
    (tmp_path / "release-manifest.json").write_text(json.dumps({"version": "1.2"}))
    assert D.check_manifest(str(tmp_path)) == (0, [], [])
