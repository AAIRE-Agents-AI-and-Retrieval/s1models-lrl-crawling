"""OPENDM arm (open decision model via OpenRouter). Fake client only: no network, no key."""
import hashlib
import math
import os
import random
import socket
import threading

import pytest

from src import costguard
from src import opendm_scorer as O
from src.jev_scorer import cache_key, link_state, question
from tests.test_jev_scorer import FakeResp
from tests.test_loop import run, site  # noqa: F401  (site is a fixture)


def rec(i, src_label="eng_Latn"):
    return dict(dst_url="https://x.org/p%d.html" % i, src_url="https://x.org/", anchor="a%d" % i, ctx_left="l",
                ctx_right="r", src_lid_label=src_label)


def p_of(text):
    """Deterministic fake P(yes) from the prompt text only (so the score cannot depend on other links)."""
    return 0.02 + 0.96 * (int(hashlib.sha1(text.encode()).hexdigest()[:6], 16) / 0xFFFFFF)


class FakeOR:
    """Fake OpenRouter chat completions. Thread-safe. mode: ok | none (no yes/no token) | http<code>."""

    def __init__(self, mode="ok", cost=1e-5, provider="NextBit"):
        self.mode, self.cost, self.provider = mode, cost, provider
        self.calls, self.bodies, self.lock = 0, [], threading.Lock()

    def post(self, url, json=None, **kw):
        with self.lock:
            self.calls += 1
            self.bodies.append(json)
        if self.mode.startswith("http"):
            return FakeResp(int(self.mode[4:]))
        text = json["messages"][0]["content"]
        if self.mode == "none":
            top = [{"token": "The", "logprob": -0.1}, {"token": "Maybe", "logprob": -2.0}]
        else:
            p = p_of(text)
            top = [{"token": "Yes", "logprob": math.log(p)}, {"token": "No", "logprob": math.log(1 - p)},
                   {"token": "The", "logprob": -9.0}]
        u = {"prompt_tokens": 200, "completion_tokens": 1}
        if self.cost is not None:
            u["cost"] = self.cost
        return FakeResp(200, {"provider": self.provider, "usage": u,
                              "choices": [{"logprobs": {"content": [dict(top[0], top_logprobs=top)]}}]})


def mk(tmp_path, sess, run_cap=1.0, cache="cache.jsonl", ledger="c.csv", threads=16):
    g = costguard.Guard("T", "openrouter", "m", run_cap=run_cap, ledger=str(tmp_path / ledger))
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / cache), g, key="k", session=sess,
                        threads=threads)
    return sc, g


def test_p_yes_normalisation():
    top = [{"token": "yes", "logprob": math.log(0.3)}, {"token": " Yes", "logprob": math.log(0.1)},
           {"token": "No", "logprob": math.log(0.2)}, {"token": " no", "logprob": math.log(0.2)},
           {"token": "The", "logprob": math.log(0.1)}]
    assert O.p_yes(top) == pytest.approx(0.4 / 0.8)
    assert O.p_yes([{"token": "Yes", "logprob": -0.5}]) == pytest.approx(1.0)
    assert O.p_yes([{"token": "no", "logprob": -0.5}]) == pytest.approx(0.0)
    # A token that is both the chosen token and in the top list counts once
    assert O.p_yes(top + [{"token": "yes", "logprob": math.log(0.3)}]) == pytest.approx(0.5)


def test_error_when_neither_yes_nor_no(tmp_path):
    with pytest.raises(O.OpenDMError):
        O.p_yes([{"token": "The", "logprob": -0.1}])
    s = FakeOR("none")
    sc, g = mk(tmp_path, s)
    with pytest.raises(O.OpenDMError):
        sc.score([rec(1)])
    assert not os.path.exists(str(tmp_path / "cache.jsonl"))  # no default score was stored


def test_request_body_pins_provider_and_settings(tmp_path):
    s = FakeOR()
    sc, g = mk(tmp_path, s)
    sc.score([rec(1)])
    b = s.bodies[0]
    assert b["model"] == "google/gemma-4-26b-a4b-it"
    assert b["provider"] == {"order": ["NextBit"], "allow_fallbacks": False, "require_parameters": True,
                             "quantizations": ["bf16"]}
    assert (b["temperature"], b["seed"], b["max_tokens"], b["logprobs"], b["top_logprobs"]) == (0, 0, 1, True, 20)
    assert b["reasoning"] == {"enabled": False} and b["usage"] == {"include": True}
    assert len(b["messages"]) == 1  # one link per request


def test_prompt_equals_jev_wording():
    st = link_state(rec(1, "fra_Latn"), 2)
    text = O.prompt("Breton", "Latin", st)
    q = question("Breton", "Latin")
    assert ("Statement: " + q["instructions"].replace("{path}", "link_url")) in text.split("\n")
    assert ("Answer yes if: " + q["criteria"]["true"]) in text.split("\n")
    assert ("Answer no if: " + q["criteria"]["false"]) in text.split("\n")
    for k, v in st.items():  # every state v2 field, in order
        assert "%s: %s" % (k, v) in text.split("\n")
    assert "source_page_language: French (Latin script)" in text
    assert text.endswith(O.PROMPT_TAIL)


def test_batch_invariance_alone_parallel_any_order(tmp_path):
    recs = [rec(i) for i in range(30)]
    alone = []
    for i, r in enumerate(recs):
        sc, _ = mk(tmp_path, FakeOR(), cache="a%d.jsonl" % i, ledger="a%d.csv" % i, threads=1)
        alone.append(sc.score([r])[0])
    sc, _ = mk(tmp_path, FakeOR(), cache="par.jsonl", ledger="par.csv", threads=16)
    par = sc.score(recs)
    order = list(range(30))
    random.Random(3).shuffle(order)
    sc, _ = mk(tmp_path, FakeOR(), cache="shuf.jsonl", ledger="shuf.csv", threads=7)
    shuf = sc.score([recs[i] for i in order])
    assert par == alone
    assert [shuf[order.index(i)] for i in range(30)] == alone


def test_cache_in_index_order_and_byte_equal_rerun(tmp_path):
    recs = [rec(i) for i in range(25)]
    s1 = FakeOR()
    sc1, g1 = mk(tmp_path, s1, cache="c1.jsonl", ledger="l1.csv")
    p1 = sc1.score(recs + recs[:5])  # duplicates are asked once
    assert s1.calls == 25 and sc1.n_judged == 25 and sc1.n_hits == 5
    keys = [cache_key("bre_Latn", link_state(r, 2), 2) for r in recs]
    lines = open(str(tmp_path / "c1.jsonl")).read().splitlines()
    import json
    assert [json.loads(l)["k"] for l in lines] == keys  # index order, not thread order
    assert {json.loads(l)["m"] for l in lines} == {"google/gemma-4-26b-a4b-it@NextBit/bf16"}
    # Second run on the same cache: no call, same scores, cache file unchanged
    before = open(str(tmp_path / "c1.jsonl"), "rb").read()
    s2 = FakeOR()
    sc2, g2 = mk(tmp_path, s2, cache="c1.jsonl", ledger="l2.csv")
    assert sc2.score(recs + recs[:5]) == p1
    assert s2.calls == 0 and g2.usd == 0.0 and sc2.n_hits == 30
    assert open(str(tmp_path / "c1.jsonl"), "rb").read() == before
    # A second fresh run gives a byte-equal cache file
    sc3, _ = mk(tmp_path, FakeOR(), cache="c3.jsonl", ledger="l3.csv", threads=5)
    sc3.score(recs)
    assert open(str(tmp_path / "c3.jsonl"), "rb").read() == before


def test_guard_reported_cost_and_ledger_row(tmp_path):
    s = FakeOR(cost=0.001)
    led = str(tmp_path / "led.csv")
    with costguard.Guard("T", "openrouter", "m", run_cap=1.0, ledger=led) as g:
        sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"), g, key="k", session=s)
        sc.score([rec(i) for i in range(4)])
    assert g.usd == pytest.approx(0.004) and g.calls == 4 and g.in_tok == 800 and g.usd_source == "reported"
    rows = costguard.read_rows(led)
    assert len(rows) == 1 and rows[0]["usd_source"] == "reported" and rows[0]["calls"] == "4"


def test_guard_stops_at_cap(tmp_path):
    s = FakeOR(cost=0.01)
    sc, g = mk(tmp_path, s, run_cap=0.035, threads=1)
    with pytest.raises(costguard.BudgetExceeded):
        sc.score([rec(i) for i in range(10)])
    # The fake reports 0.01 per call, far above the pre-call estimate, so one call may pass the cap
    assert s.calls == 4 and g.usd <= 0.035 + 0.01 + 1e-12
    assert len(open(str(tmp_path / "cache.jsonl")).read().splitlines()) == 4  # paid answers before the stop stay
    s0 = FakeOR()
    sc0, g0 = mk(tmp_path, s0, run_cap=1e-9, cache="z.jsonl", ledger="z.csv")
    with pytest.raises(costguard.BudgetExceeded):
        sc0.score([rec(1)])
    assert s0.calls == 0  # the guard check comes before the call


def test_guard_stops_at_cap_in_parallel(tmp_path):
    s = FakeOR(cost=0.01)
    sc, g = mk(tmp_path, s, run_cap=0.055, threads=16)
    with pytest.raises(costguard.BudgetExceeded):
        sc.score([rec(i) for i in range(40)])
    assert g.usd <= 0.055 + 0.01 * 16  # at most one call in flight per thread past the last check
    assert s.calls < 40


def test_http_error_retries_then_stops(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda x: None)
    s = FakeOR("http500")
    sc, g = mk(tmp_path, s, threads=1)
    with pytest.raises(O.OpenDMError):
        sc.score([rec(1)])
    assert s.calls == 4  # first try + 3 retries
    s4 = FakeOR("http400")
    sc4, _ = mk(tmp_path, s4, cache="d.jsonl", ledger="d.csv", threads=1)
    with pytest.raises(O.OpenDMError):
        sc4.score([rec(1)])
    assert s4.calls == 1  # other 4xx: no retry


def test_wrong_provider_is_error(tmp_path):
    sc, g = mk(tmp_path, FakeOR(provider="Other"))
    with pytest.raises(O.OpenDMError):
        sc.score([rec(1)])


def test_unknown_endpoint_is_error(tmp_path):
    g = costguard.Guard("T", "openrouter", "m", ledger=str(tmp_path / "c.csv"))
    with pytest.raises(O.OpenDMError):
        O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"), g, key="k", provider="Nobody",
                       session=FakeOR())


def test_arm_in_loop_crawler_and_failure_is_fatal(site, tmp_path, monkeypatch):  # noqa: F811
    s = FakeOR()
    sc, g = mk(tmp_path, s)
    _, n, fetches, _, _ = run("C", site, tmp_path, 8, scorer=sc, name="o")
    assert n == 8 and not any(f["error"] for f in fetches) and s.calls == sc.n_judged > 0
    monkeypatch.setattr("time.sleep", lambda x: None)
    sc2, _ = mk(tmp_path, FakeOR("http503"), cache="f.jsonl", ledger="f.csv")
    with pytest.raises(O.OpenDMError):
        run("C", site, tmp_path, 8, scorer=sc2, name="o2")


def test_replay_dry_client_no_network(monkeypatch, tmp_path):
    """--opendm-dry: the fake oracle client answers; any socket use fails the test."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("e34r", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                       "replay.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)

    def no_net(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("LRL_ENV_FILE", str(tmp_path / "none.env"))
    oracle = lambda r: 1.0 if r["dst_url"].endswith("p1.html") else 0.0  # noqa
    cl = m.OpenDMDryClient(oracle)
    g = costguard.Guard("T", "openrouter", "m", run_cap=1.0, ledger=str(tmp_path / "c.csv"))
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"), g, key="dry", session=cl)
    ps = sc.score([rec(1), rec(2), rec(3)])
    assert ps == pytest.approx([0.9, 0.1, 0.1])
    assert cl.n_posts == 3 and cl.chars > 0 and cl.tokens == g.in_tok and g.usd_source == "estimated"
    # The cache-only client stops on a miss
    sc2 = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c2.jsonl"), g, key="dry",
                         session=m.OpenDMCacheOnlyClient())
    with pytest.raises(O.OpenDMError):
        sc2.score([rec(5)])


def test_runner_opendm_only_for_jev_labels(tmp_path):
    from tests.test_pl_arm import runner
    m = runner()
    rd = str(tmp_path / "r")
    with pytest.raises(SystemExit):  # the backend has no default
        m.main(["run", "--dry", "--runs-dir", rd, "--arms", "OPENDM"])
    jobs = m.main(["run", "--dry", "--runs-dir", rd, "--arms", "OPENDM", "--opendm-backend", "openrouter"])
    assert len(jobs) == 20 and {j["label"] for j in jobs} == set(m.jev_labels())
    c = jobs[0]["steps"][-1][1]
    assert "--opendm-dry" in c and c[c.index("--arm") + 1] == "OPENDM"
    assert c[c.index("--opendm-backend") + 1] == "openrouter" and "--opendm-model" not in c
    jp = m.main(["run", "--dry", "--runs-dir", rd, "--arms", "OPENDM", "--opendm-backend", "pplx",
                 "--opendm-pplx-url", "http://gpu.test:8000/score"])
    c = jp[0]["steps"][-1][1]
    assert c[c.index("--opendm-backend") + 1] == "pplx"
    assert c[c.index("--opendm-pplx-url") + 1] == "http://gpu.test:8000/score"
    assert jobs[0]["out"].startswith(os.path.join(rd, "OPENDM-CN_seed_cg_s0.1_w1_r1"))
    # The main runs default job list is unchanged (no OPENDM)
    assert all(j["arm"] != "OPENDM" for j in m.main(["run", "--dry", "--runs-dir", rd]))


def test_missing_key_file_is_error_no_default_path(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LRL_ENV_FILE", raising=False)
    with pytest.raises(O.OpenDMError):
        O.load_key()
    g = costguard.Guard("T", "openrouter", "m", run_cap=1.0, ledger=str(tmp_path / "c.csv"))
    s = FakeOR()
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"), g, key=None, session=s)
    with pytest.raises(O.OpenDMError):
        sc.score([rec(1)])
    assert s.calls == 0


# ---- the Decider runs scope change: generic backend interface, pplx-decider HTTP backend (fake server only)

class FakePplx:
    """Fake pplx-decider server in the adapter format of src.opendm_scorer.PplxBackend. mode: ok | short | range |
    http<code> | fail_after<n> (HTTP 500 after n good requests)."""

    def __init__(self, mode="ok"):
        self.mode, self.calls, self.bodies, self.urls = mode, 0, [], []

    def post(self, url, json=None, **kw):
        self.calls += 1
        self.bodies.append(json)
        self.urls.append(url)
        if self.mode.startswith("http"):
            return FakeResp(int(self.mode[4:]))
        if self.mode.startswith("fail_after") and self.calls > int(self.mode[10:]):
            return FakeResp(500)
        ps = [p_of(it["state"]["link_url"]) for it in json["items"]]
        if self.mode == "short":
            ps = ps[:-1]
        if self.mode == "range":
            ps = [1.5 for _ in ps]
        return FakeResp(200, {"p_true": ps})


URL = "http://gpu.test:8000/score"


def mkp(tmp_path, sess, cache="p.jsonl", batch=1, url=URL):
    be = O.PplxBackend(url=url, session=sess, batch_size=batch, retries=1, threads=1)
    return O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / cache), backend=be)


def test_pplx_backend_request_cache_and_zero_cost(tmp_path):
    import json
    s = FakePplx()
    sc = mkp(tmp_path, s)
    recs = [rec(i, "fra_Latn") for i in range(5)]
    ps = sc.score(recs + recs[:2])
    assert s.calls == 5 and s.urls == [URL] * 5 and sc.n_hits == 2  # one link per request (default)
    b = s.bodies[0]
    q = question("Breton", "Latin")
    st = link_state(recs[0], 2)
    assert b["model"] == "perplexity-ai/pplx-decider-v1.2" and len(b["items"]) == 1
    assert b["items"][0] == {"question": q["instructions"].replace("{path}", "link_url"),
                             "true": q["criteria"]["true"], "false": q["criteria"]["false"], "state": st}
    assert ps[:5] == [p_of(r["dst_url"]) for r in recs]
    lines = [json.loads(l) for l in open(str(tmp_path / "p.jsonl"))]
    assert [l["k"] for l in lines] == [cache_key("bre_Latn", link_state(r, 2), 2) for r in recs]  # JEV cache key
    assert {l["m"] for l in lines} == {"perplexity-ai/pplx-decider-v1.2@pplx:gpu.test:8000"}
    assert sc.usd == 0.0 and sc.backend.paid is False
    # Batched requests give the same scores
    s8 = FakePplx()
    sc8 = mkp(tmp_path, s8, cache="p8.jsonl", batch=8)
    assert sc8.score(recs) == ps[:5] and s8.calls == 1


def test_pplx_no_url_is_error_no_default_host(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENDM_PPLX_URL", raising=False)
    with pytest.raises(O.OpenDMError):
        O.PplxBackend(session=FakePplx())
    monkeypatch.setenv("OPENDM_PPLX_URL", "http://h.test:1/x")
    assert O.PplxBackend(session=FakePplx()).url == "http://h.test:1/x"


def test_pplx_bad_answer_is_error_and_keeps_answered_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda x: None)
    for mode in ("short", "range", "http400"):
        with pytest.raises(O.OpenDMError):
            mkp(tmp_path, FakePplx(mode), cache="%s.jsonl" % mode).score([rec(1), rec(2)])
        assert not os.path.exists(str(tmp_path / ("%s.jsonl" % mode)))
    s = FakePplx("http503")
    with pytest.raises(O.OpenDMError):
        mkp(tmp_path, s, cache="r.jsonl").score([rec(1)])
    assert s.calls == 2  # first try + 1 retry
    # An error after 3 good answers: the 3 answers stay in the cache, then the run stops
    with pytest.raises(O.OpenDMError):
        mkp(tmp_path, FakePplx("fail_after3"), cache="f.jsonl").score([rec(i) for i in range(6)])
    assert len(open(str(tmp_path / "f.jsonl")).read().splitlines()) == 3


def test_backends_share_question_state_and_cache_key(tmp_path):
    import json
    recs = [rec(i) for i in range(4)]
    sc_or, _ = mk(tmp_path, FakeOR(), cache="or.jsonl", ledger="or.csv")
    sc_px = mkp(tmp_path, FakePplx(), cache="px.jsonl")
    sc_or.score(recs)
    sc_px.score(recs)
    k_or = [json.loads(l)["k"] for l in open(str(tmp_path / "or.jsonl"))]
    k_px = [json.loads(l)["k"] for l in open(str(tmp_path / "px.jsonl"))]
    assert k_or == k_px
    st = link_state(recs[0], 2)
    assert O.prompt_item(O.item("Breton", "Latin", st)) == O.prompt("Breton", "Latin", st)


def test_make_backend_names_and_paid_needs_guard(tmp_path):
    with pytest.raises(O.OpenDMError):
        O.make_backend("gemma")
    with pytest.raises(O.OpenDMError):
        O.make_backend("openrouter", None, key="k", session=FakeOR())  # paid backend without a Guard
    g = costguard.Guard("T", "openrouter", "m", ledger=str(tmp_path / "c.csv"))
    assert isinstance(O.make_backend("openrouter", g, key="k", session=FakeOR()), O.OpenRouterBackend)
    assert isinstance(O.make_backend("pplx", url=URL, session=FakePplx()), O.PplxBackend)


def test_replay_backend_flag_required_and_pplx_dry_client(monkeypatch, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("e34r", os.path.join(os.path.dirname(__file__), "..", "scripts",
                                                                       "replay.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with pytest.raises(SystemExit):
        m.main(["--lang", "bre_Latn", "--arm", "OPENDM", "--store-dir", str(tmp_path)])

    def no_net(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    oracle = lambda r: 1.0 if r["dst_url"].endswith("p1.html") else 0.0  # noqa
    cl = m.OpenDMPplxDryClient(oracle)
    be = O.PplxBackend(url="http://dry.invalid/", session=cl, batch_size=2)
    sc = O.OpenDMScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "c.jsonl"), backend=be)
    assert sc.score([rec(1), rec(2), rec(3)]) == pytest.approx([0.9, 0.1, 0.1])
    assert cl.n_posts == 2 and cl.chars > 0
