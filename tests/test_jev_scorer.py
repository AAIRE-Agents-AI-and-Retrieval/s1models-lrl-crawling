import pytest

from src import costguard
from src.jev_scorer import JevError, JevScorer, cache_key, link_state


def rec(i, anchor="a"):
    return dict(dst_url="https://x.org/p%d" % i, src_url="https://x.org/", anchor=anchor, ctx_left="l", ctx_right="r")


class FakeResp:
    def __init__(self, code=200, js=None, headers=None):
        self.status_code, self._js, self.headers, self.text = code, js, headers or {}, "err"

    def json(self):
        return self._js


class FakeSession:
    def __init__(self, code=200, tok=1000):
        self.calls, self.code, self.tok = 0, code, tok

    def post(self, url, json=None, **kw):
        self.calls += 1
        if self.code != 200:
            return FakeResp(self.code)
        ans = {q: {"type": "noul", "noul": 0.8} for q in json["questions"]}
        return FakeResp(200, {"model": "jev-1.14.0", "answers": ans,
                              "usage": {"input_tokens": self.tok, "output_tokens": 5}})


def mk(tmp_path, sess, run_cap=1.0, **kw):
    g = costguard.Guard("T", "typesafe", "jev", run_cap=run_cap, ledger=str(tmp_path / "c.csv"))
    return JevScorer("bre_Latn", "Breton", "Latin", str(tmp_path / "cache.jsonl"), g, key="k", session=sess, **kw), g


def test_cache_one_call_per_judgment(tmp_path):
    s = FakeSession()
    sc, g = mk(tmp_path, s)
    recs = [rec(1), rec(2)]
    assert sc.score(recs) == [0.8, 0.8]
    assert s.calls == 1
    sc2, _ = mk(tmp_path, s)  # new object, same cache file
    assert sc2.score(recs + [rec(3)]) == [0.8] * 3
    assert s.calls == 2  # only the new link was sent


def test_cache_key_depends_on_label_url_anchor_context():
    a = link_state(rec(1))
    assert cache_key("x", a) != cache_key("y", a)
    assert cache_key("x", a) != cache_key("x", link_state(rec(1, anchor="b")))
    assert cache_key("x", a) != cache_key("x", link_state(rec(2)))
    r = rec(1)
    r["ctx_left"] = "other"
    assert cache_key("x", a) != cache_key("x", link_state(r))


def test_failed_call_is_error_not_no(tmp_path):
    sc, g = mk(tmp_path, FakeSession(code=400))
    with pytest.raises(JevError):
        sc.score([rec(1)])
    assert sc.cache.get(cache_key("bre_Latn", link_state(rec(1)))) is None  # nothing cached


def test_malformed_answer_is_error(tmp_path):
    class Bad(FakeSession):
        def post(self, url, json=None, **kw):
            return FakeResp(200, {"answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}})
    sc, _ = mk(tmp_path, Bad())
    with pytest.raises(JevError):
        sc.score([rec(1)])


def test_guard_stops_at_run_cap(tmp_path):
    s = FakeSession(tok=300)  # $0.0000126 per call
    sc, g = mk(tmp_path, s, run_cap=0.00003, batch_size=1)
    with pytest.raises(costguard.BudgetExceeded):
        sc.score([rec(i) for i in range(10)])
    assert g.usd <= 0.00003
    assert s.calls < 10


def test_guard_stops_at_day_cap_from_ledger(tmp_path):
    led = str(tmp_path / "c.csv")
    costguard.append_row(dict(date_utc="2026-11-02", experiment="X", usd="29.999"), led)
    g = costguard.Guard("T", "typesafe", "jev", ledger=led, today="2026-11-02")
    with pytest.raises(costguard.BudgetExceeded):
        g.check(0.01)
    costguard.append_row(dict(date_utc="2026-11-02", experiment="X", usd="30"), led)
    with pytest.raises(costguard.BudgetExceeded):
        costguard.Guard("T", "typesafe", "jev", ledger=led, today="2026-11-02")


def test_ledger_row_written_also_on_failure(tmp_path):
    led = str(tmp_path / "c.csv")
    with pytest.raises(RuntimeError):
        with costguard.Guard("T", "typesafe", "jev", ledger=led):
            raise RuntimeError("boom")
    rows = costguard.read_rows(led)
    assert len(rows) == 1 and "FAILED" in rows[0]["output_path"]
    assert list(rows[0]) == costguard.HEADER
