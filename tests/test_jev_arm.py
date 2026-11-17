"""JEV arm in the loop crawler, with a fake Jev client (no network)."""
import os

import pytest

from src import costguard
from src.jev_scorer import JevError, JevScorer
from tests.test_jev_scorer import FakeResp
from tests.test_loop import run, site  # noqa: F401  (site is a fixture)


class ScoreSession:
    """Fake API: the score depends on the link URL (higher page number = higher score)."""

    def __init__(self, code=200):
        self.calls, self.links, self.code = 0, 0, code

    def post(self, url, json=None, **kw):
        self.calls += 1
        if self.code != 200:
            return FakeResp(self.code)
        ans = {}
        for q, st in json["state"]["links"].items():
            self.links += 1
            tail = st["link_url"].rsplit("/p", 1)[-1]
            n = int(tail.split(".")[0]) if tail[:1].isdigit() else 0
            ans[q] = {"type": "noul", "noul": min(0.99, 0.05 * n)}
        return FakeResp(200, {"model": "jev-1.14.0", "answers": ans, "usage": {"input_tokens": 500, "output_tokens": 5}})


def mk(tmp_path, sess, name="g", run_cap=1.0):
    g = costguard.Guard("T", "typesafe", "jev", run_cap=run_cap, ledger=str(tmp_path / (name + ".csv")))
    sc = JevScorer("xxx_Latn", "Test", "Latin", str(tmp_path / "cache.jsonl"), g, key="k", session=sess,
                   state_version=2, batch_size=40)
    return sc, g


def test_arm_orders_by_jev_score_and_batches_per_page(site, tmp_path):
    s = ScoreSession()
    sc, g = mk(tmp_path, s)
    _, n, fetches, links, _ = run("C", site, tmp_path, 8, scorer=sc, name="j")
    assert n == 8 and not any(f["error"] for f in fetches)
    assert s.calls <= 8  # one call per fetched page (<= 40 links each), not one per link
    assert sc.n_links == sc.n_hits + sc.n_judged
    assert sc.n_judged == s.links > 0
    # The crawler takes the best-scored link next: p3.html (0.15) before p2.html (0.10) and p1.html (0.05)
    urls = [f["url"] for f in fetches]
    assert urls[1].endswith("/p3.html")


def test_repeat_run_uses_cache_and_is_identical(site, tmp_path):
    sc1, g1 = mk(tmp_path, ScoreSession())
    _, _, f1, _, _ = run("C", site, tmp_path, 8, scorer=sc1, name="j1")
    s2 = ScoreSession()
    sc2, g2 = mk(tmp_path, s2, name="g2")
    _, _, f2, _, _ = run("C", site, tmp_path, 8, scorer=sc2, name="j2")
    assert s2.calls == 0 and g2.usd == 0.0 and sc2.n_judged == 0 and sc2.n_hits == sc2.n_links > 0
    assert [f["url"] for f in f1] == [f["url"] for f in f2]


def test_failed_call_stops_run_and_is_not_a_zero(site, tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    s = ScoreSession(code=500)
    sc, g = mk(tmp_path, s)
    with pytest.raises(JevError):
        run("C", site, tmp_path, 8, scorer=sc, name="j")
    assert s.calls == 4  # first try + 3 retries
    assert not os.path.exists(str(tmp_path / "cache.jsonl"))  # no score of 0 was stored


def test_budget_stop_is_fatal(site, tmp_path):
    s = ScoreSession()
    sc, g = mk(tmp_path, s, run_cap=1e-9)
    with pytest.raises(costguard.BudgetExceeded):
        run("C", site, tmp_path, 8, scorer=sc, name="j")
    assert s.calls == 0


def test_ledger_row_written_after_failure(tmp_path):
    led = str(tmp_path / "l.csv")
    with pytest.raises(JevError):
        with costguard.Guard("T", "typesafe", "jev", ledger=led):
            raise JevError("x")
    assert "FAILED" in open(led).read()


def test_missing_key_is_fatal_not_swallowed(site, tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_AI_API_KEY", raising=False)
    monkeypatch.setenv("LRL_ENV_FILE", str(tmp_path / "none.env"))
    g = costguard.Guard("T", "typesafe", "jev", run_cap=1.0, ledger=str(tmp_path / "c.csv"))
    sc = JevScorer("xxx_Latn", "Test", "Latin", str(tmp_path / "c.jsonl"), g, key=None, session=ScoreSession(),
                   state_version=2)
    with pytest.raises(JevError):
        run("C", site, tmp_path, 8, scorer=sc, name="j")
