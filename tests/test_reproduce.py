"""Reproduce.py: the experiment list, the crawler names and the cost numbers of Table 1."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def load():
    spec = importlib.util.spec_from_file_location("reproduce", os.path.join(ROOT, "reproduce.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_list(capsys):
    r = load()
    assert r.main(["--list"]) == 0
    out = capsys.readouterr().out
    for n in ("main-table", "significance-tests", "harvest-curves", "costs", "dev-split-check",
              "trained-scorer-weakness", "replay", "build-test-bed"):
        assert n in out


def test_crawler_codes_match_figures():
    r = load()
    import paper_figures
    assert set(r.CODE.values()) == set(paper_figures.NAME)
    assert set(r.REPLAYABLE) <= set(r.CODE)


def test_costs():
    c = load().cost_numbers()
    assert c["jev_rows"] == 40
    assert abs(c["usd"] - 14.56) < 0.005
    assert c["decider_langs"] == 40
