import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F = _load("figure_data")
C = _load("collect_curves")


def test_points_endpoints():
    curve = list(range(1, 101))  # V(n) = n, budget 100
    p = C.points(curve)
    assert p[0] == 0 and p[-1] == 100 and p[2] == 10 and len(p) == 21


def test_main_set_and_ratios():
    assert len(F.main_set("D26-B")) == 30
    assert len(F.main_set("D24")) == 39
    rows = F.main_set()  # default all40 (D28 A)
    assert len(rows) == 40
    r = F.ratios(rows)
    assert r["abk_Cyrl"]["ZS"] == pytest.approx(2993 / 1018)
    assert "PL" not in r["abk_Cyrl"]


def test_pop_set():
    assert F.pop_set([]) == ("all40", [])
    assert F.pop_set(["numbers", "--set", "D26-B"]) == ("D26-B", ["numbers"])
    with pytest.raises(ValueError):
        F.pop_set(["--set", "nope"])
    with pytest.raises(ValueError):
        F.main_set("nope")


def test_committed_curves_end_at_final_v():
    curves = F.read_curves()
    for r in F.main_set():
        for arm, v in r["V"].items():
            if v is not None:
                assert curves[(r["label"], arm)][-1] == v


def test_merge_stops_on_duplicate(tmp_path):
    a = tmp_path / "a.out"
    a.write_text("label\tarm\tbudget\ts0\nx\tB\t10\t0\n")
    with pytest.raises(ValueError):
        F.merge_curves([str(a), str(a)], out_path=str(tmp_path / "o.tsv"))


def test_median_band_constant():
    med, lo, hi = F.median_band([[1.0] * len(F.SHARES)] * 5, n_boot=50)
    assert med == lo == hi == [1.0] * len(F.SHARES)


def test_neighbour_rows_sorted():
    d = F.neighbour_rows(F.rows_with_pl(), F.read_traces())
    assert len(d) == 10
    assert [x["ratio"] for x in d] == sorted(x["ratio"] for x in d)
    assert d[0]["label"] == "pfl_Latn"
