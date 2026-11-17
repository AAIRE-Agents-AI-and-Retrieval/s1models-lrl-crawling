"""Tests for src/host_split.py and the D17 C stop flag of src/cc_pairs.py. No network."""
import json

from src import cc_pairs as cp
from src import host_split as hs


def test_site():
    assert hs.site("WWW.Example.com") == "example.com"
    assert hs.site("m.example.com") == "example.com"
    assert hs.site("ceb.m.wikipedia.org") == "ceb.wikipedia.org"
    assert hs.site("blog.example.com") == "blog.example.com"


def test_split_stable_half_disjoint():
    sites = {f"s{i}.org" for i in range(21)}
    t, r = hs.split_sites("xx_Latn", sites)
    assert (t, r) == hs.split_sites("xx_Latn", list(reversed(sorted(sites))))  # input order does not matter
    assert len(t) == 11 and len(r) == 10 and not set(t) & set(r) and set(t) | set(r) == sites
    assert hs.split_sites("yy_Latn", sites) != (t, r)  # seed comes from the label
    assert hs.label_seed("xx_Latn") == hs.label_seed("xx_Latn")
    assert hs.split_sites("xx_Latn", []) == ([], [])


def test_host_role_and_io(tmp_path):
    t, r = hs.split_sites("xx_Latn", {"a.org", "b.org"})
    assert hs.host_role("www." + t[0], set(t), set(r)) == "test"
    assert hs.host_role("m." + r[0], set(t), set(r)) == "train"
    assert hs.host_role("zzz.org", set(t), set(r)) is None
    p = str(tmp_path / "x" / "xx_Latn.tsv")
    hs.write_split(p, t, r)
    assert hs.read_split(p) == (set(t), set(r))


def test_run_hosts_stop_min_hosts(tmp_path):
    # The host split (D17 C): stop only when >= N positives AND >= K hosts with positives
    calls = []
    pos = {"a.com": 10, "b.com": 0, "c.com": 1, "d.com": 1, "e.com": 1}

    def fake(h, lang, out, excl, cfg, model=None):
        calls.append(h)
        st = dict(host=h, positives=pos[h])
        d = tmp_path / lang
        d.mkdir(exist_ok=True)
        (d / (h + ".stats.json")).write_text(json.dumps(st))
        return st

    hosts = ["a.com", "b.com", "c.com", "d.com", "e.com"]
    n = cp.run_hosts(hosts, "x_Latn", str(tmp_path), set(), {}, stop_positives=5, stop_min_hosts=3,
                     process_fn=fake)
    assert calls == ["a.com", "b.com", "c.com", "d.com"] and n == 12
    mark = json.loads((tmp_path / "x_Latn" / cp.STOP_MARK).read_text())
    assert mark["rule"] == "D17C" and mark["hosts_with_positives"] == 3 and mark["next_host"] == "e.com"
    assert cp.count_positives(str(tmp_path / "x_Latn"), with_hosts=True) == (12, 3)
    # Default (no stop_min_hosts): D10 rule, stops after a.com
    calls.clear()
    n = cp.run_hosts(hosts, "y_Latn", str(tmp_path), set(), {}, stop_positives=5, process_fn=fake)
    assert calls == ["a.com"] and n == 10
    assert json.loads((tmp_path / "y_Latn" / cp.STOP_MARK).read_text())["rule"] == "D10"
