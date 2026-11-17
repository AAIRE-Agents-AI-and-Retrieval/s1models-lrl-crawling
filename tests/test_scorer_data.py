"""Helpers for the final scorer training data (src/scorer_data.py)."""
import json

from src.scorer_data import (is_positive, iter_pairs, leak_hosts, leaky, pair_files, scorer_map,
                             split_groups)


def test_is_positive():
    assert is_positive({"label": "abk_Cyrl", "lid_conf": 0.7, "crawl_lang": "abk_Cyrl"})
    assert not is_positive({"label": "abk_Cyrl", "lid_conf": 0.69, "crawl_lang": "abk_Cyrl"})
    assert not is_positive({"label": "rus_Cyrl", "lid_conf": 0.99, "crawl_lang": "abk_Cyrl"})
    assert is_positive({"label": "abk_Cyrl", "lid_conf": 0.9}, "abk_Cyrl")
    assert not is_positive({"label": "abk_Cyrl", "lid_conf": None}, "abk_Cyrl")


def test_split_groups_threshold():
    cc, fb = split_groups({"a": 500, "b": 499, "c": 0, "d": 2000})
    assert cc == ["a", "d"] and fb == ["b", "c"]


def test_pair_files_and_iter(tmp_path):
    d = tmp_path / "xxx_Latn"
    d.mkdir()
    (d / "h1.org.pairs.jsonl").write_text(json.dumps({"label": "x"}) + "\n\n" + json.dumps({"label": "y"}) + "\n")
    (d / "h1.org.stats.json").write_text("{}")
    fs = pair_files(str(tmp_path), "xxx_Latn")
    assert len(fs) == 1
    assert [r["label"] for r in iter_pairs(fs)] == ["x", "y"]


def test_leak_hosts_and_leaky(tmp_path):
    seeds = tmp_path / "seeds"
    seeds.mkdir()
    (seeds / "aaa_Latn.txt").write_text("https://www.seed.org/start\n")
    arun = tmp_path / "A" / "bbb_Latn"
    arun.mkdir(parents=True)
    (arun / "fetches.jsonl").write_text(json.dumps({"url": "http://crawl-a.net/x", "final_url": "https://moved.net/"}) + "\n")
    excl = leak_hosts(["aaa_Latn", "bbb_Latn"], str(seeds), [str(tmp_path / "A")])
    assert excl == {"seed.org", "crawl-a.net", "moved.net"}
    assert leaky({"src_url": "http://sub.seed.org/a", "dst_url": "http://free.org/"}, excl)  # subdomain
    assert leaky({"src_url": "http://free.org/", "dst_url": "https://www.moved.net/b"}, excl)
    assert not leaky({"src_url": "http://free.org/", "dst_url": "http://notseed.org/"}, excl)


def test_scorer_map():
    m = scorer_map(["aaa_Latn"], ["bbb_Latn"], "/m/multi.bin", lambda l: "/m/t_%s.bin" % l)
    assert m == {"aaa_Latn": {"model": "/m/multi.bin", "mode": "multiclass", "fset": 2},
                 "bbb_Latn": {"model": "/m/t_bbb_Latn.bin", "mode": "target", "fset": 2}}
