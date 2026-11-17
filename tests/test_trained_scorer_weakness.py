import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


weakness = _load("trained_scorer_weakness")
col = _load("collect_traces")


def test_ranks_ties():
    assert weakness.ranks([3, 1, 3, 2]) == [3.5, 1.0, 3.5, 2.0]


def test_spearman():
    assert abs(weakness.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(weakness.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert weakness.spearman([1, 1, 1], [1, 2, 3]) is None
    assert weakness.spearman([1, 2], [1, 2]) is None


def test_median():
    assert weakness.median([3, 1, 2]) == 2
    assert weakness.median([4, 1, 2, 3]) == 2.5
    assert weakness.median([]) is None


def _rec(src, dst, label, conf=0.9, anchor="x"):
    return dict(src_url=src, dst_url=dst, label=label, lid_conf=conf, anchor=anchor)


def test_pair_stats():
    recs = [_rec("http://a.org/1", "http://a.org/2", "pfl_Latn"),
            _rec("http://a.org/1", "http://a.org/3", "deu_Latn", anchor=""),
            _rec("http://www.b.de/1", "http://b.de/2", "pfl_Latn", conf=0.5),  # low conf: negative
            _rec("http://c.wikipedia.org/1", "http://x.com/", "pfl_Latn")]     # not a training site
    st = weakness.pair_stats(recs, "pfl_Latn", {"a.org", "b.de"})
    assert st["pairs"] == 3 and st["positives"] == 1 and st["negatives"] == 2
    assert st["in_site_share"] == 1.0 and st["wiki_share"] == 0.0
    assert st["sites_with_pos"] == 1 and st["top_site_pos_share"] == 1.0
    assert st["empty_anchor_neg"] == 0.5
    st2 = weakness.pair_stats(recs, "pfl_Latn")
    assert st2["pairs"] == 4 and st2["positives"] == 2 and st2["in_site_share"] == 0.75 and st2["wiki_share"] == 0.25


def test_parse_collect():
    text = "label\tarm\tV_at_1\npfl_Latn\tPL\t30\n#PLMETA\n{\"label\": \"pfl_Latn\", \"n_lines\": 5}\n"
    h, rows, meta = weakness.parse_collect(text)
    assert h == ["label", "arm", "V_at_1"]
    assert rows == [dict(label="pfl_Latn", arm="PL", V_at_1="30")]
    assert meta == [dict(label="pfl_Latn", n_lines=5)]


def test_collect_auc_and_host():
    assert col.auc([2, 3], [0, 1]) == 1.0
    assert col.auc([0], [1]) == 0.0
    assert col.auc([1], [1]) == 0.5
    assert col.auc([], [1]) == ""
    assert col.host("https://www.Example.org/a") == "example.org"
