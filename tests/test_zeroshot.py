"""Tests: language-blind features relative to L."""
import math

from src import zeroshot as Z


def test_l_codes():
    assert "bre" in Z.l_codes("bre_Latn")
    assert "br" in Z.l_codes("bre_Latn")
    assert Z.l_codes("cak_Latn") == {"cak"}


def test_url_tags():
    assert Z.url_tags("https://br.wiktionary.org/wiki/x") == ["br"]
    assert Z.url_tags("https://www.x.org/de/a/fr") == ["de"]
    assert Z.url_tags("https://x.org/news/a") == []
    assert Z.url_tags("https://sma.x.org/") == ["sma"]


def test_url_feats():
    c = Z.l_codes("bre_Latn")
    f = Z.url_feats("https://x.org/br/a", "https://x.org/de/b", c)
    assert f["u_tag_is_L"] == 1 and f["u_tag_other2"] == 0 and f["u_tag_same_as_src"] == 0
    f = Z.url_feats("https://x.org/de/a", "https://x.org/de/b", c)
    assert f["u_tag_is_L"] == 0 and f["u_tag_other2"] == 1 and f["u_tag_same_as_src"] == 1
    assert Z.url_feats("https://x.org/a", "https://x.org/b", c, {"hreflang": "br-FR"})["u_hreflang_is_L"] == 1


def test_lid_feats():
    f = Z.lid_feats("a", ["deu", "bre_Latn"], [0.6, 0.3], "bre_Latn")
    assert f["a_pL"] == 0.3 and f["a_top1_is_L"] == 0 and math.isclose(f["a_logrank"], math.log(2))
    f = Z.lid_feats("a", ["deu"], [0.6], "bre_Latn")
    assert f["a_pL"] == 0.0 and math.isclose(f["a_logrank"], math.log(2))
    assert Z.lid_feats("c", [], [], "x")["c_empty"] == 1


def test_src_and_other():
    assert Z.src_feats("bre_Latn", 0.9, "bre_Latn")["src_is_L"] == 1
    assert Z.src_feats("bre_Latn", 0.5, "bre_Latn")["src_is_L"] == 0
    assert Z.src_feats(None, None, "bre_Latn")["src_known"] == 0
    r = dict(src_url="https://www.a.co.uk/x", dst_url="https://b.a.co.uk/y", anchor="ab cd", src_n_extracted=10)
    f = Z.other_feats(r)
    assert f["same_host"] == 0 and f["same_regdom"] == 1


def test_site_ap_multi_equals_site_ap_lang():
    import numpy as np
    from src import siteap as S
    rng = np.random.default_rng(0)
    recs = [dict(src_url="https://s%d.org/p" % (i % 4), dst_url="https://t.org/%d" % i, y=int(rng.random() < 0.4))
            for i in range(80)]
    sc = rng.random(80)
    a = S.site_ap_lang(sc, recs)
    b = Z.site_ap_multi(recs, {"m": sc})["m"]
    assert math.isclose(a["site_ap"], b["site_ap"]) and a["n_elig_sites"] == b["n_elig_sites"]
    assert math.isclose(a["site_random"], b["site_random"])


def test_v2_feature_uses_link_time_data_only():
    r = dict(src_url="https://a.org/x", dst_url="https://a.org/y", anchor="ab", src_n_extracted=7)
    f2 = Z.other_feats(r)
    assert "src_n_extracted" in f2 and "src_n_links" not in f2
    assert math.isclose(f2["src_n_extracted"], math.log1p(7))
    # The later-fetch count (v1 argument) has no effect on v2
    assert Z.other_feats(r, 1) == Z.other_feats(r, 999)
    # V2 needs the extracted count: no silent fallback to a label-based count
    no_n = {k: v for k, v in r.items() if k != "src_n_extracted"}
    try:
        Z.other_feats(no_n, 5)
        raise AssertionError("v2 must not run without src_n_extracted")
    except KeyError:
        pass
    # V1 stays reproducible
    f1 = Z.other_feats(r, 10, "v1")
    assert math.isclose(f1["src_n_links"], math.log1p(10)) and "src_n_extracted" not in f1
    assert Z.FEATURES == Z.FEATURE_SETS["v2"] and Z.FEATURES_V1[-1] == "src_n_links"
    assert Z.FEATURES_V1[:-1] == Z.FEATURES[:-1] and Z.FEATURES[-1] == "src_n_extracted"


def _write_run(d, fetches, links):
    import json
    for name, rows in (("fetches.jsonl", fetches), ("links.jsonl", links)):
        with open(d / name, "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")


def test_loader_n_links_is_from_the_source_fetch_record(tmp_path):
    from src.ablation import load_eval_run_b
    src = dict(lang="bre_Latn", fetch_idx=1, url="https://a.org/s", lid_label="bre_Latn", lid_conf=0.9, n_links=5)
    t1 = dict(lang="bre_Latn", fetch_idx=2, url="https://a.org/t1", lid_label="fra_Latn", lid_conf=0.9, n_links=0)
    links = [dict(src_url="https://a.org/s", src_fetch_idx=1, dst_url="https://a.org/t1", anchor="x"),
             dict(src_url="https://a.org/s", src_fetch_idx=1, dst_url="https://a.org/t2", anchor="y")]
    _write_run(tmp_path, [src, t1], links)
    _, recs, _ = load_eval_run_b(str(tmp_path))
    assert len(recs) == 1 and recs[0]["src_n_extracted"] == 5  # 5 extracted links, 1 labeled record
    # A later fetch of t2 adds a set-B record but does not change the link-time count
    t2 = dict(lang="bre_Latn", fetch_idx=3, url="https://a.org/t2", lid_label="bre_Latn", lid_conf=0.9, n_links=0)
    _write_run(tmp_path, [src, t1, t2], links)
    _, recs2, _ = load_eval_run_b(str(tmp_path))
    assert len(recs2) == 2 and {r["src_n_extracted"] for r in recs2} == {5}
