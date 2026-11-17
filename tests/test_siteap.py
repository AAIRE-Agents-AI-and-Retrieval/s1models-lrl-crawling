"""Tests: site key and site-AP aggregation."""
import math

from src import siteap as S


def test_site_key():
    k = S.site_key
    assert k("https://de.wikipedia.org/wiki/X") == "de.wikipedia.org"
    assert k("https://fr.wikipedia.org/wiki/X") == "fr.wikipedia.org"
    assert k("https://WWW.Example.com/") == "example.com"
    assert k("https://www.lenovo.com/de/x") == "lenovo.com/de"
    assert k("https://x.org/pt-BR/a") == "x.org/pt-br"
    assert k("https://x.org/en_us/a") == "x.org/en-us"
    assert k("https://x.org/news/a") == "x.org"
    assert k("https://x.org/me/a") == "x.org"  # "me" is not an ISO 639 code
    assert k("https://x.org/zzz/a") == "x.org"
    assert k("https://x.org/de/") == "x.org/de"
    assert k("https://x.org/a/de/") == "x.org"
    assert k("https://x.org/de?q=1&lang=fr") == "x.org/de"
    assert k("https://x.org/?lang=fr") == "x.org"
    assert k("https://x.org/en-toolongsubtag1/a") == "x.org"
    assert k("https://x.org/din-religiya/a") == "x.org"
    assert k("https://x.org/zh-hans/a") == "x.org/zh-hans"
    assert k("https://x.org/es-419/a") == "x.org/es-419"
    assert k("https://x.org/bre/a") == "x.org"  # 3-letter code, host not a language-switch host
    assert k("https://x.org/bre/a", {"x.org"}) == "x.org/bre"


def test_three_letter_codes_need_a_switch_host():
    # "api" and "tag" are ISO 639-3 codes; they count only on a host with >= 2 distinct tags.
    assert S.site_key("https://x.org/api/v1") == "x.org"
    urls = ["https://s.no/sma/a", "https://s.no/smj/b", "https://b.org/tag/x"]
    assert S.multi_tag_hosts(urls) == {"s.no"}
    recs = [dict(src_url=u, y=1) for u in urls]
    assert set(S.group_by_site(recs)) == {"s.no/sma", "s.no/smj", "b.org"}


def test_site_ap_toy():
    # Site a: 6 links, perfect ranking -> AP 1, random 0.5. site b: 5 links, 1 pos ranked last -> AP 0.2.
    # Site c: all positive -> not eligible. site d: 4 links -> not eligible.
    def rec(src, y):
        return dict(src_url=src, y=y)
    recs = ([rec("https://a.org/1", y) for y in (1, 1, 1, 0, 0, 0)]
            + [rec("https://b.org/de/1", y) for y in (0, 0, 0, 0, 1)]
            + [rec("https://c.org/", 1)] * 5 + [rec("https://d.org/", y) for y in (1, 0, 0, 0)])
    scores = [.9, .8, .7, .3, .2, .1] + [.5, .4, .3, .2, .1] + [.5] * 5 + [.9, .1, .1, .1]
    m = S.site_ap_lang(scores, recs)
    assert (m["n_sites"], m["n_elig_sites"], m["n_elig_links"], m["n_links"]) == (4, 2, 11, 20)
    assert math.isclose(m["site_ap"], (1.0 + 0.2) / 2)
    assert math.isclose(m["site_random"], (0.5 + 0.2) / 2)
    assert S.site_ap_lang(scores, recs, min_links=4)["n_elig_sites"] == 3
    per = {"x": dict(m, n_elig_sites=3), "y": dict(m, n_elig_sites=1)}
    assert S.macro_site_ap(per)["k_valid"] == 1
    assert S.macro_site_ap(per, min_sites=1)["k_valid"] == 2
