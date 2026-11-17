import json
import os
import re

import pytest

from src.urlnorm import normalize_url
from src.scope import in_scope
from src.linkctx import extract_links
from src.features import build_features
from src import lid


# ---- test 1: urlnorm (design 10.1) ----
@pytest.mark.parametrize("raw,exp", [
    ("HTTPS://Example.COM/Path", "http://example.com/Path"),
    ("https://example.com/", "http://example.com/"),
    ("http://www.example.com/a", "http://example.com/a"),
    ("http://example.com/a#frag", "http://example.com/a"),
    ("http://example.com/a/", "http://example.com/a"),
    ("http://example.com", "http://example.com/"),
    ("http://example.com/a/?Q=1&b=2", "http://example.com/a?Q=1&b=2"),
    ("http://example.com/a?Q=B#x", "http://example.com/a?Q=B"),
    ("https://WWW.Example.com/A/b/#top", "http://example.com/A/b"),
    ("http://example.com:8080/x/", "http://example.com:8080/x"),
])
def test_urlnorm(raw, exp):
    assert normalize_url(raw) == exp


def test_urlnorm_idempotent():
    u = "https://www.Example.com/a/b/?x=1#f"
    assert normalize_url(normalize_url(u)) == normalize_url(u)


# ---- test 2: scope rule (design 5.2) ----
def glotweb_scope(link, seeds, max_len=65536):
    from urllib.parse import urlparse
    parsed_link = urlparse(link)
    return any(parsed_link.netloc.endswith(urlparse(seed).netloc) for seed in seeds) and len(link) <= max_len


def test_scope_basic():
    seeds = ["https://bbc.com/news"]
    assert in_scope("https://bbc.com/x", seeds)
    assert in_scope("https://news.bbc.com/x", seeds)
    assert not in_scope("https://example.org/x", seeds)


def test_scope_no_dot_boundary():
    assert in_scope("http://xbbc.com/a", ["http://bbc.com/"])


def test_scope_netloc_with_port_and_www():
    assert not in_scope("http://bbc.com/a", ["http://www.bbc.com/"])
    assert not in_scope("http://bbc.com:8080/a", ["http://bbc.com/"])


def test_scope_length():
    seeds = ["http://a.com/"]
    ok = "http://a.com/" + "x" * (65536 - len("http://a.com/"))
    assert len(ok) == 65536 and in_scope(ok, seeds)
    assert not in_scope(ok + "x", seeds)


@pytest.mark.parametrize("link", ["http://a.com/x", "http://xa.com/", "http://b.org/", "https://sub.a.com/p",
                                  "http://a.com:81/"])
def test_scope_matches_glotweb(link):
    seeds = ["http://a.com/", "https://c.net/z"]
    assert in_scope(link, seeds) == glotweb_scope(link, seeds)


# ---- linkctx ----
HTML = """<html><body>
<div><p>Before text <b>bold</b> <a href="/rel/page?x=1#f" hreflang="bn" rel="nofollow noopener" title="T">  Anchor
 text </a> after text here.</p>
<script>var x = 1;</script>
<ul><li>Item <a href="http://other.org/a" lang="en">Other</a></li></ul>
<a href="mailto:x@y.z">mail</a>
</div></body></html>"""


def test_linkctx_basic():
    links = extract_links(HTML, "https://site.org/dir/index.html")
    assert len(links) == 2
    a = links[0]
    assert a["dst_url"] == "https://site.org/rel/page?x=1#f"
    assert a["anchor"] == "Anchor text"
    assert a["ctx_left"] == "Before text bold"
    assert a["ctx_right"] == "after text here."
    assert a["attrs"] == {"hreflang": "bn", "rel": "nofollow noopener", "title": "T"}
    assert links[1]["ctx_left"] == "Item" and links[1]["ctx_right"] == ""
    assert links[1]["attrs"] == {"lang": "en"}


def test_linkctx_200_chars():
    html = "<p>" + "a" * 300 + ' <a href="http://x.org/">k</a> ' + "b" * 300 + "</p>"
    l = extract_links(html, "http://x.org/")[0]
    assert l["ctx_left"] == "a" * 200 and l["ctx_right"] == "b" * 200


# ---- test 5: feature strings identical from record dict and from linkctx output ----
def test_feature_strings_consistent():
    link = extract_links(HTML, "https://site.org/dir/index.html")[0]
    # Crawler path: linkctx output + source page info
    crawler_rec = dict(link, src_lid_label="bpy_Beng", src_lid_conf=0.93)
    # CC / training path: record read back from links.jsonl
    stored = json.loads(json.dumps({
        "src_url": "https://site.org/dir/index.html", "src_fetch_idx": 1,
        "dst_url": link["dst_url"], "anchor": link["anchor"], "ctx_left": link["ctx_left"],
        "ctx_right": link["ctx_right"], "attrs": link["attrs"],
        "src_lid_label": "bpy_Beng", "src_lid_conf": 0.93}))
    for f in (1, 2, 3, 4):
        assert build_features(crawler_rec, f) == build_features(stored, f)
    assert build_features(stored, 4) == (
        "__url__ site rel page tld_org __anchor__ anchor text "
        "__ctx__ before text bold after text here. __srclang__ src_bpy_Beng "
        "__attr__ hreflang_bn rel_nofollow rel_noopener title_t")
    assert build_features(stored, 1) == "__url__ site rel page tld_org"


def test_feature_srclang_threshold():
    r = {"dst_url": "http://a.com/", "anchor": "", "ctx_left": "", "ctx_right": "", "attrs": {},
         "src_lid_label": "eng_Latn", "src_lid_conf": 0.69}
    assert "__srclang__ src_unk" in build_features(r, 4)
    r["src_lid_conf"] = 0.7
    assert "__srclang__ src_eng_Latn" in build_features(r, 4)
    r["src_lid_label"] = None
    assert "__srclang__ src_unk" in build_features(r, 4)


# ---- test 6: GlotLID wrapper vs GlotWeb language_predict ----
MODEL_PATH = lid.DEFAULT_MODEL_PATH

SAMPLES = [
    "The quick brown fox jumps over the lazy dog and runs into the forest.",
    "Der schnelle braune Fuchs springt über den faulen Hund im Wald.",
    "আমি বাংলায় গান গাই এবং আমার দেশকে ভালোবাসি।",
    "Москва является столицей России и крупнейшим городом страны.",
    "東京は日本の首都であり、世界最大の都市圏の一つです。",
    "मैं हर सुबह जल्दी उठकर अपने बगीचे में टहलता हूँ।",
    "أحب القراءة في المساء بينما يهطل المطر خارج النافذة.",
    "ฉันชอบกินข้าวผัดกับไข่ดาวทุกเช้าก่อนไปทำงาน",
    "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας και μια πολύ παλιά πόλη.",
    "line one of text\nline two of text\nand a third line in English here",
]


# Reimplementation of GlotWeb pipeline/seedcrawler_beta.py (commit 270e991)
def glotweb_extract_language_code(input_str):
    pattern = r'__(label)__([a-zA-Z]+_[a-zA-Z]+)'
    match = re.search(pattern, input_str)
    return match.group(2) if match else None


def glotweb_language_predict(model, scraped_text):
    if scraped_text is not None:
        lid_label_script = model.predict(scraped_text.replace('\n', ''))
        lid_label = glotweb_extract_language_code(lid_label_script[0][0])
        lid_confidence = lid_label_script[1][0]
        return lid_label, lid_confidence
    return None, None


@pytest.mark.skipif(not os.path.exists(MODEL_PATH), reason="GlotLID model not downloaded")
def test_lid_matches_glotweb():
    model = lid.load_model(MODEL_PATH)
    for text in SAMPLES:
        got = lid.predict(model, text)
        exp = glotweb_language_predict(model, text)
        assert got[0] == exp[0] and got[1] == pytest.approx(float(exp[1]))
    assert lid.predict(model, None) == (None, None)
    assert lid.predict(model, SAMPLES[2])[0] == "ben_Beng"


def test_urlnorm_empty_path_is_root():
    assert normalize_url("https://www.A.com") == normalize_url("http://a.com/") == "http://a.com/"


def test_scope_www_subdomain_of_seed():
    assert in_scope("http://www.bbc.com/x", ["http://bbc.com"])
    assert not in_scope("http://bbc.com/x", ["http://www.bbc.com"])
