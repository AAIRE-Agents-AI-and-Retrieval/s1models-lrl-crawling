import io
from collections import Counter

from src import cc_data as cc
from src.urlnorm import normalize_url


def _warc_bytes(records):
    from warcio.warcwriter import WARCWriter
    buf = io.BytesIO()
    w = WARCWriter(buf, gzip=True)
    for kind, uri, payload, headers in records:
        if kind == "response":
            rec = w.create_warc_record(uri, "response", payload=io.BytesIO(payload),
                                       http_headers=headers)
        else:
            rec = w.create_warc_record(uri, kind, payload=io.BytesIO(payload),
                                       warc_content_type="text/plain")
        w.write_record(rec)
    return buf.getvalue()


def test_iter_wet_docs():
    data = _warc_bytes([("conversion", "http://a.org/x", "Hallo\nWelt".encode(), None),
                        ("conversion", "http://b.org/", b"Second", None)])
    docs = list(cc.iter_wet_docs(io.BytesIO(data)))
    assert docs == [("http://a.org/x", "Hallo\nWelt"), ("http://b.org/", "Second")]


class FakeModel:
    def predict(self, text):
        assert "\n" not in text
        if "deutsch" in text:
            return ["__label__deu_Latn"], [0.95]
        return ["__label__eng_Latn"], [0.5]


def test_label_docs_threshold_and_norm():
    docs = [("https://www.A.org/x/", "ein deutsch\nsatz"), ("http://b.org", "low"),
            ("http://c.org", "  ")]
    out = list(cc.label_docs(FakeModel(), docs))
    assert out[0] == {"url_norm": "http://a.org/x", "lid_label": "deu_Latn", "lid_conf": 0.95}
    assert out[1] is None and out[2] is None


def _wat(src="http://bbc.com/p", links=None, typ="response"):
    return {"Container": {"Filename": "F.warc.gz", "Offset": "1000",
                          "Gzip-Metadata": {"Deflate-Length": "500"}},
            "Envelope": {"WARC-Header-Metadata": {"WARC-Type": typ, "WARC-Target-URI": src},
                         "Payload-Metadata": {"HTTP-Response-Metadata": {"HTML-Metadata": {
                             "Links": links or []}}}}}


def test_parse_wat_record():
    p = cc.parse_wat_record(_wat())
    assert p["src_url"] == "http://bbc.com/p" and p["offset"] == 1000 and p["length"] == 500
    assert cc.parse_wat_record(_wat(typ="request")) is None
    no_html = {"Envelope": {"WARC-Header-Metadata": {"WARC-Type": "response",
                                                     "WARC-Target-URI": "http://x"}}}
    assert cc.parse_wat_record(no_html) is None


def test_pair_rows_filters():
    links = [
        {"path": "A@/href", "url": "http://bbc.com/news/", "text": "News"},
        {"path": "A@/href", "url": "https://www.bbc.com/news#top", "text": "dup"},
        {"path": "IMG@/src", "url": "http://bbc.com/i.png"},
        {"path": "A@/href", "url": "/relative", "text": "rel"},
        {"path": "A@/href", "url": "http://other.org/news", "text": "out of scope"},
        {"path": "A@/href", "url": "http://bbc.com/nolabel", "text": "x"},
        {"path": "A@/href", "url": "http://bbc.com/p", "text": "self"},
        {"path": "A@/href", "url": "http://bbc.com.cn/y", "text": "suffix rule"},
    ]
    labels = {"http://bbc.com/news": ("eng_Latn", 0.9), "http://other.org/news": ("eng_Latn", 0.9),
              "http://bbc.com/p": ("cym_Latn", 0.8), "http://bbc.com.cn/y": ("zho_Hans", 0.9)}
    st = Counter()
    rows = list(cc.pair_rows(cc.parse_wat_record(_wat(links=links)), labels, st, "d/warc/"))
    # The suffix rule keeps bbc.com.cn only if the target host ends with the source host
    assert [r["dst_norm"] for r in rows] == ["http://bbc.com/news"]
    r = rows[0]
    assert r["src_label"] == "cym_Latn" and r["dst_label"] == "eng_Latn"
    assert r["warc_path"] == "d/warc/F.warc.gz" and r["anchor_wat"] == "News"
    assert st["links_a_href"] == 7 and st["links_absolute"] == 6


def test_pair_rows_null_source_label():
    labels = {"http://bbc.com/news": ("eng_Latn", 0.9)}
    links = [{"path": "A@/href", "url": "http://bbc.com/news", "text": "n"}]
    rows = list(cc.pair_rows(cc.parse_wat_record(_wat(links=links)), labels, Counter()))
    assert rows[0]["src_label"] is None and rows[0]["src_conf"] is None


def test_parse_warc_response_and_context():
    html = ('<html><body><p>Left text <a href="/b?x=1#f" hreflang="cy">Anchor</a> right text.</p>'
            '<p><a href="http://z.org/">z</a></p></body></html>').encode()
    from warcio.statusandheaders import StatusAndHeaders
    h = StatusAndHeaders("200 OK", [("Content-Type", "text/html; charset=utf-8")],
                         protocol="HTTP/1.1")
    data = _warc_bytes([("response", "http://s.org/a", html, h)])
    uri, text = cc.parse_warc_response(data)
    assert uri == "http://s.org/a" and "Anchor" in text
    found = cc.match_context(text, uri, {normalize_url("http://s.org/b?x=1")})
    l = found["http://s.org/b?x=1"]
    assert l["anchor"] == "Anchor" and l["ctx_left"] == "Left text"
    assert l["ctx_right"] == "right text." and l["attrs"] == {"hreflang": "cy"}


def test_decode_html_charset():
    assert cc.decode_html("äö".encode("latin-1"), "text/html; charset=iso-8859-1") == "äö"
    assert cc.decode_html(b'<meta charset="windows-1252">\xe4').endswith("ä")
    assert cc.decode_html(b"\xff\xfe bad") is not None


def test_select_and_wat_path():
    paths = ["crawl-data/C/segments/S2/wet/f-00001.warc.wet.gz",
             "crawl-data/C/segments/S1/wet/f-00002.warc.wet.gz",
             "crawl-data/C/segments/S1/wet/f-00000.warc.wet.gz"]
    sel = cc.select_paths(paths, ["S1"], 1)
    assert sel == ["crawl-data/C/segments/S1/wet/f-00000.warc.wet.gz"]
    assert cc.wet_to_wat(sel[0]) == "crawl-data/C/segments/S1/wat/f-00000.warc.wat.gz"
    assert cc.segment_of(sel[0]) == "S1"


def test_panel_and_leakage(tmp_path):
    lab = tmp_path / "l.parquet"
    o = cc.ParquetOut(str(lab), {"url_norm": "string", "lid_label": "string",
                                 "lid_conf": "float32"})
    for i in range(30):
        o.write({"url_norm": "http://e%d.org/" % i,
                 "lid_label": "cym_Latn" if i < 2 else "eng_Latn", "lid_conf": 0.9})
    o.close()
    panel = tmp_path / "panel.txt"
    panel.write_text("cym_Latn\n")
    out = tmp_path / "p.parquet"
    cc.main(["panel", "--labels", str(lab), "--panel", str(panel), "--other-factor", "3",
             "--out", str(out)])
    rows = list(cc.read_parquet_rows(str(out)))
    assert sum(r["lid_label"] == "cym_Latn" for r in rows) == 2
    assert sum(r["lid_label"] == "eng_Latn" for r in rows) == 6  # 3 x largest panel class (2)

    pairs = tmp_path / "pairs.parquet"
    schema = {c: "string" for c in cc.PAIR_COLS}
    schema.update(src_conf="float32", dst_conf="float32", warc_offset="int64",
                  warc_length="int64")
    o = cc.ParquetOut(str(pairs), schema)
    base = dict.fromkeys(cc.PAIR_COLS)
    for s, d in [("http://www.bad.org/a", "http://www.bad.org/b"),
                 ("http://ok.org/a", "http://ok.org/b"),
                 ("http://ok.org/a", "http://bad.org/x")]:
        o.write(dict(base, src_url=s, dst_url=d))
    o.close()
    hosts = tmp_path / "h.txt"
    hosts.write_text("bad.org\n")
    res = tmp_path / "clean.parquet"
    cc.main(["leakage", "--pairs", str(pairs), "--hosts", str(hosts), "--out", str(res)])
    kept = list(cc.read_parquet_rows(str(res)))
    assert [r["src_url"] for r in kept] == ["http://ok.org/a"]
    assert kept[0]["dst_url"] == "http://ok.org/b"
