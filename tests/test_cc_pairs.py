"""Tests for src/cc_pairs.py. No network."""
import io
import json

from warcio.statusandheaders import StatusAndHeaders
from warcio.warcwriter import WARCWriter

from src import cc_pairs as cp


def warc_bytes(url, html):
    buf = io.BytesIO()
    w = WARCWriter(buf, gzip=True)
    hdr = StatusAndHeaders("200 OK", [("Content-Type", "text/html; charset=utf-8")], protocol="HTTP/1.1")
    w.write_record(w.create_warc_record(url, "response", payload=io.BytesIO(html.encode()),
                                        http_headers=hdr))
    return buf.getvalue()


PAGE = ('<html><body><p>Hello <a href="/iu/a" hreflang="iu">Link A</a> world</p>'
        '<p><a href="http://other.org/x">out</a> <a href="mailto:a@b.c">m</a></p></body></html>')


def test_parse_record_scope_and_context():
    data = warc_bytes("http://site.ca/en/", PAGE)
    html, uri, links = cp.parse_record(data, True)
    assert uri == "http://site.ca/en/"
    assert [l["dst_url"] for l in links] == ["http://site.ca/iu/a"]
    assert links[0]["anchor"] == "Link A"
    assert links[0]["ctx_left"] == "Hello" and links[0]["ctx_right"] == "world"
    assert links[0]["attrs"] == {"hreflang": "iu"}
    assert cp.parse_record(data, False)[2] == []


def recs(n, length=100):
    return [dict(url="http://s.ca/%d" % i, norm="http://s.ca/%d" % i, path="p", offset=i,
                 length=length) for i in range(n)]


def test_sample_sources_caps_and_seed():
    r = recs(50)
    a = cp.sample_sources(r, 10, 10**9, 1)
    assert len(a) == 10 and a == cp.sample_sources(r, 10, 10**9, 1)
    assert a != cp.sample_sources(r, 10, 10**9, 2)
    assert len(cp.sample_sources(r, 10, 350, 1)) == 3  # byte cap


def test_plan_targets_caps_and_priority():
    idx = {x["norm"]: x for x in recs(10)}
    links = {"http://s.ca/0": [{"dst_url": "http://s.ca/1"}, {"dst_url": "http://s.ca/2"},
                               {"dst_url": "http://s.ca/99"}, {"dst_url": "http://s.ca/0"}],
             "http://s.ca/3": [{"dst_url": "http://s.ca/2"}]}
    plan, n = cp.plan_targets(links, idx, {"http://s.ca/0", "http://s.ca/3"}, 10, 10**9, 1)
    assert n == 2 and plan[0]["norm"] == "http://s.ca/2"  # two incoming sources first
    assert len(cp.plan_targets(links, idx, set(), 1, 10**9, 1)[0]) == 1  # record budget
    assert cp.plan_targets(links, idx, set(), 10, 150, 1)[0].__len__() == 1  # byte budget


def test_exclusion():
    ex = {"canada.ca"}
    assert cp.is_excluded("www.canada.ca", ex) and cp.is_excluded("parks.canada.ca", ex)
    assert not cp.is_excluded("xcanada.ca", ex) and not cp.is_excluded("other.ca", ex)


def test_build_pairs_join_and_leak():
    L = lambda d, a="x": {"dst_url": d, "anchor": a, "ctx_left": "l", "ctx_right": "r", "attrs": {}}
    links = {"http://s.ca/0": [L("https://www.s.ca/1"), L("http://s.ca/1", "dup"), L("http://s.ca/2"),
                               L("http://s.ca/0"), L("http://bad.s.ca/z")]}
    labels = {"http://s.ca/0": ("eng_Latn", 0.9), "http://s.ca/1": ("ike_Cans", 0.8),
              "http://bad.s.ca/z": ("ike_Cans", 0.9)}
    pairs, c = cp.build_pairs(links, labels, {"http://s.ca/0": "s.ca"}, "ike_Cans", "s.ca", {"bad.s.ca"})
    assert len(pairs) == 1  # dup dropped, unlabeled dropped, self link dropped, leak dropped
    p = pairs[0]
    assert p["label"] == "ike_Cans" and p["lid_conf"] == 0.8 and p["src_lid_label"] == "eng_Latn"
    assert p["crawl_lang"] == "ike_Cans" and p["host"] == "s.ca" and p["anchor"] == "x"
    assert c["removed_leak"] == 1 and c["self_links"] == 1


class FakeFetcher:
    requests = 0

    def __init__(self, pages):
        self.pages = pages

    def get(self, rec):
        self.requests += 1
        return self.pages[rec["url"]]


def test_process_host_end_to_end_and_resume(tmp_path):
    a, b, c = "http://s.ca/a", "http://s.ca/b", "http://s.ca/c"
    pages = {
        a: warc_bytes(a, '<a href="/b">to b</a><a href="/c">to c</a>TEXT-ike'),
        b: warc_bytes(b, "TEXT-ike"), c: warc_bytes(c, "TEXT-eng")}
    index = [dict(url=u, norm=u, path="p", offset=0, length=len(pages[u])) for u in (a, b, c)]
    lid = lambda m, t: ("ike_Cans", 0.9) if "ike" in t else ("eng_Latn", 0.95)
    cfg = dict(sources=1, max_records=10)
    # Seed 0 picks some source; force it by one-record index for step 1
    fetcher = FakeFetcher(pages)
    calls = []

    def index_fn(host, mrb):
        calls.append(host)
        return index

    st = cp.process_host("s.ca", "ike_Cans", str(tmp_path), set(), {**cfg, "sources": 3},
                         fetcher=fetcher, index_fn=index_fn, text_fn=lambda h: h, lid_fn=lid)
    assert st["records"] == 3 and st["source_pages"] == 3 and st["pairs"] == 2
    assert st["positives"] == 1 and st["targets_fetched"] == 0
    lines = (tmp_path / "ike_Cans" / "s.ca.pairs.jsonl").read_text().splitlines()
    assert {json.loads(x)["label"] for x in lines} == {"ike_Cans", "eng_Latn"}
    # Resume: no second index call
    st2 = cp.process_host("s.ca", "ike_Cans", str(tmp_path), set(), index_fn=index_fn)
    assert st2 == st and len(calls) == 1


def test_process_host_step2_and_excluded_host(tmp_path):
    a, b = "http://s.ca/a", "http://s.ca/b"
    pages = {a: warc_bytes(a, '<a href="/b">to b</a>x'), b: warc_bytes(b, '<a href="/a">to a</a>ike')}
    index = [dict(url=u, norm=u, path="p", offset=0, length=len(pages[u])) for u in (a, b)]
    lid = lambda m, t: ("ike_Cans", 0.9) if "ike" in t else ("eng_Latn", 0.95)
    # Step 1 holds only a (cap of one source); step 2 must fetch b
    st = cp.process_host("s.ca", "ike_Cans", str(tmp_path), set(), dict(sources=1),
                         fetcher=FakeFetcher(pages),
                         index_fn=lambda h, m: [index[0], index[1]][:2], text_fn=lambda h: h,
                         lid_fn=lid)
    # Either page is the source; the other page is fetched in step 2
    assert st["source_pages"] == 1 and st["targets_fetched"] == 1 and st["pairs"] == 1
    assert st["records"] == 2 and st["http_requests"] == 2
    st = cp.process_host("bad.ca", "ike_Cans", str(tmp_path), {"bad.ca"})
    assert st["status"] == "excluded_host" and st["pairs"] == 0


# ---------------------------------------------------------------- "other" sample
def _groups(n):
    return [dict(file="f%d" % i, rg=0, smin="a", smax="b", read_bytes=10) for i in range(n)]


def test_other_hosts_excludes_dedups_and_is_seeded():
    hosts = {"f0": ["www.good.com", "panel.org", "sub.panel.org", "nodot", "a.com", None],
             "f1": ["good.com", "b.com", "c.com"], "f2": ["d.com"]}
    kw = dict(order_fn=lambda f, s: _groups(3), rg_fn=lambda rg: hosts[rg["file"]],
              groups_per_batch=2)
    st = {}
    out = list(cp.other_hosts({"panel.org"}, 5, stats=st, **kw))
    assert sorted(out) == ["a.com", "b.com", "c.com", "d.com", "good.com"]  # dedup, www stripped
    assert out == list(cp.other_hosts({"panel.org"}, 5, **kw))
    assert out != list(cp.other_hosts({"panel.org"}, 6, **kw))
    assert st == {"row_groups": 3, "est_index_bytes": 30}


def test_all_excluded_hosts(tmp_path):
    (tmp_path / "seeds").mkdir()
    (tmp_path / "seeds" / "xx_Latn.txt").write_text("https://www.seed.org/a\n")
    (tmp_path / "seeds" / "xx_Latn.checks.jsonl").write_text("{}\n")
    ar = tmp_path / "A" / "yy_Latn"
    ar.mkdir(parents=True)
    (ar / "fetches.jsonl").write_text(json.dumps({"url": "http://crawl.net/x"}) + "\n")
    (tmp_path / "hosts_zz.tsv").write_text("host\tn\nglot.com\t3\n")
    ex = cp.all_excluded_hosts(str(tmp_path / "seeds"), str(tmp_path / "A"), str(tmp_path))
    assert ex == {"seed.org", "crawl.net", "glot.com"}


def test_run_other_target_resume_and_exhaustion(tmp_path):
    pages, index = {}, {}
    for h in ("h1.com", "h2.com", "h3.com"):
        a, b = "http://%s/a" % h, "http://%s/b" % h
        pages[a] = warc_bytes(a, '<a href="/b">b</a>x')
        pages[b] = warc_bytes(b, "y")
        index[h] = [dict(url=u, norm=u, path="p", offset=0, length=len(pages[u])) for u in (a, b)]
    kw = dict(fetcher=FakeFetcher(pages), index_fn=lambda h, m: index[h], text_fn=lambda h: h,
              lid_fn=lambda m, t: ("eng_Latn", 0.9))
    cfg = dict(sources=5)
    it = lambda *h: iter(h)
    # Each host gives 1 pair (a links to b); stop at target 2
    total, done = cp.run_other(str(tmp_path), 2, set(), cfg, 1, host_iter=it("h1.com", "h2.com", "h3.com"), **kw)
    assert total == 2 and done == ["h1.com", "h2.com"]
    row = json.loads((tmp_path / "_other" / "h1.com.pairs.jsonl").read_text().splitlines()[0])
    assert row["crawl_lang"] == "other" and row["host"] == "h1.com"
    # Resume: h1 and h2 are skipped but count; h3 runs
    total, done = cp.run_other(str(tmp_path), 3, set(), cfg, 1, host_iter=it("h1.com", "h2.com", "h3.com"), **kw)
    assert total == 3 and done == ["h3.com"]
    # Exhausted list before target
    total, done = cp.run_other(str(tmp_path), 99, set(), cfg, 1, host_iter=it("h1.com"), **kw)
    assert total == 3 and done == []
    # Max_hosts
    total, done = cp.run_other(str(tmp_path), 99, {"x.com"}, cfg, 1, host_iter=it("x.com", "h1.com"),
                               max_hosts=1, **kw)
    assert done == ["x.com"]
    assert json.load(open(tmp_path / "_other" / "x.com.stats.json"))["status"] == "excluded_host"


def test_excluded_hosts_reads_every_a_run_dir(tmp_path):
    for d, lang, host in (("A8", "xx_Latn", "pilot.net"), ("A16", "yy_Latn", "panel.net")):
        r = tmp_path / d / lang
        r.mkdir(parents=True)
        (r / "fetches.jsonl").write_text(json.dumps({"url": "http://%s/x" % host}) + "\n")
    runs = [str(tmp_path / "A8"), str(tmp_path / "A16")]
    assert cp.excluded_hosts("yy_Latn", str(tmp_path / "seeds"), runs) == {"panel.net"}
    assert cp.excluded_hosts("xx_Latn", str(tmp_path / "seeds"), runs) == {"pilot.net"}
    assert cp.all_excluded_hosts(str(tmp_path / "seeds"), runs, [str(tmp_path)]) == {"pilot.net", "panel.net"}
    assert cp.A_RUNS[1].endswith("runs/e16/A")


def test_run_hosts_stop_rule(tmp_path):
    # D10: stop before a new host once the label has >= N positives; hosts with stats are still read
    calls = []

    def fake(h, lang, out, excl, cfg, model=None):
        calls.append(h)
        st = dict(host=h, positives=3)
        d = tmp_path / lang
        d.mkdir(exist_ok=True)
        (d / (h + ".stats.json")).write_text(json.dumps(st))
        return st

    n = cp.run_hosts(["a.com", "B.com", "c.com", "d.com"], "x_Latn", str(tmp_path), set(), {},
                           stop_positives=5, process_fn=fake)
    assert calls == ["a.com", "b.com"] and n == 6
    mark = json.loads((tmp_path / "x_Latn" / cp.STOP_MARK).read_text())
    assert mark["positives"] == 6 and mark["next_host"] == "c.com"
    calls.clear()
    n = cp.run_hosts(["a.com", "b.com", "c.com"], "x_Latn", str(tmp_path), set(), {},
                           stop_positives=None, process_fn=fake)
    assert calls == ["a.com", "b.com", "c.com"] and n == 9
