import json
import os
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.loop_crawler import (ConstantScorer, Frontier, LoopCrawler, Novelty, load_config, load_blocklist,
                              pattern_keys)

LANG = "xxx_Latn"
N_PAGES = 12
TEXT = "This is a sample paragraph of text for the extractor to find. " * 12


class Handler(SimpleHTTPRequestHandler):
    log = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.headers.get("Host", "").startswith("127.0.0.1"):  # one logical host
            Handler.log.append((time.monotonic(), self.path))
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", "/p1.html")
            self.end_headers()
            return
        super().do_GET()


def page(links):
    body = "".join('<p>%s <a href="%s">link %s</a></p>' % (TEXT, l, l) for l in links)
    return "<html><body>%s</body></html>" % body


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "www"
    (root / "private").mkdir(parents=True)
    (root / "robots.txt").write_text("User-agent: *\nDisallow: /private/\n")
    (root / "private" / "x.html").write_text(page([]))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
    port = srv.server_address[1]
    base = "http://127.0.0.1:%d" % port
    (root / "index.html").write_text(page(
        ["/p1.html", "/missing.html", "/redir", "/private/x.html",
         "http://localhost:%d/y.html" % port, "/p2.html", "/p3.html", "/p1.html#dup"]))
    for i in range(1, N_PAGES + 1):
        (root / ("p%d.html" % i)).write_text(page(
            ["/p%d.html" % j for j in (i + 3, i + 5) if j <= N_PAGES] + ["/index.html"]))
    Handler.log = []
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield base, port
    srv.shutdown()


def stub_lid(text):
    return LANG, 0.9


def run(crawler, site, tmp_path, budget, workers=1, interval=0.0, scorer=None, name="out"):
    base, port = site
    out = str(tmp_path / name)
    seeds = [base + "/index.html", "http://localhost:%d/" % port]
    c = LoopCrawler(crawler, LANG, seeds, budget, out, scorer=scorer, lid_predict=stub_lid,
                    blocklist=["localhost"], workers=workers, host_interval=interval)
    n = c.run()
    fetches = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    links = [json.loads(l) for l in open(os.path.join(out, "links.jsonl"))]
    return c, n, fetches, links, out


def test_c_equals_b_with_constant_score(site, tmp_path):
    _, _, fb, _, _ = run("B", site, tmp_path, 40, name="b")
    _, _, fc, _, _ = run("C", site, tmp_path, 40, scorer=ConstantScorer(0.3), name="c")
    ub = [f["url"] for f in fb]
    assert ub == [f["url"] for f in fc]
    assert len(ub) > 10
    assert [f["fetch_idx"] for f in fb] == list(range(1, len(fb) + 1))


def test_c_orders_by_score(site, tmp_path):
    base, _ = site
    sc = lambda rec: 1.0 if rec["dst_url"].endswith("p3.html") else 0.1
    _, _, fc, _, _ = run("C", site, tmp_path, 3, scorer=sc)
    assert fc[0]["url"].endswith("/index.html")
    assert fc[1]["url"].endswith("/p3.html")


def test_budget_exact_with_threads_and_failures(site, tmp_path):
    for b in (5, 9, 15):
        c, n, fetches, _, _ = run("B", site, tmp_path, b, workers=10, name="o%d" % b)
        assert n == b == len(fetches)
        assert sorted(f["fetch_idx"] for f in fetches) == list(range(1, b + 1))
    assert any(f["status"] == 404 for f in fetches)  # failed fetch counted
    assert any(f["final_url"].endswith("/p1.html") and f["url"].endswith("/redir") for f in fetches)


def test_stops_when_frontier_empty(site, tmp_path):
    c, n, fetches, links, _ = run("B", site, tmp_path, 1000, workers=10)
    assert n == len(fetches) < 1000
    assert all(f["verified"] for f in fetches if f["status"] == 200 and f["text_len"])


def test_robots_and_blocklist_skips_are_not_fetches(site, tmp_path):
    c, n, fetches, links, _ = run("B", site, tmp_path, 1000, workers=4)
    assert not any("/private/" in f["url"] or "localhost" in f["url"] for f in fetches)
    assert not any("/private/" in p for _, p in Handler.log)
    assert any(p == "/robots.txt" for _, p in Handler.log)
    assert c.stats["skipped_robots"] >= 1 and c.stats["skipped_blocklist"] >= 1
    # Link records still written for skipped targets; one record per distinct dst_url per page
    idx = [l for l in links if l["src_url"].endswith("/index.html")]
    dsts = [l["dst_url"] for l in idx]
    assert len(dsts) == len(set(dsts))
    assert any("/private/x.html" in d for d in dsts)
    assert next(l for l in idx if l["dst_url"].endswith("/p1.html"))["anchor"] == "link /p1.html"
    assert fetches[0]["n_links"] == len(idx)
    assert not any(f["error"] for f in fetches)


def test_per_host_interval(site, tmp_path):
    run("B", site, tmp_path, 4, workers=10, interval=1.0)
    ts = sorted(t for t, _ in Handler.log)
    assert len(ts) >= 4
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    assert min(gaps) >= 0.95
    assert load_config()["host_interval_s"] == 1.0


def test_warc_written(site, tmp_path):
    from warcio.archiveiterator import ArchiveIterator
    _, n, _, _, out = run("B", site, tmp_path, 4)
    with open(os.path.join(out, "crawl.warc.gz"), "rb") as f:
        bodies = [r.content_stream().read() for r in ArchiveIterator(f)]
    assert len(bodies) == n
    assert b"sample paragraph" in bodies[0]


def test_frontier_max_score_and_order():
    f = Frontier("C")
    f.add("a", "a", 0.2)
    f.add("b", "b", 0.5)
    f.add("c", "c", 0.5)
    f.add("a", "a", 0.9)  # raises
    f.add("b", "b", 0.1)  # lower: ignored
    f.add("s", "s", float("inf"))
    assert [f.pop()[0] for _ in range(4)] == ["s", "a", "b", "c"]
    assert f.pop() is None


def test_blocklist_file():
    bl = load_blocklist()
    assert len(bl) > 50 and "" not in bl


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(load_config()["glotlid_model_path"]), reason="no model")
def test_real_lid(site, tmp_path):
    from src import lid
    model = lid.load_model(load_config()["glotlid_model_path"])
    base, port = site
    c = LoopCrawler("B", "eng_Latn", [base + "/index.html"], 3, str(tmp_path / "real"),
                    lid_predict=lambda t: lid.predict(model, t), blocklist=[], host_interval=0)
    c.run()
    recs = [json.loads(l) for l in open(str(tmp_path / "real" / "fetches.jsonl"))]
    assert recs[0]["lid_label"] == "eng_Latn" and recs[0]["verified"]


def test_links_resolve_against_requested_url_after_cross_host_redirect(tmp_path):
    """Seed on host X redirects to host Y. Relative links must resolve against X (as crawler A)."""
    class H(Handler):
        def do_GET(self):
            port = self.server.server_address[1]
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:%d/real" % port)
                self.end_headers()
            elif self.path == "/real":
                self._send(page(["/a", "/b"]))
            elif self.path in ("/a", "/b"):
                self._send(page([]))
            else:
                self.send_error(404)

        def _send(self, html):
            b = html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        for crawler in ("B", "C"):
            out = str(tmp_path / crawler)
            c = LoopCrawler(crawler, LANG, ["http://localhost:%d/start" % port], 10, out,
                            scorer=(ConstantScorer(0.3) if crawler == "C" else None),
                            lid_predict=stub_lid, blocklist=[], workers=1, host_interval=0.0)
            c.run()
            urls = [json.loads(l)["url"] for l in open(os.path.join(out, "fetches.jsonl"))]
            assert "http://localhost:%d/a" % port in urls
            assert "http://localhost:%d/b" % port in urls
            assert len(urls) == 3
    finally:
        srv.shutdown()


def test_analyze_exception_keeps_fetch_record(site, tmp_path, monkeypatch):
    """An error in link analysis must not lose the fetch record (run ended at budget-1)."""
    orig = LoopCrawler._analyze
    calls = []

    def bad(self, rec, html, idx):
        calls.append(idx)
        if len(calls) == 2:
            raise KeyError(123)
        return orig(self, rec, html, idx)

    monkeypatch.setattr(LoopCrawler, "_analyze", bad)
    c, n, fetches, _, _ = run("B", site, tmp_path, 6)
    assert n == len(fetches) == 6
    assert sorted(f["fetch_idx"] for f in fetches) == list(range(1, 7))
    assert any((f["error"] or "").startswith("AnalyzeError") for f in fetches)


# ---------------- CN ----------------
def test_pattern_keys():
    assert pattern_keys("http://br.wikipedia.org/wiki/Dibar:KemmoùKar/Abc") == [
        "P|br.wikipedia.org/wiki/Dibar:KemmoùKar", "L|wikipedia.org/Abc"]
    assert pattern_keys("http://br.m.wikipedia.org/wiki/Abc")[1] == "L|wikipedia.org/Abc"
    assert pattern_keys("http://brezhoneg.bzh/UTB_FS/3/p.htm?a=1") == [
        "P|brezhoneg.bzh/UTB_FS/3", "L|brezhoneg.bzh/p.htm?a=1"]
    assert pattern_keys("http://example.org/") == ["P|example.org"]  # empty last segment: no leaf


def test_novelty_factor_and_record():
    nv = Novelty()
    u = "http://x.org/d/a"
    assert nv.factor(u) == 1.0
    assert nv.record("http://x.org/d/b", "h1") is True
    assert nv.record("http://x.org/d/c", "h1") is False  # dup text
    assert nv.record("http://x.org/d/e", None) is True  # null sha1 = novel
    # Parent P|x.org/d: n=3, u=2 -> 3/4 ; leaf L|x.org/a: unseen -> 1
    assert abs(nv.factor(u) - 0.75) < 1e-12


def test_cn_no_duplicates_same_order_as_c():
    nv = Novelty()
    fc, fn = Frontier("C"), Frontier("CN", nv)
    for i, sc in enumerate([0.3, 0.9, 0.9, 0.1, 0.5]):
        u = "http://h%d.org/p%d" % (i, i)
        fc.add(u, u, sc)
        fn.add(u, u, sc)
    oc = [fc.pop()[0] for _ in range(5)]
    on = [fn.pop()[0] for _ in range(5)]
    assert oc == on
    assert fn.pop() is None


def test_cn_duplicate_key_moves_queued_urls_back():
    nv = Novelty()
    f = Frontier("CN", nv)
    a1, a2, b = "http://x.org/dup/1", "http://x.org/dup/2", "http://y.org/z/1"
    f.add(a1, a1, 0.9)
    f.add(a2, a2, 0.8)
    f.add(b, b, 0.5)
    nv.record("http://x.org/dup/0", "h")
    nv.record("http://x.org/dup/00", "h")  # dup: parent P|x.org/dup has n=2, u=1 -> factor 2/3
    nv.record("http://x.org/dup/000", "h")  # n=3, u=1 -> 0.5; 0.8*0.5 = 0.4 < 0.5
    url, eff, base, nov = f.pop()
    assert url == b
    assert abs(nov - 1.0) < 1e-12
    url, eff, base, nov = f.pop()
    assert url == a1 and abs(base - 0.9) < 1e-12 and abs(nov - 0.5) < 1e-12
    assert f.pop()[0] == a2
    assert f.pop() is None


def test_cn_lazy_repush_terminates_and_keeps_tie_order():
    nv = Novelty()
    f = Frontier("CN", nv)
    urls = ["http://x.org/d/%d" % i for i in range(50)]
    for u in urls:
        f.add(u, u, 0.5)
    for i in range(5):
        nv.record("http://x.org/d/z%d" % i, "same")
    got = [f.pop()[0] for _ in range(50)]
    assert got == urls  # all fell by the same factor: discovery order stays
    assert f.pop() is None


def test_cn_crawl_matches_c_when_texts_are_new(site, tmp_path, monkeypatch):
    # The test site repeats texts, so treat every text as new (null sha1 = novel).
    orig = Novelty.record
    monkeypatch.setattr(Novelty, "record", lambda self, norm, sha: orig(self, norm, None))
    _, _, fc, _, _ = run("C", site, tmp_path, 40, scorer=ConstantScorer(0.3), name="c")
    _, _, fn, _, _ = run("CN", site, tmp_path, 40, scorer=ConstantScorer(0.3), name="cn")
    assert [f["url"] for f in fc] == [f["url"] for f in fn]
    assert all("base_score" in f and "novelty" in f for f in fn)


def _run_scope(site, tmp_path, scope, name, default=False):
    base, port = site
    out = str(tmp_path / name)
    kw = {} if default else {"scope": scope}
    c = LoopCrawler("B", LANG, [base + "/index.html"], 1000, out, lid_predict=stub_lid,
                    blocklist=[], workers=1, host_interval=0.0, **kw)
    c.run()
    fetches = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    links = [json.loads(l) for l in open(os.path.join(out, "links.jsonl"))]
    return fetches, links


def test_scope_seed_default_stays_on_seed_hosts(site, tmp_path):
    """Default scope is the GlotWeb rule (design 5.2). The localhost link is a new host."""
    f_def, l_def = _run_scope(site, tmp_path, None, "def", default=True)
    f_seed, l_seed = _run_scope(site, tmp_path, "seed", "seed")
    assert [f["url"] for f in f_def] == [f["url"] for f in f_seed]
    assert [l["dst_url"] for l in l_def] == [l["dst_url"] for l in l_seed]
    assert all("127.0.0.1" in f["url"] for f in f_seed)
    assert not any("localhost" in l["dst_url"] for l in l_seed)


def test_scope_open_follows_new_hosts(site, tmp_path):
    """Open scope (design v1 6.4) logs and fetches links to a host that is not a seed host."""
    base, port = site
    f_open, l_open = _run_scope(site, tmp_path, "open", "open")
    f_seed, _ = _run_scope(site, tmp_path, "seed", "seed")
    new = "http://localhost:%d/y.html" % port
    assert any(l["dst_url"] == new for l in l_open)
    assert any(f["url"] == new for f in f_open)
    assert len(f_open) == len(f_seed) + 1


def test_in_scope_open():
    from src.scope import in_scope_open
    assert in_scope_open("https://example.org/a")
    assert in_scope_open("HTTP://x.y/")
    assert not in_scope_open("mailto:a@b.c")
    assert not in_scope_open("ftp://x.y/")
    assert not in_scope_open("https:///nohost")
    assert not in_scope_open("https://x.y/" + "a" * 65536)
