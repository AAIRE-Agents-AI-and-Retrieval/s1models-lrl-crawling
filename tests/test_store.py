"""Store reader, replay fetch backend and oracle scorer (design 5)."""
import gzip
import importlib.util
import json
import os
import threading
import types
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from src.loop_crawler import ConstantScorer, LoopCrawler
from src.store import (BoundaryMiss, ClosedGraph, OracleScorer, ReplaySession, Store, link_targets,
                       open_store)
from src.linkctx import extract_links

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANG = "xxx_Latn"
TEXT = "This is a sample paragraph of text for the extractor to find. " * 12


def _load_build():
    path = os.path.join(ROOT, "scripts", "build_store.py")
    if not os.path.exists(path):  # release layout
        path = os.path.join(ROOT, "scripts", "build_needs_live_web", "build_store.py")
    spec = importlib.util.spec_from_file_location("build_store", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def row(con, url, norm=None, status=200, location=None, body=None, ctype="text/html; charset=utf-8",
        lid=None, conf=None, kind="site", error=None):
    from src.urlnorm import normalize_url
    hdrs = [["Content-Type", ctype]] + ([["Location", location]] if location else [])
    con.execute("INSERT INTO pages (url, norm, kind, owner, status, error, reason, location, ctype, headers,"
                " nbytes, body, ts, lid_label, lid_conf, pf_blocklist, pf_ccbot) VALUES"
                " (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,0)",
                (url, norm or normalize_url(url), kind, "a.org", status, error, "OK", location, ctype,
                 json.dumps(hdrs), len(body or b""), gzip.compress(body) if body else None, "t", lid, conf))


@pytest.fixture
def small_store(tmp_path):
    p = str(tmp_path / "s.sqlite")
    con = open_store(p)
    row(con, "http://a.org/", status=301, location="https://a.org/")  # same norm: no replay loop
    row(con, "https://a.org/", body=b"<html><a href='/x'>x</a></html>", lid=LANG, conf=0.9)
    row(con, "https://a.org/x", body=b"<html>x</html>", lid="fra_Latn", conf=0.95)
    row(con, "https://a.org/r", status=302, location="https://a.org/x")
    row(con, "https://a.org/err", status=None, error="ReadTimeout", ctype=None)
    con.execute("INSERT INTO robots VALUES ('https://a.org', 200, NULL, 'User-agent: *\nDisallow: /p/', 't')")
    con.commit()
    con.close()
    return Store(p)


def test_lookup_exact_norm_and_miss(small_store):
    s = small_store
    assert s.lookup("https://a.org/x")["status"] == 200
    assert s.lookup("http://www.a.org/x/")["url"] == "https://a.org/x"  # norm fallback
    assert s.lookup("https://www.a.org/")["url"] == "https://a.org/"  # norm hit resolved past the 301
    assert s.lookup("https://b.org/") is None
    assert s.terminal("https://a.org/r")["url"] == "https://a.org/x"
    assert s.body("https://a.org/x") == b"<html>x</html>"


def test_fingerprint_detects_write(small_store):
    fp = small_store.fingerprint()
    assert fp == small_store.fingerprint() and fp[2] is False
    con = open_store(small_store.path)
    row(con, "https://a.org/new", body=b"<html>n</html>")
    con.commit()
    con.close()
    assert small_store.fingerprint() != fp  # replay.py stops on this (store not frozen)


def test_replay_session(small_store, tmp_path):
    sess = ReplaySession(small_store, str(tmp_path / "log.jsonl"))
    r = sess.get("https://a.org/r", allow_redirects=False, stream=True)
    assert r.status_code == 302 and r.is_redirect and r.headers["Location"] == "https://a.org/x"
    r = sess.get("https://a.org/x", allow_redirects=False, stream=True)
    assert b"".join(r.iter_content(4)) == b"<html>x</html>" and r.encoding == "utf-8"
    with pytest.raises(BoundaryMiss):
        sess.get("https://b.org/y", allow_redirects=False, stream=True)
    with pytest.raises(Exception):
        sess.get("https://a.org/err", allow_redirects=False, stream=True)
    rb = sess.get("https://a.org/robots.txt", timeout=3, headers={})
    assert rb.status_code == 200 and "Disallow: /p/" in rb.text
    with pytest.raises(BoundaryMiss):
        sess.get("https://c.org/robots.txt")
    assert (sess.n_page_requests, sess.n_boundary, sess.n_robots_miss) == (4, 1, 1)
    sess.close()
    log = [json.loads(l) for l in open(tmp_path / "log.jsonl")]
    assert [l["boundary"] for l in log] == [False, False, True, False]


def test_oracle_scorer(small_store):
    o = OracleScorer(small_store, LANG)
    assert o({"dst_url": "http://a.org/"}) == 1.0  # chain end is a verified LANG page
    assert o({"dst_url": "https://a.org/x"}) == 0.0  # other label
    assert o({"dst_url": "https://zzz.org/"}) == 0.0  # outside the store


def test_link_targets_equal_extract_links():
    html = ('<html><head><a href="/h">h</a></head><body><p>t <a href=" /a ">a</a> <a href="mailto:x">m</a>'
            '<a href="https://o.org/b#f">b</a><a href="/a">a2</a><a>no</a></p></body></html>')
    assert link_targets(html, "http://s.org/p/q") == [l["dst_url"] for l in extract_links(html, "http://s.org/p/q")]


# ---------- replay of a store built from a local site == live crawl ----------
class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", "/p1.html")
            self.end_headers()
            return
        super().do_GET()


def page(links):
    return "<html><body>%s</body></html>" % "".join(
        '<p>%s <a href="%s">link %s</a></p>' % (TEXT, l, l) for l in links)


@pytest.fixture
def site(tmp_path):
    root = tmp_path / "www"
    (root / "private").mkdir(parents=True)
    (root / "robots.txt").write_text("User-agent: *\nDisallow: /private/\n")
    (root / "private" / "x.html").write_text(page([]))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
    base = "http://127.0.0.1:%d" % srv.server_address[1]
    (root / "index.html").write_text(page(["/p1.html", "/missing.html", "/redir", "/private/x.html",
                                           "/p2.html", "/p3.html", "/p1.html#dup", "https://other.example/z"]))
    for i in range(1, 13):
        (root / ("p%d.html" % i)).write_text(page(
            ["/p%d.html" % j for j in (i + 3, i + 5) if j <= 12] + ["/index.html"]))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield base
    srv.shutdown()


def build_store(base, tmp_path, cap, cap_raise=None, seed_path="/index.html"):
    m = _load_build()
    seeds = tmp_path / "seeds.txt"
    seeds.write_text(base + seed_path + "\n")
    sd = tmp_path / ("store_cap%d_%s" % (cap, cap_raise))
    a = types.SimpleNamespace(lang=LANG, seeds=str(seeds), store_dir=str(sd), cap=cap, interval=0.0,
                              cap_raise=cap_raise)
    m.run_site(a, {"user_agent": "LRLCrawlResearch/0.1 (test)", "request_timeout": 5})
    return str(seeds), str(sd / (LANG + ".sqlite")), str(sd)


def stub_lid(text):
    return LANG, 0.9


def crawl(seeds, out, budget, session=None, crawler="B", scorer=None, link_filter=None):
    seeds = [l.strip() for l in open(seeds) if l.strip()] if isinstance(seeds, str) else seeds
    c = LoopCrawler(crawler, LANG, seeds, budget, out,
                    scorer=scorer, lid_predict=stub_lid, blocklist=[], workers=1, host_interval=0.0,
                    session=session, link_filter=link_filter)
    n = c.run()
    recs = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    for r in recs:
        r.pop("ts")
    return n, recs, c


KEYS = ("fetch_idx", "url", "final_url", "status", "error", "text_sha1", "n_links", "verified")


def test_replay_equals_live_and_is_deterministic(site, tmp_path):
    seeds, sp, sd = build_store(site, tmp_path, cap=100)
    info = json.load(open(os.path.join(sd, LANG + ".site_info.json")))
    assert info["hit_cap"] == [] and info["stats"]["robots_blocked"] == 1  # /private/x.html
    onehop = [json.loads(l)["url"] for l in open(os.path.join(sd, LANG + ".onehop.jsonl"))]
    assert onehop == ["https://other.example/z"]
    _, live, _ = crawl(seeds, str(tmp_path / "live"), 40)
    s1 = ReplaySession(Store(sp))
    _, rep, c = crawl(seeds, str(tmp_path / "rep1"), 40, session=s1)
    assert [tuple(r[k] for k in KEYS) for r in rep] == [tuple(r[k] for k in KEYS) for r in live]
    assert s1.n_boundary == 0 and c.stats["skipped_robots"] == 1
    s2 = ReplaySession(Store(sp))
    _, rep2, _ = crawl(seeds, str(tmp_path / "rep2"), 40, session=s2)
    assert rep2 == rep  # same input, same output (all fields but ts)


def test_boundary_counts_against_budget(site, tmp_path):
    seeds, sp, sd = build_store(site, tmp_path, cap=3)  # most pages not stored
    info = json.load(open(os.path.join(sd, LANG + ".site_info.json")))
    assert info["hit_cap"] and info["overflow_per_owner"][info["hit_cap"][0]] > 0
    s = ReplaySession(Store(sp))
    n, rep, _ = crawl(seeds, str(tmp_path / "rep"), 8, session=s)
    assert n == 8 and len(rep) == 8  # misses use budget
    miss = [r for r in rep if r["error"] == "BoundaryMiss"]
    assert miss and len(miss) == s.n_boundary
    assert all(r["status"] is None for r in miss)


def test_oracle_in_real_loop(site, tmp_path):
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    st = Store(sp)
    con = open_store(sp)  # label p5..p12 as LANG, the rest as another label
    con.execute("UPDATE pages SET lid_label='zzz_Latn', lid_conf=0.9, pf_blocklist=0, pf_ccbot=0")
    for i in range(5, 13):
        con.execute("UPDATE pages SET lid_label=? WHERE url LIKE ?", (LANG, "%%/p%d.html" % i))
    con.commit()
    con.close()
    st = Store(sp)
    _, ora, _ = crawl(seeds, str(tmp_path / "ora"), 6, session=ReplaySession(st), crawler="C",
                      scorer=OracleScorer(st, LANG))
    _, fifo, _ = crawl(seeds, str(tmp_path / "fifo"), 6, session=ReplaySession(st), crawler="C",
                       scorer=ConstantScorer(0.0))
    hit = lambda rs: sum(1 for r in rs if any(r["url"].endswith("/p%d.html" % i) for i in range(5, 13)))
    assert hit(ora) > hit(fifo)


# ---------- dev batch 1: cap accounting, cap raise (D18 B), closed graph (D18 A) ----------
def test_hostcap_counts_and_raise():
    hc = _load_build().HostCap(["a", "b"], 2, 5)
    hc.count("a", robots_blocked=True)  # robots-blocked: no count
    assert hc.fetched["a"] == 0
    for _ in range(2):
        hc.count("a", False)
    assert hc.at_limit("a", queued=0)  # at 2, nothing queued: stop, no raise
    assert hc.limit["a"] == 2 and hc.raised() == []
    assert not hc.at_limit("a", queued=3)  # URLs left at the cap: raise to 5
    assert hc.limit["a"] == 5 and hc.raised() == ["a"]
    for _ in range(3):
        hc.count("a", False)
    assert hc.at_limit("a", queued=9)  # second limit is final
    assert hc.hit(2) == ["a"] and hc.hit(5) == ["a"] and hc.fetched["b"] == 0
    off = _load_build().HostCap(["a"], 2, None)  # no raise
    off.fetched["a"] = 2
    assert off.at_limit("a", queued=4) and off.raised() == []


@pytest.fixture
def blocked_site(tmp_path):
    """Index links to 5 robots-blocked pages first, then to 4 allowed pages."""
    root = tmp_path / "www2"
    (root / "private").mkdir(parents=True)
    (root / "robots.txt").write_text("User-agent: *\nDisallow: /private/\n")
    links = ["/private/b%d.html" % i for i in range(5)] + ["/q%d.html" % i for i in range(4)]
    for l in links:
        (root / l.lstrip("/")).write_text(page([]))
    (root / "index.html").write_text(page(links))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield "http://127.0.0.1:%d" % srv.server_address[1]
    srv.shutdown()


def test_robots_blocked_urls_do_not_count_to_cap(blocked_site, tmp_path):
    _, sp, sd = build_store(blocked_site, tmp_path, cap=3)
    info = json.load(open(os.path.join(sd, LANG + ".site_info.json")))
    assert info["stats"]["robots_blocked"] == 5
    con = open_store(sp)
    urls = [r[0] for r in con.execute("SELECT url FROM pages ORDER BY rowid")]
    con.close()
    # Index + q0 + q1: the 5 blocked URLs before them do not use the cap of 3
    assert [u.rsplit("/", 1)[1] for u in urls] == ["index.html", "q0.html", "q1.html"]
    assert list(info["fetched_per_owner"].values()) == [3] and info["hit_cap"]


def test_cap_raise_for_host_with_urls_left(site, tmp_path):
    _, _, sd = build_store(site, tmp_path, cap=3, cap_raise=6)
    info = json.load(open(os.path.join(sd, LANG + ".site_info.json")))
    o = info["owners"][0]
    assert info["fetched_per_owner"][o] == 6 and info["raised"] == [o] and info["hit_cap_raise"] == [o]
    assert info["limit_per_owner"][o] == 6 and info["overflow_per_owner"][o] > 0
    _, _, sd2 = build_store(site, tmp_path, cap=3, cap_raise=3)  # raise off: old rule
    info2 = json.load(open(os.path.join(sd2, LANG + ".site_info.json")))
    assert info2["fetched_per_owner"][o] == 3 and info2["raised"] == []
    _, _, sd3 = build_store(site, tmp_path, cap=100, cap_raise=1000)  # under the cap: no raise
    info3 = json.load(open(os.path.join(sd3, LANG + ".site_info.json")))
    assert info3["raised"] == [] and info3["hit_cap"] == []


def test_closed_graph_counts(small_store):
    cg = ClosedGraph(small_store, "LRLCrawlResearch/0.1 (test)")
    assert cg("https://a.org/x") and cg("http://www.a.org/x/")  # exact and norm hit
    assert not cg("https://a.org/nope")
    assert not cg("https://a.org/p/blocked")  # removed and blocked by the stored robots.txt
    assert not cg("https://b.org/y")  # no robots row: allow all, so not a robots removal
    rep = cg.report()
    assert (rep["extracted"], rep["removed"], rep["removed_robots"]) == (5, 3, 1)
    assert rep["removed_share"] == 3 / 5
    assert rep["per_host"]["a.org"] == {"extracted": 3, "removed": 2}
    assert rep["per_host"]["www.a.org"] == {"extracted": 1, "removed": 0}


def test_closed_graph_replay_drops_unstored_links(site, tmp_path):
    seeds, sp, _ = build_store(site, tmp_path, cap=3)  # most pages not stored
    st = Store(sp)
    cg = ClosedGraph(st, "LRLCrawlResearch/0.1 (test)")
    s = ReplaySession(st)
    n, rep, c = crawl(seeds, str(tmp_path / "cg"), 50, session=s, link_filter=cg)
    assert all(r["error"] != "BoundaryMiss" for r in rep)  # no link leads out of the store
    assert s.n_boundary == 0 and n < 50  # the stored graph ends before the budget
    links = [json.loads(l) for l in open(os.path.join(str(tmp_path / "cg"), "links.jsonl"))]
    assert links and all(st.lookup(l["dst_url"]) is not None for l in links)
    r = cg.report()
    assert r["removed"] > 0 and r["extracted"] == r["removed"] + len(links)
    assert sum(rec["n_links"] for rec in rep) == len(links)  # n_links counts kept links only
    # Same run again: same fetches, same counts
    cg2 = ClosedGraph(Store(sp), "LRLCrawlResearch/0.1 (test)")
    _, rep2, _ = crawl(seeds, str(tmp_path / "cg2"), 50, session=ReplaySession(Store(sp)), link_filter=cg2)
    assert rep2 == rep and cg2.report() == r


def test_closed_graph_on_full_store_equals_open_replay(site, tmp_path):
    seeds, sp, _ = build_store(site, tmp_path, cap=100)
    _, plain, _ = crawl(seeds, str(tmp_path / "plain"), 40, session=ReplaySession(Store(sp)))
    cg = ClosedGraph(Store(sp), "LRLCrawlResearch/0.1 (test)")
    _, closed, _ = crawl(seeds, str(tmp_path / "closed"), 40, session=ReplaySession(Store(sp)), link_filter=cg)
    assert [tuple(r[k] for k in KEYS if k != "n_links") for r in closed] == \
        [tuple(r[k] for k in KEYS if k != "n_links") for r in plain]
    r = cg.report()
    assert r["removed"] == r["removed_robots"] == 1  # only /private/x.html (robots, never fetched)


def test_closed_graph_seed_and_redirect_outside_store_fail(tmp_path):
    p = str(tmp_path / "cg.sqlite")
    con = open_store(p)
    row(con, "https://a.org/", body=b"<html><a href='/r2'>r</a><a href='/nope'>n</a></html>", lid=LANG, conf=0.9)
    row(con, "https://a.org/r2", status=302, location="https://a.org/gone")  # target not stored
    con.commit()
    con.close()
    st = Store(p)
    cg = ClosedGraph(st, "LRLCrawlResearch/0.1 (test)")
    n, rep, _ = crawl(["https://a.org/", "https://a.org/seed-out"], str(tmp_path / "o"), 10,
                      session=ReplaySession(st), link_filter=cg)
    by = {r["url"]: r for r in rep}
    assert by["https://a.org/seed-out"]["error"] == "BoundaryMiss"  # seed outside: failed fetch
    assert by["https://a.org/r2"]["error"] == "BoundaryMiss"  # redirect target outside: failed fetch
    assert "https://a.org/nope" not in by  # link outside: dropped, never requested
    assert n == 3 and cg.report()["removed"] == 1


def test_onehop_repair_fetches_only_missing_urls(site, tmp_path):
    m = _load_build()
    _, sp, sd = build_store(site, tmp_path, cap=2)
    stored = {r[0] for r in open_store(sp).execute("SELECT url FROM pages")}
    cand = [site + "/p%d.html" % i for i in range(1, 13) if site + "/p%d.html" % i not in stored]
    from src.urlnorm import normalize_url
    with open(os.path.join(sd, LANG + ".onehop.jsonl"), "w") as f:
        for u in cand:
            f.write(json.dumps({"url": u, "norm": normalize_url(u), "src_owner": "127.0.0.1"}) + "\n")
    cfg = {"user_agent": "LRLCrawlResearch/0.1 (test)", "request_timeout": 5}
    a = types.SimpleNamespace(lang=[LANG], store_dir=sd, per_host=3, threads=2, interval=0.0, repair=False)
    m.run_onehop(a, cfg)
    con = open_store(sp)
    first = [r[0] for r in con.execute("SELECT url FROM pages WHERE kind='onehop' ORDER BY url")]
    assert len(first) == 3
    con.execute("DELETE FROM pages WHERE url=?", (first[1],))  # a URL lost in the first pass
    con.commit()
    con.close()
    a.repair = True
    m.run_onehop(a, cfg)
    info = json.load(open(os.path.join(sd, "onehop_repair_info.json")))
    assert info["repair_urls"] == 1 and info["stats"]["requests"] == 1
    con = open_store(sp)
    assert [r[0] for r in con.execute("SELECT url FROM pages WHERE kind='onehop' ORDER BY url")] == first
