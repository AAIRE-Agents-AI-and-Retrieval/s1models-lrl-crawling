"""Text-free release (src.release) and text-free replay (src.release_replay)."""
import gzip
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import release as R
from src.linkctx import extract_links
from src.loop_crawler import LoopCrawler, load_config
from src.release_replay import ReleaseStore, TextFreeSession, run_text_free, text_free_scorer, TextFreeCrawler
from src.store import ClosedGraph, OracleScorer, ReplaySession, Store, decode_body, open_store, sha1_text
from src.zs_scorer import OnlineZeroShotScorer, ZeroShotScorer, gbm
from tests.test_store import build_store, row, site  # noqa: F401  (site is a fixture)
from tests.test_zs_arm import LANG, FakeLid, RecModel, page_lid

UA = "LRLCrawlResearch/0.1 (test)"
CFG = dict(load_config(), user_agent=UA)


def label_store(path, lid=page_lid):
    """Stand-in for scripts/build_needs_live_web/label_pages.py with a stub GlotLID: same decode and trafilatura step."""
    import trafilatura
    con = open_store(path)
    rows = con.execute("SELECT url, headers, body FROM pages WHERE body IS NOT NULL AND status < 400").fetchall()
    for url, headers, blob in rows:
        try:
            text = trafilatura.extract(decode_body(gzip.decompress(blob), json.loads(headers or "[]")))
        except Exception:
            text = None
        if text:
            lab, conf = lid(text)
            con.execute("UPDATE pages SET text_len=?, text_sha1=?, lid_label=?, lid_conf=?, labeled=1 WHERE url=?",
                        (len(text), sha1_text(text), lab, conf, url))
        else:
            con.execute("UPDATE pages SET labeled=1 WHERE url=?", (url,))
    con.commit()
    con.close()


TEXT = "Ceci est un paragraphe de texte assez long pour que l'extracteur le trouve sans aucun doute. " * 8


def hand_store(tmp_path):
    """Edge cases: unknown charset (decode error), redirect with only a Location header, hreflang, relative and
    non-http hrefs, a page reached by its norm only, a stored network error."""
    p = str(tmp_path / "hand.sqlite")
    con = open_store(p)

    def html(links, extra=""):
        return ("<html><body><p>%s %s</p>%s</body></html>" % (TEXT, extra, "".join(links))).encode()
    row(con, "https://a.org/", body=html(['<a href="/b" hreflang="xx">B page</a>', '<a href="c">C</a>',
                                          '<a href="mailto:x@a.org">m</a>', '<a href="/h">H</a>',
                                          '<a href="https://a.org/b#f">B again</a>', '<a href="/bad">bad</a>',
                                          '<a href="/err">err</a>', '<a href="http://www.a.org/n/">n</a>',
                                          '<a href="/out">not stored</a>', '<a href=" /d ">D</a>']))
    row(con, "https://a.org/b", body=html(['<a href="/c">c</a>', '<a href="/d" lang="fr">d</a>'], "b"))
    row(con, "https://a.org/c", body=html(['<a href="/">home</a>'], "c"))
    row(con, "https://a.org/d", body=html([], "d"), ctype="text/plain")
    row(con, "https://a.org/bad", body=html(['<a href="/c">c</a>'], "bad"), ctype="text/html; charset=bogus-xx")
    row(con, "https://a.org/err", status=None, error="ReadTimeout", ctype=None)
    row(con, "https://a.org/n", body=html(['<a href="/b">b</a>'], "n"))
    # A redirect whose location column is empty: the replay follows the stored Location header.
    con.execute("INSERT INTO pages (url, norm, kind, owner, status, reason, location, ctype, headers, nbytes, ts,"
                " pf_blocklist, pf_ccbot) VALUES ('https://a.org/h', 'https://a.org/h', 'site', 'a.org', 302, 'Found',"
                " NULL, NULL, ?, 0, 't', 0, 0)", (json.dumps([["Location", "/c"]]),))
    con.execute("INSERT INTO robots VALUES ('https://a.org', 200, NULL, 'User-agent: *\nDisallow: /p/', 't')")
    con.commit()
    con.close()
    label_store(p)
    seeds = tmp_path / "hand_seeds.txt"
    seeds.write_text("https://a.org/\n")
    return str(seeds), p


def export(sp, tmp_path, lid=None, name="rel"):
    out = str(tmp_path / name / LANG)
    meta = R.export_label(sp, out, LANG, lid or FakeLid(), log=lambda *a: None)
    return out, meta


def fetches(out):
    recs = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    for r in recs:
        r.pop("ts")
    return recs


def html_run(sp, seeds, out, budget, crawler="B", scorer=None):
    st = Store(sp)
    c = LoopCrawler(crawler, LANG, seeds, budget, out, scorer=scorer, lid_predict=page_lid, blocklist=[],
                    workers=1, host_interval=0.0, session=ReplaySession(st), link_filter=ClosedGraph(st, UA))
    c.run()
    return fetches(out)


def tf_run(rel, seeds, out, budget, crawler="B", scorer=None):
    rs = ReleaseStore(rel)
    c = TextFreeCrawler(crawler, LANG, seeds, budget, out, scorer=scorer, lid_predict=None, blocklist=[],
                        workers=1, host_interval=0.0, session=TextFreeSession(rs), link_filter=ClosedGraph(rs, UA),
                        release_store=rs)
    c.run()
    return fetches(out)


def read_seeds(p):
    return [l.strip() for l in open(p) if l.strip()]


# ---------- exporter ----------
def test_extract_anchors_equals_extract_links():
    html = ('<html><body><p>t <a href=" /a ">A</a> <a href="mailto:x@y">m</a> <a href="javascript:x()">j</a>'
            '<a href="//o.org/x" hreflang="br">o</a><a href="HTTPS://B.org/">b</a><a href="ftp://f/">f</a>'
            '<a href="#top">top</a><a>no</a></p></body></html>')
    for base in ("http://s.org/p/q", "https://s.org/"):
        want = extract_links(html, base)
        got = R.extract_anchors(html, base)
        from urllib.parse import urljoin
        got = [dict(x, dst_url=urljoin(base, x.pop("href"))) for x in got]
        got = [x for x in got if x["dst_url"].lower().startswith(("http://", "https://"))]
        assert got == want


def test_guard_returns_same_anchors_and_stops_slow_page(monkeypatch):
    html = '<html><body><p>t <a href="/a" hreflang="xx">A</a> <a href="b">B</a></p></body></html>'
    assert R.extract_anchors_guarded(html, "https://s.org/") == R.extract_anchors(html, "https://s.org/")
    assert R.extract_anchors_guarded(html, "https://s.org/", seconds=0) == R.extract_anchors(html, "https://s.org/")
    import signal
    import time as _t
    before = signal.getsignal(signal.SIGALRM)
    monkeypatch.setattr(R, "extract_anchors", lambda h, u: _t.sleep(5))
    t0 = _t.time()
    with pytest.raises(R.AnchorTimeout):
        R.extract_anchors_guarded(html, "https://s.org/", seconds=0.2)
    assert _t.time() - t0 < 2
    assert signal.getsignal(signal.SIGALRM) is before and signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_export_keeps_page_row_when_guard_stops_it(tmp_path, monkeypatch):
    _, sp = hand_store(tmp_path)
    rel0, meta0 = export(sp, tmp_path, name="plain")
    assert meta0["anchor_timeout"] == 0 and meta0["anchor_timeout_pages"] == []
    slow_rid = pq.read_table(os.path.join(rel0, "links.parquet")).column("rid").to_pylist()[0]
    pages0 = pq.read_table(os.path.join(rel0, "pages.parquet")).to_pylist()
    slow = [p for p in pages0 if p["rid"] == slow_rid][0]["url"]
    real = R.extract_anchors

    def fake(html, url):
        if url == slow:
            import time as _t
            _t.sleep(5)
        return real(html, url)
    monkeypatch.setattr(R, "extract_anchors", fake)
    monkeypatch.setattr(R, "ANCHOR_TIMEOUT_S", 0.2)
    rel, meta = export(sp, tmp_path, name="guard")
    pages = pq.read_table(os.path.join(rel, "pages.parquet")).to_pylist()
    assert len(pages) == len(pages0)  # no page row is dropped
    got = [p for p in pages if p["url"] == slow][0]
    assert got["link_err"] == "AnchorTimeout" and got["n_anchors"] == 0
    from urllib.parse import urlsplit
    assert meta["anchor_timeout"] == 1 and meta["anchor_timeout_pages"] == [dict(rid=got["rid"],
                                                                                 host=urlsplit(slow).hostname)]
    links = pq.read_table(os.path.join(rel, "links.parquet")).to_pylist()
    links0 = pq.read_table(os.path.join(rel0, "links.parquet")).to_pylist()
    assert links == [x for x in links0 if x["rid"] != got["rid"]]  # the other pages are not changed
    for a, b in zip(pages, pages0):
        if a["rid"] != got["rid"]:
            assert a == b


def test_export_has_no_text_and_check_passes(tmp_path):
    seeds, sp = hand_store(tmp_path)
    rel, meta = export(sp, tmp_path)
    assert meta["dec_err"] == 1 and meta["location_header_only"] == 1 and meta["analyzed_unlabeled"] == 0
    names = set(pq.read_schema(os.path.join(rel, "pages.parquet")).names)
    assert not names & {"body", "headers", "reason"}
    links = pq.read_table(os.path.join(rel, "links.parquet"))
    assert not set(links.column_names) & R.FORBIDDEN
    assert "mailto:x@a.org" not in links.column("href").to_pylist()
    rep = R.check_release(str(tmp_path / "rel"))
    assert rep["ok"], rep
    assert rep["columns"]["links.href"]["max_len"] < 40
    p = pq.read_table(os.path.join(rel, "pages.parquet")).to_pylist()
    bad = [r for r in p if r["url"] == "https://a.org/bad"][0]
    assert bad["dec_err"] == "LookupError" and bad["n_anchors"] is None


def test_check_catches_text(tmp_path):
    d = tmp_path / "r" / LANG
    d.mkdir(parents=True)
    pq.write_table(pa.table({"url": ["https://a.org/"], "anchor": ["Click"]}), str(d / "links.parquet"))
    rep = R.check_release(str(tmp_path / "r"))
    assert not rep["ok"] and rep["forbidden"]
    os.remove(str(d / "links.parquet"))
    pq.write_table(pa.table({"url": ["https://a.org/" + "x" * 900], "note": ["y" * 301]}), str(d / "p.parquet"))
    rep = R.check_release(str(tmp_path / "r"))
    assert not rep["ok"] and rep["long"] == ["%s/p.parquet: p.note length 301" % LANG]
    os.remove(str(d / "p.parquet"))
    pq.write_table(pa.table({"error": ["<p>hi</p>"]}), str(d / "q.parquet"))
    assert R.check_release(str(tmp_path / "r"))["html_tag"]
    os.remove(str(d / "q.parquet"))
    with gzip.open(str(d / "fetches.jsonl.gz"), "wt") as f:
        f.write(json.dumps({"url": "https://a.org/", "ctx_left": "some words"}) + "\n")
    assert R.check_release(str(tmp_path / "r"))["forbidden"]
    os.remove(str(d / "fetches.jsonl.gz"))
    (d / "links.jsonl").write_text("{}\n")
    assert R.check_release(str(tmp_path / "r"))["bad_files"] == ["%s/links.jsonl" % LANG]


def test_export_runs_skips_links_jsonl(tmp_path):
    src = tmp_path / "runs" / "B_seed_cg_s0.1_w1_r1" / LANG
    src.mkdir(parents=True)
    for f in ("summary.json", "curve.json"):
        (src / f).write_text("{}")
    (src / "fetches.jsonl").write_text('{"url": "https://a.org/"}\n')
    (src / "links.jsonl").write_text('{"anchor": "secret"}\n')
    (src / "jev_cache").mkdir()
    (src / "jev_cache" / (LANG + ".jsonl")).write_text('{"k": "x", "p": 0.5}\n')
    out = tmp_path / "rel" / LANG
    assert R.export_runs(str(tmp_path / "runs"), LANG, str(out)) == 1
    files = sorted(os.listdir(out / "runs" / "B_seed_cg_s0.1_w1_r1"))
    assert files == ["curve.json", "fetches.jsonl.gz", "summary.json"]  # no Jev cache by default
    assert R.check_release(str(tmp_path / "rel"))["ok"]


# ---------- text-free replay == store replay ----------
@pytest.mark.parametrize("arm", ["B", "ORACLE", "ZS", "ZSL"])
def test_text_free_replay_equals_store_replay_hand(tmp_path, arm):
    seeds, sp = hand_store(tmp_path)
    rel, _ = export(sp, tmp_path)
    s = read_seeds(seeds)
    a, b = _arm(arm, sp, rel)
    want = html_run(sp, s, str(tmp_path / "h"), 20, *a)
    got = tf_run(rel, s, str(tmp_path / "t"), 20, *b)
    assert got == want
    assert any(r["error"] == "LookupError" for r in want)  # the decode error case was reached
    _same_model_input(arm, a, b)


@pytest.mark.parametrize("arm", ["B", "ORACLE", "ZS", "ZSL"])
def test_text_free_replay_equals_store_replay_site(site, tmp_path, arm):  # noqa: F811
    seeds, sp, _ = build_store(site, tmp_path, cap=8)
    label_store(sp)
    rel, _ = export(sp, tmp_path)
    s = read_seeds(seeds)
    a, b = _arm(arm, sp, rel)
    want = html_run(sp, s, str(tmp_path / "h"), 12, *a)
    got = tf_run(rel, s, str(tmp_path / "t"), 12, *b)
    assert got == want and len(want) > 3
    _same_model_input(arm, a, b)


def _arm(arm, sp, rel):
    if arm == "B":
        return ("B", None), ("B", None)
    if arm == "ORACLE":
        return ("CN", OracleScorer(Store(sp), LANG)), ("CN", OracleScorer(ReleaseStore(rel), LANG))
    out = []
    for text_free in (False, True):
        if arm == "ZS":
            sc = ZeroShotScorer(RecModel(), LANG, FakeLid())
        else:
            rng = np.random.default_rng(0)
            bX, by = rng.normal(size=(40, 25)).astype(np.float32), np.array([0, 1] * 20)
            sc = OnlineZeroShotScorer(RecModel(), LANG, FakeLid(), bX, by, k=3, weight=5.0, cap=8,
                                      make_model=lambda: gbm().set_params(max_iter=10))
        if text_free:
            sc = text_free_scorer(sc, ReleaseStore(rel).links)
        out.append(("CN", sc))
    return out


def _same_model_input(arm, a, b):
    if arm not in ("ZS", "ZSL"):
        return
    ma, mb = a[1].model, b[1].model
    if isinstance(ma, RecModel):
        assert len(ma.calls) == len(mb.calls) > 0
        for x, y in zip(ma.calls, mb.calls):
            assert np.array_equal(x, y)
    if arm == "ZSL":
        assert len(a[1].updates) == len(b[1].updates) > 0
        assert np.array_equal(np.stack(a[1].pairs_X), np.stack(b[1].pairs_X))


def test_run_text_free_writes_no_link_file(tmp_path):
    seeds, sp = hand_store(tmp_path)
    rel, _ = export(sp, tmp_path)
    out = str(tmp_path / "run")
    res, curve = run_text_free(LANG, "B", ReleaseStore(rel), read_seeds(seeds), 6, out, CFG)
    assert res["fetches"] == 6 and len(curve) == 6
    assert not os.path.exists(os.path.join(out, "links.jsonl"))
    with pytest.raises(SystemExit):
        run_text_free(LANG, "PL", ReleaseStore(rel), read_seeds(seeds), 6, out, CFG)


# ---------- the release: rule arms R1, R2 and the score-table extension point ----------
RL = "eng_Latn"  # page_lid gives eng_Latn to about half of the pages


def tag_store(tmp_path):
    """Pages with and without a language tag in the URL, for R2 (rule label eng_Latn: tag en; other tag fr).
    The tag needs a real ISO 639 code, so the rule label is RL, not the fake label LANG."""
    p = str(tmp_path / "tag.sqlite")
    con = open_store(p)

    def html(links, extra):
        return ("<html><body><p>%s %s</p>%s</body></html>" % (TEXT, extra, "".join(links))).encode()
    row(con, "https://a.org/", body=html(['<a href="/fr/a">a</a>', '<a href="/en/b" hreflang="xx">b</a>',
                                          '<a href="/c">c</a>', '<a href="/en/d">d</a>', '<a href="/e">e</a>'], "r"))
    pages = [("/fr/a", ["/en/f", "/g"]), ("/en/b", ["/h", "/fr/i"]), ("/c", ["/en/j"]), ("/en/d", ["/k"]),
             ("/e", ["/en/l", "/m"]), ("/en/f", []), ("/g", ["/n"]), ("/h", []), ("/fr/i", []), ("/en/j", []),
             ("/k", []), ("/en/l", []), ("/m", []), ("/n", [])]
    for i, (u, ls) in enumerate(pages):
        row(con, "https://a.org" + u, body=html(['<a href="%s">x</a>' % l for l in ls], "p%d" % i))
    con.execute("INSERT INTO robots VALUES ('https://a.org', 200, NULL, 'User-agent: *\nDisallow: /p/', 't')")
    con.commit()
    con.close()
    label_store(p)
    seeds = tmp_path / "tag_seeds.txt"
    seeds.write_text("https://a.org/\n")
    return str(seeds), p


@pytest.mark.parametrize("fixture", ["hand", "tag"])
@pytest.mark.parametrize("arm", ["R1", "R2"])
def test_text_free_replay_equals_store_replay_rules(tmp_path, arm, fixture):
    from src.rule_scorer import RuleScorer
    seeds, sp = (hand_store if fixture == "hand" else tag_store)(tmp_path)
    rel, _ = export(sp, tmp_path)
    s = read_seeds(seeds)
    a, b = RuleScorer(arm, RL), RuleScorer(arm, RL)
    want = html_run(sp, s, str(tmp_path / "h"), 20, "CN", a)
    got = tf_run(rel, s, str(tmp_path / "t"), 20, "CN", b)
    assert got == want and len(want) > 5
    assert a.report() == b.report() and a.n_links > 0
    if fixture == "tag" and arm == "R2":
        assert a.n_tag_L > 0  # the tag rule was used
        assert len({r["score"] for r in want if r["score"] is not None}) > 1


def test_run_text_free_rule_arm_summary(tmp_path):
    seeds, sp = tag_store(tmp_path)
    rel, _ = export(sp, tmp_path)
    res, curve = run_text_free(RL, "R2", ReleaseStore(rel), read_seeds(seeds), 8, str(tmp_path / "run"), CFG)
    assert res["fetches"] == 8 and res["rule"]["rule"] == "R2" and res["rule"]["links_tag_L"] > 0


def test_score_table_extension_point(tmp_path):
    from src.release_replay import ScoreTableScorer
    from src.rule_scorer import RuleScorer
    from src.urlnorm import normalize_url
    seeds, sp = tag_store(tmp_path)
    rel, _ = export(sp, tmp_path)
    s = read_seeds(seeds)
    # Fake table: the R2 score of each (source, target) pair. The table run must equal the R2 run.
    rule = RuleScorer("R2", RL)
    pairs = []

    class Spy:
        def score_many(self, recs):
            out = rule.score_many(recs)
            pairs.extend((normalize_url(r["src_url"]), normalize_url(r["dst_url"]), v) for r, v in zip(recs, out))
            return out
    want = tf_run(rel, s, str(tmp_path / "a"), 20, "CN", Spy())
    t = tmp_path / "table.tsv"
    with open(t, "w") as f:
        f.write("label\tsrc_norm\tnorm\tscore\n")
        f.write("other_Latn\t\thttps://a.org/c\t9.0\n")  # other label: skipped
        for sn, dn, v in pairs:
            f.write("%s\t%s\t%s\t%r\n" % (LANG, sn, dn, v))
    sc = ScoreTableScorer(str(t), LANG)
    got = tf_run(rel, s, str(tmp_path / "b"), 20, "CN", sc)
    assert got == want and sc.n_missing == 0 and sc.n_links == len(pairs) > 0
    # Target-only rows and the default for a missing link
    t2 = tmp_path / "t2.tsv"
    t2.write_text("norm\tscore\n%s\t0.5\n" % normalize_url("https://a.org/c"))
    sc2 = ScoreTableScorer(str(t2), LANG)
    assert sc2({"src_url": "https://a.org/", "dst_url": "https://a.org/c"}) == 0.5
    assert sc2({"src_url": "https://a.org/", "dst_url": "https://a.org/zz"}) == 0.0 and sc2.n_missing == 1
    # Run_text_free: JEV/PL only with a table; a table is refused for the other arms
    res, _ = run_text_free(LANG, "JEV", ReleaseStore(rel), s, 6, str(tmp_path / "c"), CFG, score_table=str(t))
    assert res["score_table"]["links_missing"] == 0
    with pytest.raises(SystemExit):
        run_text_free(LANG, "JEV", ReleaseStore(rel), s, 6, str(tmp_path / "d"), CFG)
    with pytest.raises(SystemExit):
        run_text_free(LANG, "B", ReleaseStore(rel), s, 6, str(tmp_path / "e"), CFG, score_table=str(t))
