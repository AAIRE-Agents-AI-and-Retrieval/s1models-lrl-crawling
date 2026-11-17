"""Text-free release of the test bed (release option (a+), docs/release_plan.md).

Export (read-only on the store) per label L into <out>/<L>/:
  pages.parquet    one row per store row (rowid order = column rid). No body, no headers.
                   Columns derived from the headers: ctype (Content-Type header as the crawler reads it),
                   dec_err (exception class name if the crawler cannot decode the body, else null).
                   body_len = length of the stored body (the crawler counts it as `bytes`).
                   link_err = exception class name if the link extraction of the page fails, else null.
                   link_err = "AnchorTimeout": the link extraction ran longer than ANCHOR_TIMEOUT_S on the
                   page (guard). The page row stays; the page has no rows in links. meta.json lists them.
  links.parquet    one row per <a href> of each page that the crawler can analyze (body, text-like content
                   type, status < 400, decode ok), in document order. Raw href (a URL, stripped) and per-anchor
                   numbers. No anchor text and no context text. The numbers are relative to L:
                   a_* (GlotLID top 100 on the anchor), c_* (GlotLID top 100 on the context), anchor_chars,
                   anchor_words, hl_is_L (hreflang attribute names L).
  robots.parquet   stored robots.txt per scheme://netloc (public files).
  onehop.parquet   one-hop candidate URLs (url, norm, src_owner).
  site_info.json   copy of <L>.site_info.json.
  seeds.txt        seed URLs of L.
  runs/<arm dir>/  run outputs without links.jsonl (fetches.jsonl.gz, replay_requests.jsonl.gz, summary.json,
                   curve.json, closed_graph.json; jev_cache/<L>.jsonl only with include_jev_cache).
  meta.json        counts, store fingerprint, code version.

Check (check_release): no forbidden column or key (body, html, text except robots, anchor, ctx_*), no long
string outside the URL columns and robots text, no HTML tag in a non-URL string.
"""
import gzip
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import threading
import time
from urllib.parse import urljoin, urlsplit

import requests

from .store import text_like

SCHEMA_VERSION = "e69-v1"
LINK_FEATS = ("a_pL", "a_logrank", "a_top1_is_L", "a_top1_p", "a_empty",
              "c_pL", "c_logrank", "c_top1_is_L", "c_top1_p", "c_empty")
INT_FEATS = ("a_top1_is_L", "a_empty", "c_top1_is_L", "c_empty")
PAGE_COLS = ("rid", "url", "norm", "kind", "owner", "status", "error", "location", "hdr_location", "ctype", "nbytes", "body_len",
             "reduced", "ts", "text_len", "text_sha1", "lid_label", "lid_conf", "pf_blocklist", "pf_ccbot", "labeled",
             "dec_err", "link_err", "n_anchors")
# Columns that hold URLs (any length is allowed) and the one column that holds a public file (robots.txt).
URL_COLS = {"url", "norm", "location", "hdr_location", "href", "site", "owner", "src_owner", "final_url", "stored_url",
            "src_url", "dst_url", "run_dir"}
FREE_TEXT_OK = {("robots", "text")}
FORBIDDEN = {"body", "html", "anchor", "ctx_left", "ctx_right", "context", "content", "headers", "anchor_text",
             "text_before_anchor", "text_after_anchor", "page_text"}
MAX_STR = 300
_TAG = re.compile(r"<\s*/?\s*[a-zA-Z][a-zA-Z0-9]*(\s[^<>]*)?>")


# ---------------- what the crawler sees (src.loop_crawler._process, src.store.ReplaySession) ----------------
def crawler_headers(headers_json):
    return requests.structures.CaseInsensitiveDict(json.loads(headers_json or "[]"))


def crawler_ctype(headers_json):
    """Content-Type header as resp.headers.get("Content-Type") of a replay response (None if absent)."""
    return crawler_headers(headers_json).get("Content-Type")


def crawler_decode(body, headers_json):
    """(html, error class name) as LoopCrawler._process decodes a body: resp.encoding or utf-8, errors=replace.
    An unknown charset raises LookupError there: the fetch record gets that error and no analysis."""
    enc = requests.utils.get_encoding_from_headers(crawler_headers(headers_json))
    try:
        return body.decode(enc or "utf-8", errors="replace"), None
    except Exception as e:
        return None, type(e).__name__


def extract_anchors(html, base_url):
    """Same parse as src.linkctx.extract_links, but returns the stripped raw href of each <a href> instead of the
    resolved URL. Kept: hrefs with scheme '', http or https (only these can resolve to an http(s) URL; the replay
    resolves each href against the requested URL and applies the http(s) test of extract_links again).
    Raises the same exception as extract_links when urljoin fails on an href of the page."""
    from bs4 import BeautifulSoup
    from .linkctx import anchor_context
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        soup = BeautifulSoup(html, "lxml")
    out, cache = [], {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        dst = urljoin(base_url, href)  # raises as in extract_links
        if urlsplit(href).scheme.lower() not in ("", "http", "https") and \
                not dst.lower().startswith(("http://", "https://")):
            continue
        out.append(dict(href=href, **anchor_context(a, soup, cache)))
    return out


ANCHOR_TIMEOUT_S = 300  # per-page limit of extract_anchors. A normal page needs < 5 s.


class AnchorTimeout(Exception):
    """Extract_anchors ran longer than the per-page limit (war_Latn, herba.msu.ru, 16,939 anchors)."""


def extract_anchors_guarded(html, base_url, seconds=None):
    """Extract_anchors with a wall-clock limit per page (SIGALRM). Raises AnchorTimeout at the limit.
    When the limit is not hit, the result is the result of extract_anchors. seconds=None: ANCHOR_TIMEOUT_S.
    Outside the main thread (no SIGALRM) or with seconds=0, no limit applies."""
    seconds = ANCHOR_TIMEOUT_S if seconds is None else seconds
    if not seconds or threading.current_thread() is not threading.main_thread():
        return extract_anchors(html, base_url)

    def _alarm(signum, frame):
        raise AnchorTimeout("extract_anchors > %s s" % seconds)

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return extract_anchors(html, base_url)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ---------------- per-anchor numbers (src.zs_scorer.ZeroShotScorer.features) ----------------
class AnchorFeats:
    """GlotLID numbers about L of anchor and context text, the same code as the ZS scorer (cache by text)."""

    def __init__(self, lang, lid_model):
        from .zs_scorer import ZeroShotScorer
        self.zs = ZeroShotScorer(None, lang, lid_model)
        self.codes = self.zs.codes

    def rows(self, anchors):
        from .zs_scorer import _norm_text
        a = self.zs._lid_rows([_norm_text(x.get("anchor")) for x in anchors])
        c = self.zs._lid_rows([_norm_text((x.get("ctx_left") or "") + " " + (x.get("ctx_right") or ""))
                               for x in anchors])
        out = []
        for x, ra, rc in zip(anchors, a, c):
            an = x.get("anchor") or ""
            hl = ((x.get("attrs") or {}).get("hreflang") or "").lower().replace("_", "-").split("-")[0]
            out.append(tuple(ra) + tuple(rc) + (len(an), len(an.split()), int(hl in self.codes)))
        return out


def _pa_schema():
    import pyarrow as pa
    pages = pa.schema([("rid", pa.int64()), ("url", pa.string()), ("norm", pa.string()), ("kind", pa.string()),
                       ("owner", pa.string()), ("status", pa.int32()), ("error", pa.string()),
                       ("location", pa.string()), ("hdr_location", pa.string()), ("ctype", pa.string()), ("nbytes", pa.int64()),
                       ("body_len", pa.int64()), ("reduced", pa.int8()), ("ts", pa.string()),
                       ("text_len", pa.int32()), ("text_sha1", pa.string()), ("lid_label", pa.string()),
                       ("lid_conf", pa.float64()), ("pf_blocklist", pa.int8()), ("pf_ccbot", pa.int8()),
                       ("labeled", pa.int8()), ("dec_err", pa.string()), ("link_err", pa.string()),
                       ("n_anchors", pa.int32())])
    lf = [(k, pa.int8() if k in INT_FEATS else pa.float32()) for k in LINK_FEATS]
    links = pa.schema([("rid", pa.int64()), ("pos", pa.int32()), ("href", pa.string())] + lf +
                      [("anchor_chars", pa.int32()), ("anchor_words", pa.int32()), ("hl_is_L", pa.int8())])
    robots = pa.schema([("site", pa.string()), ("status", pa.int32()), ("error", pa.string()),
                        ("text", pa.string()), ("ts", pa.string())])
    onehop = pa.schema([("url", pa.string()), ("norm", pa.string()), ("src_owner", pa.string())])
    return dict(pages=pages, links=links, robots=robots, onehop=onehop)


def _cols(rows, names):
    return {n: [r[i] for r in rows] for i, n in enumerate(names)}


def analyzable(status, body_len, ctype, dec_err):
    """The crawler runs _analyze on the response: body, text-like Content-Type, decoded, status < 400."""
    return bool(body_len) and text_like(ctype) and dec_err is None and status is not None and status < 400


def export_label(store_file, out_dir, lang, lid_model, seeds_file=None, max_pages=None, batch_pages=500,
                 compression="zstd", log=print):
    """Write pages, links, robots, onehop Parquet files of one label. Read-only on the store."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    sch = _pa_schema()
    os.makedirs(out_dir, exist_ok=True)
    st0 = os.stat(store_file)
    fp0 = [st0.st_size, st0.st_mtime_ns]
    con = sqlite3.connect("file:%s?mode=ro" % store_file, uri=True)
    t0 = time.time()
    feats = AnchorFeats(lang, lid_model)
    pw = pq.ParquetWriter(os.path.join(out_dir, "pages.parquet.tmp"), sch["pages"], compression=compression)
    lw = pq.ParquetWriter(os.path.join(out_dir, "links.parquet.tmp"), sch["links"], compression=compression)
    q = ("SELECT rowid, url, norm, kind, owner, status, error, location, headers, nbytes, body, reduced, ts,"
         " text_len, text_sha1, lid_label, lid_conf, pf_blocklist, pf_ccbot, labeled FROM pages ORDER BY rowid")
    n_rows = n_pages = n_links = n_dec_err = n_link_err = n_loc_hdr = n_unlabeled = 0
    timeouts = []  # pages where the guard stopped extract_anchors: rid and URL host
    pbuf, lbuf = [], []

    def flush():
        if pbuf:
            pw.write_table(pa.table(_cols(pbuf, PAGE_COLS), schema=sch["pages"]))
            pbuf.clear()
        if lbuf:
            names = ["rid", "pos", "href"] + list(LINK_FEATS) + ["anchor_chars", "anchor_words", "hl_is_L"]
            lw.write_table(pa.table(_cols(lbuf, names), schema=sch["links"]))
            lbuf.clear()

    for (rid, url, norm, kind, owner, status, error, location, headers, nbytes, blob, reduced, ts, text_len,
         text_sha1, lid_label, lid_conf, pf_bl, pf_cc, labeled) in con.execute(q):
        if max_pages is not None and n_rows >= max_pages:
            break
        n_rows += 1
        body = gzip.decompress(blob) if blob is not None else b""
        ctype = crawler_ctype(headers)
        hdr_loc = None
        if location is None and status in (301, 302, 303, 307, 308):
            # The replay follows a Location header also when the location column is empty: keep it.
            hdr_loc = crawler_headers(headers).get("Location")
            n_loc_hdr += hdr_loc is not None
        dec_err = link_err = None
        n_anch = None
        if body and text_like(ctype):
            html, dec_err = crawler_decode(body, headers)
            n_dec_err += dec_err is not None
            if analyzable(status, len(body), ctype, dec_err):
                n_pages += 1
                n_unlabeled += not labeled
                try:
                    anchors = extract_anchors_guarded(html, url)
                except Exception as e:
                    anchors, link_err = [], type(e).__name__
                    n_link_err += 1
                    if isinstance(e, AnchorTimeout):
                        timeouts.append(dict(rid=rid, host=urlsplit(url).hostname))
                        log("%s: rid %d (%s): link extraction stopped after %s s, page kept, no links"
                            % (lang, rid, urlsplit(url).hostname, ANCHOR_TIMEOUT_S))
                n_anch = len(anchors)
                for pos, (x, f) in enumerate(zip(anchors, feats.rows(anchors))):
                    lbuf.append((rid, pos, x["href"]) + f)
                n_links += len(anchors)
        pbuf.append((rid, url, norm, kind, owner, status, error, location, hdr_loc, ctype, nbytes,
                     len(body) if blob is not None else None, reduced, ts, text_len, text_sha1, lid_label,
                     lid_conf, pf_bl, pf_cc, labeled, dec_err, link_err, n_anch))
        if len(pbuf) >= batch_pages or len(lbuf) >= 200000:
            flush()
            log("%s rows %d pages %d links %d %.0fs" % (lang, n_rows, n_pages, n_links, time.time() - t0))
    flush()
    pw.close()
    lw.close()
    rob = con.execute("SELECT site, status, error, text, ts FROM robots ORDER BY site").fetchall()
    pq.write_table(pa.table(_cols(rob, sch["robots"].names), schema=sch["robots"]),
                   os.path.join(out_dir, "robots.parquet"), compression=compression)
    con.close()
    st1 = os.stat(store_file)
    if [st1.st_size, st1.st_mtime_ns] != fp0:
        raise SystemExit("store changed during the export: %s" % store_file)
    for n in ("pages", "links"):
        os.replace(os.path.join(out_dir, n + ".parquet.tmp"), os.path.join(out_dir, n + ".parquet"))
    base = store_file[: -len(".sqlite")]
    oh = base + ".onehop.jsonl.gz"
    if not os.path.exists(oh) and os.path.exists(base + ".onehop.jsonl"):
        oh = base + ".onehop.jsonl"  # dev batch 1 and dev batch 2 stores: the candidate file was not compressed
    if os.path.exists(oh):
        rows = []
        with (gzip.open(oh, "rt") if oh.endswith(".gz") else open(oh)) as f:
            for line in f:
                r = json.loads(line)
                rows.append((r.get("url"), r.get("norm"), r.get("src_owner")))
        pq.write_table(pa.table(_cols(rows, sch["onehop"].names), schema=sch["onehop"]),
                       os.path.join(out_dir, "onehop.parquet"), compression=compression)
    if os.path.exists(base + ".site_info.json"):
        shutil.copyfile(base + ".site_info.json", os.path.join(out_dir, "site_info.json"))
    if seeds_file:
        shutil.copyfile(seeds_file, os.path.join(out_dir, "seeds.txt"))
    meta = dict(schema=SCHEMA_VERSION, lang=lang, store_file=os.path.basename(store_file), store_size=fp0[0],
                store_mtime_ns=fp0[1], rows=n_rows, analyzed_pages=n_pages, links=n_links, dec_err=n_dec_err,
                link_err=n_link_err, anchor_timeout=len(timeouts), anchor_timeout_pages=timeouts,
                anchor_timeout_s=ANCHOR_TIMEOUT_S, location_header_only=n_loc_hdr, analyzed_unlabeled=n_unlabeled, lid_texts=feats.zs.n_lid_calls,
                seconds=round(time.time() - t0, 1), partial=max_pages is not None,
                created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return meta


# ---------------- run outputs without links.jsonl ----------------
RUN_KEEP = ("summary.json", "curve.json", "closed_graph.json")
RUN_GZIP = ("fetches.jsonl", "replay_requests.jsonl")


def export_runs(runs_dir, lang, out_dir, include_jev_cache=False):
    """Copy the run outputs of every arm dir that has <lang>/summary.json. Never links.jsonl.
    The Jev cache is copied only with include_jev_cache=True (gap 1 is an open decision; default off)."""
    n = 0
    for arm_dir in sorted(os.listdir(runs_dir)):
        src = os.path.join(runs_dir, arm_dir, lang)
        if not os.path.exists(os.path.join(src, "summary.json")):
            continue
        dst = os.path.join(out_dir, "runs", arm_dir)
        os.makedirs(dst, exist_ok=True)
        for f in RUN_KEEP:
            if os.path.exists(os.path.join(src, f)):
                shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        for f in RUN_GZIP:
            if os.path.exists(os.path.join(src, f)):
                with open(os.path.join(src, f), "rb") as fi, gzip.open(os.path.join(dst, f + ".gz"), "wb", 6) as fo:
                    shutil.copyfileobj(fi, fo)
        jc = os.path.join(src, "jev_cache", lang + ".jsonl")
        if include_jev_cache and os.path.exists(jc):
            os.makedirs(os.path.join(dst, "jev_cache"), exist_ok=True)
            shutil.copyfile(jc, os.path.join(dst, "jev_cache", lang + ".jsonl"))
        n += 1
    return n


# ---------------- text-free check ----------------
def _scan_value(v, col, table, rep, path):
    if isinstance(v, str):
        _note(rep, table, col, v, path)
    elif isinstance(v, dict):
        for k, x in v.items():
            if k in FORBIDDEN or (k == "text" and table != "robots"):
                rep["forbidden"].append("%s: key %s" % (path, k))
            _scan_value(x, k, table, rep, path)
    elif isinstance(v, list):
        for x in v:
            _scan_value(x, col, table, rep, path)


def _note(rep, table, col, s, path):
    key = "%s.%s" % (table, col)
    c = rep["columns"].setdefault(key, {"max_len": 0, "n": 0})
    c["max_len"] = max(c["max_len"], len(s))
    c["n"] += 1
    if col in URL_COLS or (table, col) in FREE_TEXT_OK:
        return
    if len(s) > MAX_STR:
        rep["long"].append("%s: %s length %d" % (path, key, len(s)))
    if _TAG.search(s):
        rep["html_tag"].append("%s: %s" % (path, key))


def check_release(root):
    """Scan every file under root. Returns a report; report["ok"] is False if a rule fails."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    rep = {"files": 0, "columns": {}, "forbidden": [], "long": [], "html_tag": [], "bad_files": []}
    for d, _, files in os.walk(root):
        for fn in sorted(files):
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, root)
            rep["files"] += 1
            if fn == "links.jsonl" or fn.endswith((".warc", ".warc.gz", ".sqlite", ".html", ".tmp")):
                rep["bad_files"].append(rel)
                continue
            if fn.endswith(".parquet"):
                table = fn[: -len(".parquet")]
                pf = pq.ParquetFile(p)
                for name in pf.schema_arrow.names:
                    if name in FORBIDDEN or (name == "text" and table != "robots"):
                        rep["forbidden"].append("%s: column %s" % (rel, name))
                strs = [f.name for f in pf.schema_arrow if str(f.type) in ("string", "large_string")]
                for i in range(pf.num_row_groups):
                    t = pf.read_row_group(i, columns=strs)
                    for name in strs:
                        col = t.column(name)
                        key = "%s.%s" % (table, name)
                        c = rep["columns"].setdefault(key, {"max_len": 0, "n": 0})
                        ln = pc.max(pc.utf8_length(col)).as_py()
                        c["max_len"] = max(c["max_len"], ln or 0)
                        c["n"] += len(col) - col.null_count
                        if name in URL_COLS or (table, name) in FREE_TEXT_OK:
                            continue
                        if ln and ln > MAX_STR:
                            rep["long"].append("%s: %s length %d" % (rel, key, ln))
                        if pc.any(pc.match_substring_regex(col, _TAG.pattern)).as_py():
                            rep["html_tag"].append("%s: %s" % (rel, key))
            elif fn.endswith((".jsonl", ".jsonl.gz", ".json")):
                table = fn.split(".")[0]
                op = gzip.open if fn.endswith(".gz") else open
                with op(p, "rt") as f:
                    if fn.endswith(".json"):
                        _scan_value(json.load(f), None, table, rep, rel)
                    else:
                        for line in f:
                            _scan_value(json.loads(line), None, table, rep, rel)
            elif fn == "seeds.txt":
                pass
            else:
                rep["bad_files"].append(rel)
    rep["ok"] = not (rep["forbidden"] or rep["long"] or rep["html_tag"] or rep["bad_files"])
    return rep


def dir_size(path):
    tot = 0
    for d, _, files in os.walk(path):
        for f in files:
            tot += os.path.getsize(os.path.join(d, f))
    return tot
