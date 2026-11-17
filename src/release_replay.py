"""Text-free replay. Runs the loop crawler on the release files (src.release) instead of the SQLite store.

The release has no page body. The crawler reads from it what the replay of the store gives to the crawler:
status, Content-Type, Location, body length (fetch record `bytes`), decode error, the stored text values
(text_len, text_sha1, lid_label, lid_conf), the link-extraction error, and per <a href> the raw href and the
per-anchor numbers of the ZS features. The link loop (scope, closed graph, dedupe, frontier) is the code of
LoopCrawler._analyze; each href is resolved against the requested URL as in the crawler.

Arms: B, ORACLE, ZS, ZSL, R1, R2. R1 and R2 (src.rule_scorer) read only the source-page label and confidence and
the target URL; R2 reads the hreflang attribute only for a feature it does not use (u_hreflang_is_L).
PL and JEV need the anchor text (fastText tokens, Jev state): not in the release. Extension point (open
decision): --score-table gives a precomputed per-link score table (normalised target URL -> score, no text);
see ScoreTableScorer.
"""
import datetime
import json
import math
import os
import time
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests

from . import zeroshot as Z
from .loop_crawler import MAX_BODY, SEED_SCORE, LoopCrawler, read_seeds
from .release import INT_FEATS, LINK_FEATS
from .rule_scorer import RULES, RuleScorer
from .store import BoundaryMiss, ClosedGraph, OracleScorer, ReplaySession, Store, site_key, text_like
from .urlnorm import normalize_url

TF_ARMS = ("B", "ORACLE", "ZS", "ZSL") + RULES
TABLE_ARMS = ("JEV", "PL")  # only with a score table (--score-table)
ROW_COLS = ("url", "norm", "kind", "owner", "status", "error", "location", "hdr_location", "ctype", "nbytes",
            "body_len", "text_len", "text_sha1", "lid_label", "lid_conf", "pf_blocklist", "pf_ccbot", "labeled",
            "dec_err", "link_err")


class ReleaseStore(Store):
    """Store interface (lookup, terminal, robots, ccbot_fetcher) on the release files of one label."""

    def __init__(self, label_dir):
        import pyarrow.parquet as pq
        self.path = os.path.join(label_dir, "pages.parquet")
        self.dir = label_dir
        t = pq.read_table(self.path, columns=["rid"] + list(ROW_COLS))
        rid = t.column("rid").to_numpy()
        if len(rid) and not np.all(np.diff(rid) > 0):
            raise ValueError("pages.parquet is not in rowid order")
        self.cols = {c: t.column(c).to_pylist() for c in ROW_COLS}
        self.rid = rid
        self.by_url, self.by_norm = {}, {}
        for i, (u, n) in enumerate(zip(self.cols["url"], self.cols["norm"])):
            self.by_url.setdefault(u, i)
            self.by_norm.setdefault(n, i)  # first rowid wins, as ORDER BY rowid LIMIT 1
        self._robots = {}
        rt = pq.read_table(os.path.join(label_dir, "robots.parquet"))
        for s, st, er, tx in zip(*(rt.column(c).to_pylist() for c in ("site", "status", "error", "text"))):
            self._robots[s] = (st, er, tx)
        self.links = Links(os.path.join(label_dir, "links.parquet"))

    def fingerprint(self):
        st = os.stat(self.path)
        return [st.st_size, st.st_mtime_ns, False]

    def row_at(self, i):
        r = {c: self.cols[c][i] for c in ROW_COLS}
        r["rid"] = int(self.rid[i])
        return r

    def _row(self, where, arg):
        i = (self.by_url if where.startswith("url") else self.by_norm).get(arg)
        return None if i is None else self.row_at(i)

    def body(self, url):
        raise RuntimeError("the release has no body")

    def n_fetchable(self):
        return sum(1 for k, s in zip(self.cols["kind"], self.cols["status"])
                   if k == "site" and s is not None and 200 <= s <= 299)


class Links:
    """Links.parquet: rows sorted by (rid, pos). anchors(rid) -> (first global index, list of href)."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        self.t = pq.read_table(path)
        self.rid = self.t.column("rid").to_numpy()
        if len(self.rid) and not np.all(np.diff(self.rid) >= 0):
            raise ValueError("links.parquet is not sorted by rid")
        self.feat = {}
        for k in LINK_FEATS:
            self.feat[k] = self.t.column(k).to_numpy().astype(np.int8 if k in INT_FEATS else np.float32)
        for k in ("anchor_chars", "anchor_words", "hl_is_L"):
            self.feat[k] = self.t.column(k).to_numpy()
        self.href = self.t.column("href")

    def anchors(self, rid):
        lo, hi = np.searchsorted(self.rid, [rid, rid + 1])
        return int(lo), self.href.slice(lo, hi - lo).to_pylist()


class MetaResponse:
    """A replay response without body: the headers that the crawler reads and the release row."""

    def __init__(self, url, row):
        self.url, self.row = url, row
        self.status_code = row["status"]
        self.reason = ""
        h = []
        if row["ctype"] is not None:
            h.append(("Content-Type", row["ctype"]))
        if row["location"]:
            h.append(("Location", row["location"]))
        elif row["hdr_location"] is not None:
            h.append(("Location", row["hdr_location"]))
        self.headers = requests.structures.CaseInsensitiveDict(h)

    @property
    def is_redirect(self):
        return "location" in self.headers and self.status_code in (301, 302, 303, 307, 308)

    def close(self):
        pass


class TextFreeSession(ReplaySession):
    """ReplaySession.get with the same counters and log, but the answer is a MetaResponse."""

    def get(self, url, timeout=None, allow_redirects=True, stream=False, headers=None):
        p = urlsplit(url)
        if allow_redirects and p.path == "/robots.txt" and not p.query:
            return super().get(url, timeout, allow_redirects, stream, headers)  # robots table: in the release
        with self.lock:
            self.n_page_requests += 1
        r = self.store.lookup(url)
        if r is None:
            with self.lock:
                self.n_boundary += 1
                self._log({"url": url, "boundary": True})
            raise BoundaryMiss(url)
        with self.lock:
            self._log({"url": url, "boundary": False, "stored_url": r["url"]})
        if r["status"] is None:
            raise requests.ConnectionError("stored error %s" % r["error"])
        return MetaResponse(url, r)


_EXC = {}


def named_error(name):
    """An exception class with the given name: the fetch record keeps type(e).__name__ only."""
    if name not in _EXC:
        _EXC[name] = type(name, (Exception,), {})
    return _EXC[name]


class TextFreeCrawler(LoopCrawler):
    """LoopCrawler on a TextFreeSession. _process and _analyze follow the code of LoopCrawler step by step;
    the body steps (read, WARC, decode, trafilatura, GlotLID, extract_links) read the release instead."""

    def __init__(self, *args, release_store=None, **kw):
        super().__init__(*args, **kw)
        self.rs = release_store

    def _warc(self, url, resp, body):
        pass

    def _process(self, url, score, base=None, nov=None):
        norm = normalize_url(url)
        with self.cond:
            if norm in self.visited:
                self.stats["skipped_visited"] += 1
                return
        if any(b in url for b in self.blocklist):
            self.stats["skipped_blocklist"] += 1
            return
        if not self.robots.allowed(url):
            self.stats["skipped_robots"] += 1
            return
        with self.cond:
            if self.stop or self.counter >= self.budget:
                return
            if norm in self.visited:
                self.stats["skipped_visited"] += 1
                return
            self.counter += 1
            idx = self.counter
            self.visited.add(norm)
            if self.counter >= self.budget:
                self.stop = True
                self.cond.notify_all()
        rec = {"crawler": self.crawler, "lang": self.lang, "fetch_idx": idx, "phase": "loop",
               "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(), "url": url,
               "final_url": url, "status": None, "error": None, "bytes": 0, "text_len": 0,
               "text_sha1": None, "lid_label": None, "lid_conf": None, "verified": False,
               "n_links": 0,
               "score": (None if (self.crawler == "B" or score == SEED_SCORE) else score)}
        if self.crawler == "CN":
            rec["base_score"] = None if base == SEED_SCORE else base
            rec["novelty"] = nov
        page = None
        try:
            resp = self._get(url)
            row = resp.row
            n = min(row["body_len"] or 0, MAX_BODY)
            rec["status"] = resp.status_code
            rec["final_url"] = resp.url
            rec["bytes"] = n
            ctype = resp.headers.get("Content-Type", "").lower()
            if n and text_like(ctype):
                if row["dec_err"] is not None:
                    raise named_error(row["dec_err"])()
                page = row
        except Exception as e:
            rec["error"] = type(e).__name__
        if page is not None and rec["status"] is not None and rec["status"] < 400:
            try:
                self._analyze(rec, page, idx)
            except Exception as e:
                if getattr(e, "fatal", False):
                    self._write(self.f_fetch, rec)
                    raise
                rec["error"] = "AnalyzeError:" + type(e).__name__
        if self.scorer is not None and hasattr(self.scorer, "observe"):
            self.scorer.observe(norm, rec)
        if self.novelty is not None and rec["text_len"]:
            with self.cond:
                rec["novel"] = self.novelty.record(norm, rec["text_sha1"])
        self._write(self.f_fetch, rec)

    def _analyze(self, rec, row, idx):
        lab = conf = None
        if row["text_len"]:
            rec["text_len"] = row["text_len"]
            rec["text_sha1"] = row["text_sha1"]
            lab, conf = row["lid_label"], row["lid_conf"]
            rec["lid_label"], rec["lid_conf"] = lab, conf
            rec["verified"] = bool(lab == self.lang and conf is not None and conf >= self.thr)
        if row["link_err"] is not None:
            raise named_error(row["link_err"])()
        k0, hrefs = self.rs.links.anchors(row["rid"])
        seen, dropped = set(), set()
        scoped = set()
        batch = self.scorer is not None and hasattr(self.scorer, "score_many")
        pending = []
        for j, href in enumerate(hrefs):
            dst = urljoin(rec["url"], href)
            if not dst.lower().startswith(("http://", "https://")):
                continue
            try:
                if dst in seen or not self._in_scope(dst):
                    continue
                n = normalize_url(dst)
            except ValueError:
                continue
            scoped.add(dst)
            if self.link_filter is not None and dst not in dropped and not self.link_filter(dst):
                dropped.add(dst)
                continue
            if dst in dropped:
                continue
            seen.add(dst)
            lr = {"src_url": rec["url"], "src_fetch_idx": idx, "dst_url": dst, "_k": k0 + j,
                  "src_lid_label": lab, "src_lid_conf": conf}
            with self.cond:
                skip = n in self.visited or (self.crawler == "B" and n in self.frontier)
            if skip:
                continue
            if batch:
                pending.append((n, dst, lr))
                continue
            sc = self.scorer(lr) if self.scorer else 0.0
            with self.cond:
                if n not in self.visited:
                    self.frontier.add(n, dst, sc)
                    self.cond.notify()
        if self.link_count:
            rec["n_extracted"] = len(scoped)
            pending = [(n, dst, dict(lr, src_n_extracted=len(scoped), dst_norm=n)) for n, dst, lr in pending]
        if pending:
            scores = self.scorer.score_many([p[2] for p in pending])
            for (n, dst, _), sc in zip(pending, scores):
                with self.cond:
                    if n not in self.visited:
                        self.frontier.add(n, dst, sc)
                        self.cond.notify()
        rec["n_links"] = len(seen)


class TextFreeFeatures:
    """Mixin for ZeroShotScorer / OnlineZeroShotScorer: the feature matrix from the release numbers."""
    links = None  # Links of the label

    def features(self, recs):
        from .zs_scorer import ZSError
        t0 = time.time()
        f = self.links.feat
        X = np.zeros((len(recs), len(Z.FEATURES_V2)), dtype=np.float32)
        for i, r in enumerate(recs):
            if r.get("src_n_extracted") is None:
                raise ZSError("link record without src_n_extracted: the crawler did not count the links first")
            k = r["_k"]
            d = {name: f[name][k].item() for name in LINK_FEATS}
            d.update(Z.src_feats(r.get("src_lid_label"), r.get("src_lid_conf"), self.lang, self.thr))
            d.update(Z.url_feats(r["dst_url"], r["src_url"], self.codes, None))
            d["u_hreflang_is_L"] = int(f["hl_is_L"][k])
            d.update(Z.other_feats(dict(r, anchor=""), version="v2"))
            d["anchor_len"] = math.log1p(int(f["anchor_chars"][k]))
            d["anchor_words"] = math.log1p(int(f["anchor_words"][k]))
            X[i] = [d[name] for name in Z.FEATURES_V2]
        self.feat_seconds += time.time() - t0
        return X


def text_free_scorer(scorer, links):
    """Same scorer object (model, parameters, state) with the release feature path."""
    base = type(scorer)
    scorer.__class__ = type("TextFree" + base.__name__, (TextFreeFeatures, base), {})
    scorer.links = links
    return scorer


class ScoreTableScorer:
    """Extension point (gap 1, open decision): a link scorer that reads a precomputed per-link score table.

    Table file: TSV with a header line and the columns `norm` (target URL after src.urlnorm.normalize_url) and
    `score` (float). Optional columns: `label` (rows of other labels are skipped) and `src_norm` (normalised
    source-page URL). No anchor text, no page text.
    Lookup: first the key (src_norm of the source page, norm of the target), then the key norm alone (rows with
    an empty src_norm). A link without a row gets `missing` (default 0.0) and is counted in `links_missing`.
    Why src_norm: the frontier keeps the maximum score of a target over its source pages (Frontier.add), and the
    JEV and PL scores depend on the source page. With src_norm the table can give the same score per
    (source page, target) as the run with text. This release does not ship JEV or PL tables."""

    def __init__(self, path, lang, missing=0.0):
        import csv
        self.path, self.lang, self.missing = path, lang, float(missing)
        self.table = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("label") not in (None, "", lang):
                    continue
                self.table[(r.get("src_norm") or None, r["norm"])] = float(r["score"])
        self.n_links = self.n_missing = 0

    def _one(self, r):
        n = r.get("dst_norm") or normalize_url(r["dst_url"])
        self.n_links += 1
        v = self.table.get((normalize_url(r["src_url"]), n))
        if v is None:
            v = self.table.get((None, n))
        if v is None:
            self.n_missing += 1
            return self.missing
        return v

    def score_many(self, recs):
        return [self._one(r) for r in recs]

    def __call__(self, rec):
        return self._one(rec)

    def report(self):
        return dict(score_table=self.path, table_rows=len(self.table), links_scored=self.n_links,
                    links_missing=self.n_missing)


def run_text_free(lang, arm, rs, seeds, budget, out, cfg, scope="seed", mode="CN", workers=1, closed_graph=True,
                  zs_factory=None, score_table=None):
    """One replay run on the release store rs. Returns (summary dict, curve). Same outputs as replay._run_one
    (fetches.jsonl, replay_requests.jsonl, curve.json, closed_graph.json); links.jsonl stays empty.
    score_table: path of a per-link score table (ScoreTableScorer); needed for JEV and PL, not allowed otherwise."""
    from .postfilter import RobotsCache, load_blocklist, run_postfilter, unique_verified_curve
    if score_table is not None and arm not in TABLE_ARMS:
        raise SystemExit("text-free replay: --score-table is for the arms %s only" % ", ".join(TABLE_ARMS))
    if arm not in TF_ARMS and not (arm in TABLE_ARMS and score_table is not None):
        raise SystemExit("text-free replay: arm %s needs the anchor text (not in the release)%s"
                         % (arm, "; give a per-link score table (--score-table)" if arm in TABLE_ARMS else ""))
    zs_info = None
    if arm == "B":
        crawler, scorer = "B", None
    elif arm == "ORACLE":
        crawler, scorer = mode, OracleScorer(rs, lang, cfg["lid_threshold"])
    elif arm in RULES:
        crawler, scorer = mode, RuleScorer(arm, lang, cfg["lid_threshold"])
    elif arm in TABLE_ARMS:
        crawler, scorer = mode, ScoreTableScorer(score_table, lang)
    else:
        sc, zs_info = zs_factory(lang, arm)
        crawler, scorer = mode, text_free_scorer(sc, rs.links)
    os.makedirs(out, exist_ok=True)
    sess = TextFreeSession(rs, os.path.join(out, "replay_requests.jsonl"))
    cg = ClosedGraph(rs, cfg["user_agent"]) if closed_graph else None
    t0 = time.time()
    c = TextFreeCrawler(crawler, lang, seeds, budget, out, scorer=scorer, lid_predict=None, config=cfg,
                        workers=workers, host_interval=0.0, scope=scope, session=sess, link_filter=cg,
                        release_store=rs)
    n = c.run()
    secs = time.time() - t0
    sess.close()
    for f in ("crawl.warc.gz", "links.jsonl"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            os.remove(p)
    fetches = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    rows, rep = run_postfilter(fetches, load_blocklist(), RobotsCache(rs.ccbot_fetcher(), ttl=None))
    curve = unique_verified_curve(rows, budget)
    n_b = sum(1 for r in fetches if r["error"] == "BoundaryMiss")
    res = {"lang": lang, "arm": arm, "crawler": crawler, "mode": crawler, "scope": scope, "budget": budget,
           "fetches": n, "workers": workers, "seconds": round(secs, 1), "boundary": n_b, "text_free": True,
           "release_dir": rs.dir, "store_fingerprint": rs.fingerprint(),
           "boundary_rate": n_b / len(fetches) if fetches else None,
           "replay_page_requests": sess.n_page_requests, "replay_boundary_requests": sess.n_boundary,
           "replay_robots_miss": sess.n_robots_miss, "stats": c.stats, "postfilter": rep,
           "verified_rows": sum(1 for r in fetches if r["verified"]),
           "V_final": curve[-1] if curve else 0, "digest": _digest(os.path.join(out, "fetches.jsonl")),
           "curve_points": {str(k): curve[k - 1] for k in sorted({max(1, int(round(budget * f)))
                                                                  for f in (0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0)})
                            if k <= len(curve)}}
    if cg is not None:
        rep_cg = cg.report()
        json.dump(rep_cg, open(os.path.join(out, "closed_graph.json"), "w"), indent=1)
        res["closed_graph"] = {k: v for k, v in rep_cg.items() if k != "per_host"}
    if zs_info is not None:
        res["zs"] = dict(zs_info, arm=arm, **scorer.report())
    if arm in RULES:
        res["rule"] = scorer.report()
    if arm in TABLE_ARMS:
        res["score_table"] = scorer.report()
    json.dump(curve, open(os.path.join(out, "curve.json"), "w"))
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    return res, curve


def _digest(path):
    import hashlib
    h = hashlib.sha1()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            r.pop("ts", None)
            h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def main_release(a, run_dir, make_zs, seeds_dir=None):
    """Entry from scripts/replay.py --release-dir. One run per (label, arm), outputs as the store replay."""
    from .loop_crawler import load_config
    cfg = load_config()
    out_all = []
    for lang in a.lang:
        ld = os.path.join(a.release_dir, lang)
        rs = ReleaseStore(ld)
        sf = os.path.join(ld, "seeds.txt")
        seeds = read_seeds(sf if os.path.exists(sf) else os.path.join(seeds_dir or a.seeds_dir, lang + ".txt"))
        nl = rs.n_fetchable()
        budget = int(math.ceil(a.share * nl))
        for arm in a.arm:
            out = run_dir(a.runs_dir, arm, a.mode, a.scope, a.closed_graph, a.share, a.workers, a.tag, lang)
            res, curve = run_text_free(lang, arm, rs, seeds, budget, out, cfg, scope=a.scope, mode=a.mode,
                                       workers=a.workers, closed_graph=a.closed_graph,
                                       score_table=getattr(a, "score_table", None),
                                       zs_factory=lambda l, arm_: make_zs(l, arm_, a, None, cfg["lid_threshold"]))
            res.update(N_L=nl, share=a.share)
            json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
            print(json.dumps({k: res[k] for k in ("lang", "arm", "budget", "fetches", "V_final", "seconds",
                                                  "digest")}), flush=True)
            out_all.append(res)
    return out_all
