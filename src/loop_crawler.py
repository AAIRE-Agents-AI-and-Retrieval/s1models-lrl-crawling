"""Crawlers B (FIFO), C (score max-heap) and CN (C with a novelty factor): design 6.

Fetch backend seam (design 5): LoopCrawler(session=...) takes any object with the
requests.Session interface that the crawler uses (`headers`, `get`). Default: a live
requests.Session. `--replay-store` gives src.store.ReplaySession (the stored copy); the rest of
the crawler code does not change.
Closed graph (D18 A, design 5.6, 5.8 point 3): LoopCrawler(link_filter=...) takes a
callable dst_url -> bool. A link with False is dropped at link extraction (no link record, no
frontier entry). Default None: no filter (live path). Replay: src.store.ClosedGraph."""
import argparse
import datetime
import hashlib
import heapq
import io
import itertools
import json
import os
import re
import threading
import time
import urllib.robotparser
from collections import deque
from urllib.parse import urljoin, urlsplit

import requests
import yaml

from . import lid as lidmod
from .features import build_features
from .linkctx import extract_links
from .scope import in_scope, in_scope_open
from .urlnorm import normalize_url

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_BODY = 10 * 1024 * 1024
SEED_SCORE = float("inf")


def load_config(path=None):
    """Config/crawl.yaml. Env LRL_GLOTLID_MODEL replaces glotlid_model_path (for a VM without
    the data path of the study). A relative glotlid_model_path is under the data root (src.paths)."""
    from src.paths import data_path
    with open(path or os.path.join(ROOT, "config", "crawl.yaml")) as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("LRL_GLOTLID_MODEL"):
        cfg["glotlid_model_path"] = os.environ["LRL_GLOTLID_MODEL"]
    p = os.path.expanduser(cfg.get("glotlid_model_path") or "")
    if p and not os.path.isabs(p):
        p = data_path(p)
    cfg["glotlid_model_path"] = p
    return cfg


def load_blocklist(path=None):
    path = path or os.path.join(ROOT, "config", "filterlist.txt")
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def read_seeds(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


# ---------------- scorers ----------------
class ConstantScorer:
    def __init__(self, value=0.5):
        self.value = value

    def __call__(self, rec):
        return self.value


class FastTextScorer:
    """P(__label__L) from a multiclass fastText link scorer (design 7.3)."""

    def __init__(self, model_path, lang, fset=None, label_mode="multiclass"):
        """Label_mode multiclass: score = P(__label__<lang>). target: score = P(__label__target)
        (design v1 10.6 fallback model). The label must be in the model; else the scorer would give 0.0
        for every link and crawler C or CN would silently become FIFO. Fail at start instead."""
        import fasttext
        if label_mode not in ("multiclass", "target"):
            raise ValueError("bad label_mode %r" % label_mode)
        self.model = fasttext.load_model(model_path)
        self.label = "__label__" + (lang if label_mode == "multiclass" else "target")
        if self.label not in self.model.get_labels():
            raise ValueError("scorer model %s has no %s; the crawl would be FIFO" % (model_path, self.label))
        if fset is None:
            m = re.search(r"F(\d)", os.path.basename(model_path))
            if not m:
                raise ValueError("cannot infer feature set from %s" % model_path)
            fset = int(m.group(1))
        self.fset = fset

    def __call__(self, rec):
        text = build_features(rec, self.fset).replace("\n", " ")
        labels, probs = self.model.predict(text, k=-1)
        for l, p in zip(labels, probs):
            if l == self.label:
                return float(p)
        return 0.0


def scorer_from_map(map_path, lang):
    """Per-label scorer map: JSON {label: {"model": path, "mode": "multiclass"|"target", "fset": int (optional)}}.
    A string value is a model path with mode multiclass. Fails if the label has no entry."""
    with open(map_path) as f:
        m = json.load(f)
    if lang not in m:
        raise ValueError("scorer map %s has no entry for %s" % (map_path, lang))
    e = m[lang]
    if isinstance(e, str):
        e = {"model": e}
    return FastTextScorer(e["model"], lang, fset=e.get("fset"), label_mode=e.get("mode", "multiclass"))


# ---------------- novelty (design 6.3) ----------------
def registered_domain(host):
    """Simple rule: the last two host labels. IP addresses and one-label hosts stay whole.
    No public-suffix list: `a.co.uk` and `b.co.uk` share the domain `co.uk` (known limit)."""
    labels = host.split(".")
    if len(labels) <= 2 or all(l.isdigit() for l in labels):
        return host
    return ".".join(labels[-2:])


def pattern_keys(norm):
    """Pattern keys of a normalized URL. parent = host + path without the last segment.
    leaf = registered domain + last path segment + query (no leaf if the last segment is empty)."""
    p = urlsplit(norm)
    host = (p.hostname or "").lower()
    path = p.path or "/"
    head, _, last = path.rpartition("/")
    keys = ["P|" + host + head]
    if last:
        keys.append("L|" + registered_domain(host) + "/" + last + ("?" + p.query if p.query else ""))
    return keys


class Novelty:
    """Per-key counts n (fetches with a page text) and u (novel ones). Not thread-safe:
    the crawler calls it under the frontier lock."""

    def __init__(self):
        self.n = {}
        self.u = {}
        self.seen_sha = set()

    def factor(self, norm):
        f = 1.0
        for k in pattern_keys(norm):
            f *= (self.u.get(k, 0) + 1) / (self.n.get(k, 0) + 1)
        return f

    def record(self, norm, text_sha1):
        """Call once per fetch with a page text. Returns True if the text is novel."""
        novel = text_sha1 is None or text_sha1 not in self.seen_sha
        if text_sha1 is not None:
            self.seen_sha.add(text_sha1)
        for k in pattern_keys(norm):
            self.n[k] = self.n.get(k, 0) + 1
            if novel:
                self.u[k] = self.u.get(k, 0) + 1
        return novel


# ---------------- frontier ----------------
class Frontier:
    """B: FIFO. C: max-heap by score, ties by discovery order. CN: like C, but the heap key is
    base score x novelty factor, rechecked lazily on pop. Dedup by normalized URL;
    a URL already in the frontier keeps its discovery rank; C and CN keep max(old, new) base score.
    Not thread-safe: the crawler holds a lock."""

    def __init__(self, mode, novelty=None):
        assert mode in ("B", "C", "CN")
        self.mode = mode
        self.novelty = novelty
        self.seq = itertools.count()
        self.fifo = deque()
        self.heap = []
        self.entries = {}  # norm -> [url, base score, seq, heap score]

    def __len__(self):
        return len(self.entries)

    def __contains__(self, norm):
        return norm in self.entries

    def _eff(self, norm, base):
        return base * self.novelty.factor(norm) if self.mode == "CN" else base

    def add(self, norm, url, score=0.0):
        e = self.entries.get(norm)
        if e is not None:
            if self.mode != "B" and score > e[1]:
                e[1] = score
                e[3] = self._eff(norm, score)
                heapq.heappush(self.heap, (-e[3], e[2], norm))
            return
        s = next(self.seq)
        eff = self._eff(norm, score) if self.mode != "B" else score
        self.entries[norm] = [url, score, s, eff]
        if self.mode == "B":
            self.fifo.append(norm)
        else:
            heapq.heappush(self.heap, (-eff, s, norm))

    def pop(self):
        """Return (url, score) or None. CN returns (url, effective score, base score, novelty)."""
        if self.mode == "B":
            while self.fifo:
                e = self.entries.pop(self.fifo.popleft(), None)
                if e:
                    return e[0], e[1]
            return None
        while self.heap:
            negs, s, norm = heapq.heappop(self.heap)
            e = self.entries.get(norm)
            if e is None or e[2] != s or -negs != e[3]:
                continue  # stale
            if self.mode == "CN":
                nov = self.novelty.factor(norm)
                eff = e[1] * nov
                if eff < e[3] - 1e-9:  # novelty fell since the push: re-queue, same discovery rank
                    e[3] = eff
                    heapq.heappush(self.heap, (-eff, s, norm))
                    continue
                del self.entries[norm]
                return e[0], eff, e[1], nov
            del self.entries[norm]
            return e[0], e[1]
        return None


# ---------------- robots ----------------
class Robots:
    """Per scheme+host cache, 24 h. 401/403 = disallow all; other non-200 or error = allow all."""

    def __init__(self, session, ua, ttl, wait, timeout=10):
        self.session, self.ua, self.ttl, self.wait, self.timeout = session, ua, ttl, wait, timeout
        self.cache = {}
        self.n_requests = 0  # robots.txt GETs (not fetches; design 2, 6.1 step 2)
        self.lock = threading.Lock()

    def allowed(self, url):
        p = urlsplit(url)
        key = (p.scheme.lower(), p.netloc.lower())
        with self.lock:
            hit = self.cache.get(key)
            rp = hit[1] if hit and time.time() - hit[0] < self.ttl else None
        if rp is None:
            rp = self._load(key)
            with self.lock:
                self.cache[key] = (time.time(), rp)
        return rp.can_fetch(self.ua, url)

    def _load(self, key):
        rp = urllib.robotparser.RobotFileParser()
        with self.lock:
            self.n_requests += 1
        try:
            self.wait(key[1])
            r = self.session.get("%s://%s/robots.txt" % key, timeout=self.timeout,
                                 headers={"User-Agent": self.ua})
            if r.status_code in (401, 403):
                rp.disallow_all = True
            elif r.status_code == 200:
                rp.parse(r.text.splitlines())
            else:
                rp.allow_all = True
        except Exception:
            rp.allow_all = True
        return rp


# ---------------- crawler ----------------
class LoopCrawler:
    def __init__(self, crawler, lang, seeds, budget, out_dir, scorer=None, lid_predict=None,
                 blocklist=None, config=None, workers=10, host_interval=None, scope="seed",
                 session=None, link_filter=None):
        assert crawler in ("B", "C", "CN")
        assert scope in ("seed", "open")  # design 5.2 (seed, GlotWeb rule) or design v1 6.4 (open)
        self.scope = scope
        self.cfg = config or load_config()
        self.crawler, self.lang, self.seeds, self.budget = crawler, lang, list(seeds), budget
        self.out_dir = out_dir
        if crawler in ("C", "CN") and scorer is None:
            raise ValueError("crawler %s needs a scorer" % crawler)
        self.scorer = scorer if crawler in ("C", "CN") else None
        # A scorer with link_count = True (zero-shot GBM) needs the link count of the source page before it
        # Scores the first link of the page. Only the batched path (score_many after the link loop) gives this.
        self.link_count = bool(getattr(self.scorer, "link_count", False))
        if self.link_count and not hasattr(self.scorer, "score_many"):
            raise ValueError("a scorer with link_count needs score_many")
        self.lid_predict = lid_predict
        self.blocklist = load_blocklist() if blocklist is None else blocklist
        self.workers = workers
        self.interval = self.cfg["host_interval_s"] if host_interval is None else host_interval
        self.ua = self.cfg["user_agent"]
        self.timeout = self.cfg["request_timeout"]
        self.thr = self.cfg["lid_threshold"]
        self.session = requests.Session() if session is None else session  # fetch backend seam
        self.fatal = None  # first fatal scorer error (attribute fatal=True); run() raises it
        self.link_filter = link_filter  # closed graph (replay only); None on the live web
        self.session.headers["User-Agent"] = self.ua
        self.robots = Robots(self.session, self.ua, self.cfg["robots_cache_s"], self._host_wait,
                             self.timeout)
        self.cond = threading.Condition()  # guards frontier, visited, counter, busy, stop
        self.novelty = Novelty() if crawler == "CN" else None
        self.frontier = Frontier(crawler, self.novelty)
        self.visited = set()
        self.counter = 0
        self.busy = 0
        self.stop = False
        self.host_lock = threading.Lock()
        self.host_next = {}
        self.log_lock = threading.Lock()
        self.stats = {"skipped_blocklist": 0, "skipped_robots": 0, "skipped_visited": 0}

    def _host_wait(self, host):
        with self.host_lock:
            now = time.monotonic()
            t = max(now, self.host_next.get(host, 0.0))
            self.host_next[host] = t + self.interval
        if t > now:
            time.sleep(t - now)

    def _write(self, f, rec):
        with self.log_lock:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    def _warc(self, url, resp, body):
        from warcio.statusandheaders import StatusAndHeaders
        hdrs = [(k, v) for k, v in resp.headers.items()
                if k.lower() not in ("content-encoding", "transfer-encoding", "content-length")]
        hdrs.append(("Content-Length", str(len(body))))
        sh = StatusAndHeaders("%d %s" % (resp.status_code, resp.reason or "OK"), hdrs,
                              protocol="HTTP/1.1")
        rec = self.warc_writer.create_warc_record(url, "response", payload=io.BytesIO(body),
                                                  http_headers=sh)
        with self.log_lock:
            self.warc_writer.write_record(rec)

    def run(self):
        from warcio.warcwriter import WARCWriter
        os.makedirs(self.out_dir, exist_ok=True)
        self.f_fetch = open(os.path.join(self.out_dir, "fetches.jsonl"), "w")
        self.f_links = open(os.path.join(self.out_dir, "links.jsonl"), "w")
        self.f_warc = open(os.path.join(self.out_dir, "crawl.warc.gz"), "wb")
        self.warc_writer = WARCWriter(self.f_warc, gzip=True)
        for s in self.seeds:  # seeds first, highest priority
            self.frontier.add(normalize_url(s), s, SEED_SCORE)
        try:
            if self.budget > 0:
                ts = [threading.Thread(target=self._worker, daemon=True) for _ in range(self.workers)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
        finally:
            for f in (self.f_fetch, self.f_links, self.f_warc):
                f.close()
        self.stats["robots_requests"] = self.robots.n_requests
        if self.fatal is not None:
            raise self.fatal
        return self.counter

    def _worker(self):
        while True:
            with self.cond:
                while True:
                    if self.stop:
                        return
                    item = self.frontier.pop()
                    if item:
                        self.busy += 1
                        break
                    if self.busy == 0:
                        self.stop = True
                        self.cond.notify_all()
                        return
                    self.cond.wait()
            try:
                self._process(*item)
            except Exception as e:  # never kill a worker
                if getattr(e, "fatal", False):  # a paid scorer failed: stop the run, never score 0
                    with self.cond:
                        self.fatal = self.fatal or e
                        self.stop = True
                        self.cond.notify_all()
                with self.log_lock:
                    print("worker error:", repr(e))
            finally:
                with self.cond:
                    self.busy -= 1
                    self.cond.notify_all()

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
        self._host_wait(urlsplit(url).netloc.lower())
        with self.cond:  # reserve the fetch slot before the request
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
        html = None
        try:
            resp = self._get(url)
            try:
                chunks, n = [], 0
                for ch in resp.iter_content(65536):
                    chunks.append(ch)
                    n += len(ch)
                    if n >= MAX_BODY:
                        break
                body = b"".join(chunks)[:MAX_BODY]
                del chunks
            finally:
                resp.close()
            rec["status"] = resp.status_code
            rec["final_url"] = resp.url
            rec["bytes"] = len(body)
            self._warc(url, resp, body)
            ctype = resp.headers.get("Content-Type", "").lower()
            if body and ("html" in ctype or "xml" in ctype or "text" in ctype or not ctype):
                html = body.decode(resp.encoding or "utf-8", errors="replace")
            del body
        except Exception as e:
            rec["error"] = type(e).__name__
        # Parity with crawler A: `visited` holds the requested URL only (not the redirect target).
        if html is not None and rec["status"] is not None and rec["status"] < 400:
            try:
                self._analyze(rec, html, idx)
            except Exception as e:  # keep the fetch record; a lost record shows as budget-1
                if getattr(e, "fatal", False):
                    self._write(self.f_fetch, rec)
                    raise
                rec["error"] = "AnalyzeError:" + type(e).__name__
        html = None
        if self.scorer is not None and hasattr(self.scorer, "observe"):
            # The zero-shot crawl arms arm 4: the label of this page is known only now (after its fetch); the scorer may learn from it
            self.scorer.observe(norm, rec)
        if self.novelty is not None and rec["text_len"]:
            with self.cond:  # same lock as the frontier
                rec["novel"] = self.novelty.record(norm, rec["text_sha1"])
        self._write(self.f_fetch, rec)

    def _get(self, url, max_hops=10):
        """GET with manual redirects so every hop obeys the per-host interval."""
        for hop in range(max_hops + 1):
            if hop:
                self._host_wait(urlsplit(url).netloc.lower())
            resp = self.session.get(url, timeout=self.timeout, allow_redirects=False, stream=True)
            loc = resp.headers.get("Location")
            if resp.is_redirect and loc and hop < max_hops:
                resp.close()
                url = urljoin(url, loc)
                continue
            return resp
        return resp

    def _in_scope(self, url):
        if self.scope == "open":
            return in_scope_open(url)
        return in_scope(url, self.seeds)

    def _analyze(self, rec, html, idx):
        import trafilatura
        text = trafilatura.extract(html)
        lab = conf = None
        if text:
            rec["text_len"] = len(text)
            rec["text_sha1"] = hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()
            lab, conf = self.lid_predict(text)
            rec["lid_label"], rec["lid_conf"] = lab, conf
            rec["verified"] = bool(lab == self.lang and conf is not None and conf >= self.thr)
        seen, dropped = set(), set()
        scoped = set()  # distinct in-scope links before the closed-graph filter (= n_links on the live web)
        batch = self.scorer is not None and hasattr(self.scorer, "score_many")
        pending = []
        # Parity with crawler A: resolve links against the requested URL, not final_url.
        for l in extract_links(html, rec["url"]):
            dst = l["dst_url"]
            try:
                if dst in seen or not self._in_scope(dst):
                    continue
                n = normalize_url(dst)
            except ValueError:  # bad netloc (for example NFKC): skip this link only
                continue
            scoped.add(dst)
            if self.link_filter is not None and dst not in dropped and not self.link_filter(dst):
                dropped.add(dst)  # closed graph: the target is not in the stored copy
                continue
            if dst in dropped:
                continue
            seen.add(dst)  # one record per distinct dst_url per page, first anchor wins
            lr = {"src_url": rec["url"], "src_fetch_idx": idx, "dst_url": dst, "anchor": l["anchor"],
                  "ctx_left": l["ctx_left"], "ctx_right": l["ctx_right"], "attrs": l["attrs"],
                  "src_lid_label": lab, "src_lid_conf": conf}
            self._write(self.f_links, lr)
            with self.cond:
                skip = n in self.visited or (self.crawler == "B" and n in self.frontier)
            if skip:
                continue
            if batch:  # scorer with score_many (Jev): one batched call per page, after the loop
                pending.append((n, dst, lr))
                continue
            sc = self.scorer(lr) if self.scorer else 0.0
            with self.cond:
                if n not in self.visited:
                    self.frontier.add(n, dst, sc)
                    self.cond.notify()
        if self.link_count:  # all links of the page are known now; no link of the page has a score yet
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--crawler", required=True, choices=["B", "C", "CN"])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--budget", required=True, type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scorer")
    ap.add_argument("--label-mode", choices=("multiclass", "target"), default="multiclass")
    ap.add_argument("--scorer-map", help="JSON label -> model path or {model, mode, fset}; replaces --scorer")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--scope", choices=["seed", "open"], default="seed",
                    help="seed: GlotWeb rule (design 5.2, default); open: any http(s) host (design v1 6.4)")
    ap.add_argument("--replay-store", help="SQLite stored copy (design 5): fetch from it, not live")
    ap.add_argument("--replay-log", help="JSONL log of replay requests (boundary flag per request)")
    ap.add_argument("--fixed-order", action="store_true",
                    help="one worker, so the replay fetch order is deterministic")
    ap.add_argument("--closed-graph", action="store_true",
                    help="drop links to URLs outside the store (needs --replay-store; D18 A)")
    ap.add_argument("--oracle", action="store_true",
                    help="C/CN scorer from the store labels (needs --replay-store): upper reference")
    a = ap.parse_args(argv)
    cfg = load_config()
    scorer = None
    session = store = link_filter = None
    host_interval = None
    workers = a.workers
    if a.replay_store:
        from .store import ReplaySession, Store
        store = Store(a.replay_store)
        session = ReplaySession(store, a.replay_log)
        host_interval = 0.0  # no live host: no wait
        if a.fixed_order:
            workers = 1
        if a.closed_graph:
            from .store import ClosedGraph
            link_filter = ClosedGraph(store, cfg["user_agent"])
    elif a.closed_graph:
        ap.error("--closed-graph needs --replay-store")
    if a.crawler in ("C", "CN"):
        if a.oracle:
            if store is None:
                ap.error("--oracle needs --replay-store")
            from .store import OracleScorer
            scorer = OracleScorer(store, a.lang, cfg["lid_threshold"])
        elif a.scorer_map:
            scorer = scorer_from_map(a.scorer_map, a.lang)
        elif a.scorer:
            scorer = FastTextScorer(a.scorer, a.lang, label_mode=a.label_mode)
        else:
            ap.error("crawler %s needs --scorer or --scorer-map" % a.crawler)
    model = lidmod.load_model(cfg["glotlid_model_path"])  # once per process, shared by threads
    c = LoopCrawler(a.crawler, a.lang, read_seeds(a.seeds), a.budget, a.out, scorer=scorer,
                    lid_predict=lambda t: lidmod.predict(model, t), config=cfg, workers=workers,
                    scope=a.scope, host_interval=host_interval, session=session,
                    link_filter=link_filter)
    n = c.run()
    if a.replay_store:
        c.stats.update(replay_page_requests=session.n_page_requests, replay_boundary=session.n_boundary,
                       replay_robots_miss=session.n_robots_miss, workers=workers)
        if link_filter is not None:
            c.stats["closed_graph"] = link_filter.report()
        session.close()
        with open(os.path.join(a.out, "replay_stats.json"), "w") as f:
            json.dump(dict(c.stats, fetches=n), f, indent=1)
    print("fetches:", n, c.stats)


if __name__ == "__main__":
    main()
