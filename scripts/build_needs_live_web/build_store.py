"""The budget pilot step 2: build the stored copy (design 5.3; politeness design 11).

Phase site (one process per label):
  python scripts/build_needs_live_web/build_store.py site --lang bre_Latn --seeds data/dev_split/batch1/seeds/bre_Latn.txt \
      --store-dir ~/lrl-crawl-data/dev_split/batch1/store --cap 2000
  One thread per sampled host ("owner"). Each owner fetches FIFO (BFS) from its seeds, up to
  --cap fetches. D18 B: an owner that reaches --cap with URLs left in its queue goes on up to
  --cap-raise fetches. Cap accounting (design 5.3 step 3): a URL that robots.txt blocks does not count. A link is a site link if it is in scope under design 5.2 (netloc endswith a
  seed netloc); it goes to the owner with the longest matching netloc. Other links are one-hop
  candidates (written to <store-dir>/<lang>.onehop.jsonl).
Phase onehop (one process for all labels, so one host limiter for all one-hop hosts):
  python scripts/build_needs_live_web/build_store.py onehop --lang bre_Latn --lang ... --store-dir ... --per-host 25
  Fetch each one-hop candidate (first --per-host per netloc per label, in discovery order).
  Do not follow links of one-hop pages.

Every request: project user agent, robots.txt (urllib.robotparser, cached per scheme://netloc),
min --interval s between requests to one netloc (one limiter per process), manual redirects
(every hop is a stored row, every hop obeys robots and the interval).
"""
import argparse
import datetime
import gzip
import json
import os
import resource
import sys
import threading
import time
import urllib.robotparser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlsplit

import requests

sys.path.insert(0, next(p for p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
     if os.path.isdir(os.path.join(p, "src"))))  # repo root; the release: also from scripts/<subdir>/
from src.loop_crawler import MAX_BODY, load_config, read_seeds  # noqa
from src.scope import in_scope  # noqa
from src.seeds import HostLimiter  # noqa
from src.store import (decode_body, link_targets, open_store, reduce_body, site_key,  # noqa
                       store_path, text_like)
from src.urlnorm import normalize_url  # noqa

MAX_HOPS = 10


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


class Writer:
    """Thread-safe row writer for one store; commit every 200 rows."""

    def __init__(self, path):
        self.con = open_store(path)
        self.lock = threading.Lock()
        self.n = 0
        self.known = {r[0]: (r[1], r[2]) for r in self.con.execute("SELECT url, status, location FROM pages")}

    def page(self, row):
        with self.lock:
            self.con.execute(
                "INSERT OR IGNORE INTO pages (url, norm, kind, owner, status, error, reason, location, ctype,"
                " headers, nbytes, body, ts, reduced) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (row["url"], row["norm"], row["kind"], row["owner"], row["status"], row["error"],
                 row["reason"], row["location"], row["ctype"], json.dumps(row["headers"]), row["nbytes"],
                 row["body"], row["ts"], int(row["reduced"])))
            self.known[row["url"]] = (row["status"], row["location"])
            self.n += 1
            if self.n % 200 == 0:
                self.con.commit()

    def robots(self, site, status, error, text, ts):
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO robots VALUES (?,?,?,?,?)", (site, status, error, text, ts))

    def meta(self, k, v):
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, json.dumps(v)))

    def close(self):
        with self.lock:
            self.con.commit()
            self.con.close()


class BuildRobots:
    """Same rule as loop_crawler.Robots (401/403 disallow all, 200 parse, else allow all),
    one GET per scheme://netloc per process; result rows go to every writer that asks."""

    def __init__(self, ua, timeout, limiter):
        self.ua, self.timeout, self.limiter = ua, timeout, limiter
        self.cache = {}
        self.locks = {}
        self.lock = threading.Lock()
        self.tl = threading.local()
        self.n_requests = 0

    def _sess(self):
        s = getattr(self.tl, "s", None)
        if s is None:
            s = self.tl.s = requests.Session()
        return s

    def allowed(self, url, writer):
        site = site_key(url)
        with self.lock:
            lk = self.locks.setdefault(site, threading.Lock())
        with lk:
            ent = self.cache.get(site)
            if ent is None:
                rp = urllib.robotparser.RobotFileParser()
                status = err = text = None
                try:
                    self.limiter.wait(urlsplit(url).netloc.lower())
                    with self.lock:
                        self.n_requests += 1
                    r = self._sess().get(site + "/robots.txt", timeout=self.timeout,
                                         headers={"User-Agent": self.ua})
                    status = r.status_code
                    if status in (401, 403):
                        rp.disallow_all = True
                    elif status == 200:
                        text = r.text
                        rp.parse(text.splitlines())
                    else:
                        rp.allow_all = True
                except Exception as e:
                    err = type(e).__name__
                    rp.allow_all = True
                ent = self.cache[site] = (rp, status, err, text, now(), set())
            if id(writer) not in ent[5]:
                writer.robots(site, ent[1], ent[2], ent[3], ent[4])
                ent[5].add(id(writer))
        return ent[0].can_fetch(self.ua, url)


class Fetcher:
    def __init__(self, cfg, limiter, robots, interval):
        self.ua, self.timeout = cfg["user_agent"], cfg["request_timeout"]
        self.limiter, self.robots = limiter, robots
        self.tl = threading.local()
        self.stats = {"requests": 0, "robots_blocked": 0, "errors": 0}
        self.lock = threading.Lock()

    def _sess(self):
        s = getattr(self.tl, "s", None)
        if s is None:
            s = self.tl.s = requests.Session()
            s.headers["User-Agent"] = self.ua
        return s

    def _one(self, url):
        """One GET without redirects. Returns a row dict (no kind/owner) and the body bytes."""
        self.limiter.wait(urlsplit(url).netloc.lower())
        with self.lock:
            self.stats["requests"] += 1
        row = {"url": url, "norm": normalize_url(url), "status": None, "error": None, "reason": None,
               "location": None, "ctype": None, "headers": [], "nbytes": 0, "body": None, "ts": now(),
               "reduced": 0}
        body = b""
        try:
            resp = self._sess().get(url, timeout=self.timeout, allow_redirects=False, stream=True)
            try:
                row["status"], row["reason"] = resp.status_code, resp.reason
                ctype = resp.headers.get("Content-Type", "")
                row["ctype"] = ctype
                row["headers"] = [[k, v] for k, v in resp.headers.items()
                                  if k.lower() in ("content-type", "location", "content-language")]
                loc = resp.headers.get("Location")
                if resp.is_redirect and loc:
                    row["location"] = urljoin(url, loc)
                elif resp.status_code < 400 and text_like(ctype):
                    chunks, n = [], 0
                    for ch in resp.iter_content(65536):
                        chunks.append(ch)
                        n += len(ch)
                        if n >= MAX_BODY:
                            break
                    body = b"".join(chunks)[:MAX_BODY]
                    row["nbytes"] = len(body)
                    body, row["reduced"] = reduce_body(body)
                    row["body"] = gzip.compress(body, 6) if body else None
            finally:
                resp.close()
        except Exception as e:
            row["error"] = type(e).__name__
            with self.lock:
                self.stats["errors"] += 1
        return row, body

    def chain(self, url, writer, kind, owner, hops=None):
        """Fetch url and its redirects (each hop a row). Returns (final row or None, body, n_new,
        blocked). blocked is True if robots.txt blocks the first URL: the crawler does not spend
        budget on it, so it does not count to the cap. A later hop that robots.txt blocks is not
        fetched (the replay sees a boundary there)."""
        n_new = 0
        for hop in range(MAX_HOPS + 1):
            k = writer.known.get(url)
            if k is not None:  # stored before (by this label): follow, do not refetch
                status, loc = k
                if loc and hop < MAX_HOPS:
                    url = loc
                    continue
                return None, b"", n_new, False
            if not self.robots.allowed(url, writer):
                with self.lock:
                    self.stats["robots_blocked"] += 1
                return None, b"", n_new, hop == 0
            row, body = self._one(url)
            row.update(kind=kind, owner=owner)
            writer.page(row)
            if hops is not None:
                hops.append(row)
            n_new += 1
            if row["location"] and hop < MAX_HOPS:
                url = row["location"]
                continue
            return row, body, n_new, False
        return None, b"", n_new, False


class HostCap:
    """Per-owner cap (design 5.3 step 2, D18 B). Each owner may fetch `cap` URLs. If it
    reaches `cap` and URLs are left in its queue, its cap goes up once to `cap_raise`.
    count() takes the result of one queued URL; a robots-blocked URL does not count."""

    def __init__(self, owners, cap, cap_raise=None):
        self.cap, self.cap_raise = cap, max(cap, cap_raise or cap)
        self.limit = {o: cap for o in owners}
        self.fetched = {o: 0 for o in owners}

    def at_limit(self, o, queued):
        """True if owner o must stop now. Raise the limit if o is at `cap` with URLs left."""
        if self.fetched[o] >= self.limit[o] and queued > 0 and self.limit[o] < self.cap_raise:
            self.limit[o] = self.cap_raise
        return self.fetched[o] >= self.limit[o]

    def count(self, o, robots_blocked):
        if not robots_blocked:
            self.fetched[o] += 1

    def raised(self):
        return sorted(o for o, v in self.limit.items() if v > self.cap)

    def hit(self, limit):
        return sorted(o for o, v in self.fetched.items() if v >= limit)


def owner_of(dst, owners):
    net = urlsplit(dst).netloc
    best = None
    for o in owners:
        if net.endswith(o) and (best is None or len(o) > len(best)):
            best = o
    return best


def run_site(a, cfg):
    seeds = read_seeds(a.seeds)
    owners = sorted({urlsplit(s).netloc for s in seeds})
    os.makedirs(a.store_dir, exist_ok=True)
    writer = Writer(store_path(a.store_dir, a.lang))
    limiter = HostLimiter(a.interval)
    robots = BuildRobots(cfg["user_agent"], cfg["request_timeout"], limiter)
    fetcher = Fetcher(cfg, limiter, robots, a.interval)
    queues = {o: deque() for o in owners}
    seen = set()
    hc = HostCap(owners, a.cap, getattr(a, "cap_raise", None))
    fetched = hc.fetched
    overflow = {o: 0 for o in owners}
    onehop_seen = set()
    f_one = open(os.path.join(a.store_dir, a.lang + ".onehop.jsonl"), "a")
    cond = threading.Condition()
    busy = [0]
    t0 = time.time()
    for s in seeds:
        n = normalize_url(s)
        if n not in seen:
            seen.add(n)
            queues[owner_of(s, owners)].append(s)

    def done():
        return busy[0] == 0 and all(not q for q in queues.values())

    def worker(o):
        while True:
            with cond:
                while not queues[o] or hc.at_limit(o, len(queues[o])):
                    if queues[o] and hc.at_limit(o, len(queues[o])):
                        overflow[o] += len(queues[o])
                        queues[o].clear()
                    if done():
                        cond.notify_all()
                        return
                    cond.wait(5)
                url = queues[o].popleft()
                busy[0] += 1
            blocked = False
            try:
                row, body, _, blocked = fetcher.chain(url, writer, "site", o)
                links = []
                if row is not None and row["status"] is not None and row["status"] < 400 and body \
                        and text_like(row["ctype"]):
                    html = decode_body(body, row["headers"])
                    links = link_targets(html, url)  # crawler resolves against the requested URL
                site_new, one_new = [], []
                for dst in links:
                    try:
                        n = normalize_url(dst)
                    except ValueError:
                        continue
                    if in_scope(dst, seeds):
                        site_new.append((n, dst))
                    else:
                        one_new.append((n, dst))
                with cond:
                    for n, dst in site_new:
                        if n not in seen:
                            seen.add(n)
                            queues[owner_of(dst, owners)].append(dst)
                    for n, dst in one_new:
                        if n not in onehop_seen:
                            onehop_seen.add(n)
                            f_one.write(json.dumps({"url": dst, "norm": n, "src_owner": o}) + "\n")
            except Exception as e:
                print("worker error", o, repr(e), flush=True)
            finally:
                with cond:
                    hc.count(o, blocked)
                    busy[0] -= 1
                    cond.notify_all()

    def progress():
        while not stop.is_set():
            stop.wait(60)
            with cond:
                print(now(), a.lang, "fetched", sum(fetched.values()), "queued",
                      sum(len(q) for q in queues.values()), "rows", writer.n, fetcher.stats, flush=True)

    stop = threading.Event()
    pt = threading.Thread(target=progress, daemon=True)
    pt.start()
    ts = [threading.Thread(target=worker, args=(o,)) for o in owners]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    f_one.close()
    info = {"lang": a.lang, "cap": a.cap, "cap_raise": hc.cap_raise, "owners": owners,
            "fetched_per_owner": fetched, "limit_per_owner": hc.limit,
            "overflow_per_owner": overflow, "hit_cap": hc.hit(a.cap), "raised": hc.raised(),
            "hit_cap_raise": [o for o in hc.raised() if fetched[o] >= hc.cap_raise],
            "onehop_candidates": len(onehop_seen), "rows": writer.n, "stats": fetcher.stats,
            "robots_requests": robots.n_requests, "seconds": round(time.time() - t0, 1),
            "started": datetime.datetime.fromtimestamp(t0, datetime.timezone.utc).isoformat(), "ended": now()}
    writer.meta("site_phase", info)
    writer.close()
    with open(os.path.join(a.store_dir, a.lang + ".site_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ("owners",)}), flush=True)


def run_onehop(a, cfg):
    limiter = HostLimiter(a.interval)
    robots = BuildRobots(cfg["user_agent"], cfg["request_timeout"], limiter)
    fetcher = Fetcher(cfg, limiter, robots, a.interval)
    writers = {l: Writer(store_path(a.store_dir, l)) for l in a.lang}
    t0 = time.time()
    # Per label: candidates in discovery order, max per_host per netloc; skip norms stored already
    tasks = {}  # netloc -> list of (url, [labels])
    by_url = {}
    info = {"per_host": a.per_host, "labels": {}}
    for l in a.lang:
        # Repair: the selection of the first pass saw only the site rows, so leave out the onehop rows
        q = "SELECT norm FROM pages" + (" WHERE kind != 'onehop'" if a.repair else "")
        stored = {r[0] for r in writers[l].con.execute(q)}
        per_net, n_cand, n_take, n_capped = {}, 0, 0, 0
        cand = os.path.join(a.store_dir, l + ".onehop.jsonl")
        with (open(cand) if os.path.exists(cand) else gzip.open(cand + ".gz", "rt")) as f:
            for line in f:
                c = json.loads(line)
                n_cand += 1
                if c["norm"] in stored:
                    continue
                net = urlsplit(c["url"]).netloc.lower()
                if per_net.get(net, 0) >= a.per_host:
                    n_capped += 1
                    continue
                per_net[net] = per_net.get(net, 0) + 1
                n_take += 1
                key = c["norm"]
                if key not in by_url:
                    by_url[key] = [c["url"], [], c["src_owner"]]
                    tasks.setdefault(net, []).append(key)
                by_url[key][1].append(l)
        info["labels"][l] = {"candidates": n_cand, "taken": n_take, "capped": n_capped,
                             "netlocs": len(per_net),
                             "netlocs_at_cap": sum(1 for v in per_net.values() if v >= a.per_host)}
        print(l, info["labels"][l], flush=True)
    if a.repair:  # fetch again only the selected URLs that a label does not have (first pass errors)
        for key in list(by_url):
            url, labels, src = by_url[key]
            miss = [l for l in labels if url not in writers[l].known]
            if miss:
                by_url[key][1] = miss
            else:
                del by_url[key]
        tasks = {n: [k for k in ks if k in by_url] for n, ks in tasks.items()}
        tasks = {n: ks for n, ks in tasks.items() if ks}
        info["repair_urls"] = len(by_url)
        print("repair", len(by_url), "urls on", len(tasks), "netlocs", flush=True)
    done = [0]
    lock = threading.Lock()

    def do_net(net):
        for key in tasks[net]:
            url, labels, src = by_url[key]
            first = writers[labels[0]]
            try:
                hops = []
                fetcher.chain(url, first, "onehop", src, hops=hops)
                for l in labels[1:]:  # copy the rows of this chain to the other labels
                    w = writers[l]
                    for r in hops:
                        if r["url"] not in w.known:
                            w.page(r)
                        robots.allowed(r["url"], w)
            except Exception as e:
                print("onehop error", net, repr(e), flush=True)
            with lock:
                done[0] += 1
                if done[0] % 500 == 0:
                    print(now(), "onehop done", done[0], "of", len(by_url), fetcher.stats, flush=True)

    # Big netlocs first so the longest serial queues start early
    nets = sorted(tasks, key=lambda n: -len(tasks[n]))
    with ThreadPoolExecutor(a.threads) as ex:
        list(ex.map(do_net, nets))
    info.update(onehop_urls=len(by_url), netlocs=len(tasks), stats=fetcher.stats,
                robots_requests=robots.n_requests, seconds=round(time.time() - t0, 1), ended=now())
    for l, w in writers.items():
        w.meta("onehop_repair" if a.repair else "onehop_phase", info)
        w.close()
    with open(os.path.join(a.store_dir, "onehop_repair_info.json" if a.repair else "onehop_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["site", "onehop"])
    ap.add_argument("--lang", action="append", required=True)
    ap.add_argument("--seeds")
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--cap-raise", type=int, default=10000,
                    help="D18 B: a host at --cap with URLs left goes on up to this cap (= --cap: off)")
    ap.add_argument("--per-host", type=int, default=25)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--repair", action="store_true",
                    help="onehop: same selection, fetch only the URLs that a label does not have")
    ap.add_argument("--interval", type=float, default=None)
    a = ap.parse_args(argv)
    # Each thread keeps two sessions with up to 10 pooled sockets each: 48 threads use ~1,000 fds,
    # The default soft limit is 1,024 (the test bed onehop_13 lost 304 URLs to "unable to open database file")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, min(hard, 65536)), hard))
    cfg = load_config()
    if a.interval is None:
        a.interval = cfg["host_interval_s"]
    assert a.interval >= 1.0, "design 11: min 1 s per host"
    if a.phase == "site":
        assert len(a.lang) == 1 and a.seeds
        a.lang = a.lang[0]
        run_site(a, cfg)
    else:
        run_onehop(a, cfg)


if __name__ == "__main__":
    main()
