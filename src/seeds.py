"""GlotCC seed builder (design v1 6.2; test-bed seeds: scripts/build_needs_live_web/sample_sites.py, design 5.1).

python -m src.seeds --lang bre_Latn [--lang ...] --out data/seeds/
"""
import argparse
import glob
import json
import os
import random
import threading
import time
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit

import yaml

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "crawl.yaml")
from src.paths import data_path  # noqa

DATA_ROOT = data_path("tmp", "e3")
GLOTCC_DIR = DATA_ROOT + "/glotcc/v1.0"
BLOCKLIST_PATH = DATA_ROOT + "/filterlist.txt"
URL_COLUMN = "warc-target-uri"
SEED = 42
MAX_PER_HOST = 3
TARGET = 30
MAX_CONCURRENT = 4


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def load_blocklist(path=BLOCKLIST_PATH):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def read_glotcc_urls(lang, root=GLOTCC_DIR):
    """Step 1. Directory names use '-' instead of '_'."""
    import pyarrow.parquet as pq
    d = os.path.join(root, lang.replace("_", "-"))
    urls = []
    for f in sorted(glob.glob(os.path.join(d, "*.parquet"))):
        urls.extend(pq.read_table(f, columns=[URL_COLUMN]).column(0).to_pylist())
    return [u for u in urls if u]


def host_of(url):
    return urlsplit(url).netloc.lower()


def drop_blocked(urls, blocklist):
    """Step 2: substring match."""
    return [u for u in urls if not any(b in u for b in blocklist)]


def shuffle(urls, seed=SEED):
    """Step 3. Dedupe and sort first so the result does not depend on file order."""
    urls = sorted(set(urls))
    random.Random(seed).shuffle(urls)
    return urls


def cap_per_host(urls, max_per_host=MAX_PER_HOST):
    """Step 4: in sequence, max N per host."""
    counts, out = {}, []
    for u in urls:
        h = host_of(u)
        if counts.get(h, 0) < max_per_host:
            counts[h] = counts.get(h, 0) + 1
            out.append(u)
    return out


def candidates(urls, blocklist):
    return cap_per_host(shuffle(drop_blocked(urls, blocklist)))


def is_keep(label, conf, lang, threshold=0.7):
    """Step 6: strict '>'."""
    return label == lang and conf is not None and conf > threshold


class HostLimiter:
    def __init__(self, interval):
        self.interval = interval
        self._lock = threading.Lock()
        self._next = {}

    def wait(self, host):
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next.get(host, 0.0))
            self._next[host] = t + self.interval
        if t > now:
            time.sleep(t - now)


class Robots:
    def __init__(self, session, user_agent, timeout, limiter, cache_s=86400):
        self.session, self.ua, self.timeout = session, user_agent, timeout
        self.limiter, self.cache_s = limiter, cache_s
        self._cache = {}
        self._locks = {}
        self._lock = threading.Lock()

    def _load(self, scheme, netloc):
        rp = urllib.robotparser.RobotFileParser()
        url = "%s://%s/robots.txt" % (scheme, netloc)
        try:
            self.limiter.wait(netloc)
            r = self.session.get(url, timeout=self.timeout,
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

    def allowed(self, url):
        p = urlsplit(url)
        key = (p.scheme, p.netloc.lower())
        with self._lock:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            ent = self._cache.get(key)
            if ent is None or time.time() - ent[0] > self.cache_s:
                ent = (time.time(), self._load(*key))
                self._cache[key] = ent
        return ent[1].can_fetch(self.ua, url)


def check_url(url, lang, ctx):
    """Step 5-6 for one URL. Returns the checks record."""
    import trafilatura
    from src import lid
    rec = {"url": url, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "status": None, "error": None, "lid_label": None, "lid_conf": None,
           "kept": False, "robots_skipped": False}
    if not ctx["robots"].allowed(url):
        rec["robots_skipped"] = True
        return rec
    try:
        ctx["limiter"].wait(host_of(url))
        r = ctx["session"].get(url, timeout=ctx["timeout"],
                               headers={"User-Agent": ctx["ua"]})
        rec["status"] = r.status_code
        if r.status_code >= 400:
            rec["error"] = "http_%d" % r.status_code
            return rec
        text = trafilatura.extract(r.text)
    except Exception as e:
        rec["error"] = type(e).__name__
        return rec
    if not text:
        rec["error"] = "no_text"
        return rec
    with ctx["lid_lock"]:
        label, conf = lid.predict(ctx["model"], text)
    rec["lid_label"], rec["lid_conf"] = label, conf
    rec["kept"] = is_keep(label, conf, lang, ctx["threshold"])
    return rec


def build_seeds(lang, cands, ctx, target=TARGET, check=check_url,
                max_concurrent=MAX_CONCURRENT):
    """Check candidates in order, in rounds of at most `need` URLs, until target kept.
    Returns (kept_urls in candidate order, records)."""
    kept, records, i = [], [], 0
    with ThreadPoolExecutor(max_concurrent) as ex:
        while len(kept) < target and i < len(cands):
            batch = cands[i:i + (target - len(kept))]
            i += len(batch)
            for rec in ex.map(lambda u: check(u, lang, ctx), batch):
                records.append(rec)
                if rec["kept"]:
                    kept.append(rec["url"])
    return kept, records


def summarize(records):
    return {"checked": len(records),
            "kept": sum(r["kept"] for r in records),
            "robots_skipped": sum(r["robots_skipped"] for r in records),
            "errors": sum(1 for r in records if r["error"])}


def main(argv=None):
    import requests
    from src import lid
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", action="append", required=True)
    ap.add_argument("--out", default="data/seeds/")
    ap.add_argument("--glotcc", default=GLOTCC_DIR)
    ap.add_argument("--blocklist", default=BLOCKLIST_PATH)
    a = ap.parse_args(argv)
    cfg = load_config()
    blocklist = load_blocklist(a.blocklist)
    model = lid.load_model(cfg["glotlid_model_path"])  # once for all languages
    limiter = HostLimiter(cfg["host_interval_s"])
    session = requests.Session()
    ctx = {"session": session, "ua": cfg["user_agent"], "timeout": cfg["request_timeout"],
           "limiter": limiter, "model": model, "lid_lock": threading.Lock(),
           "threshold": cfg["lid_threshold"],
           "robots": Robots(session, cfg["user_agent"], cfg["request_timeout"],
                            limiter, cfg["robots_cache_s"])}
    os.makedirs(a.out, exist_ok=True)
    for lang in a.lang:
        cands = candidates(read_glotcc_urls(lang, a.glotcc), blocklist)
        kept, recs = build_seeds(lang, cands, ctx)
        with open(os.path.join(a.out, lang + ".txt"), "w") as f:
            f.write("".join(u + "\n" for u in kept))
        with open(os.path.join(a.out, lang + ".checks.jsonl"), "w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        print(lang, len(cands), "candidates", summarize(recs), flush=True)


if __name__ == "__main__":
    main()
