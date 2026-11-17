"""Stored-copy test set (design 5): SQLite store per label, reader and replay session.

One store file per label: <dir>/<lang>.sqlite. Table `pages` has one row per requested URL
(every redirect hop is its own row). Table `robots` has one row per scheme://netloc.
Bodies are gzip blobs, only for text-like responses (the same rule the crawler uses to decode).

ReplaySession has the part of the requests.Session interface that the loop crawler uses
(`headers`, `get`). A URL that is not in the store raises BoundaryMiss: the crawler records a
failed fetch that counts against the budget (design 5.6, rule for a request outside the copy).
"""
import gzip
import hashlib
import json
import os
import re
import sqlite3
import threading
import urllib.robotparser
from urllib.parse import urljoin, urlsplit

import requests

from .urlnorm import normalize_url

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
  url TEXT PRIMARY KEY,      -- exact requested URL (one row per redirect hop)
  norm TEXT NOT NULL,        -- normalize_url(url)
  kind TEXT NOT NULL,        -- site | onehop
  owner TEXT,                -- sampled host that owns a site page; source host for onehop
  status INTEGER,            -- HTTP status; NULL on a network error
  error TEXT,                -- exception class name on a network error
  reason TEXT,
  location TEXT,             -- absolute redirect target (status 3xx with Location)
  ctype TEXT,                -- Content-Type header
  headers TEXT,              -- JSON list of [name, value]
  nbytes INTEGER,            -- body length (stored or not)
  body BLOB,                 -- gzip(body), text-like responses only
  reduced INTEGER DEFAULT 0, -- 1 if long inline base64 data: URIs were cut (reduce_body)
  ts TEXT,
  text_len INTEGER, text_sha1 TEXT, lid_label TEXT, lid_conf REAL,
  pf_blocklist INTEGER,      -- 1 if the URL matches the design 5.4 blocklist
  pf_ccbot INTEGER,          -- 1 if robots.txt of scheme://netloc blocks CCBot (design 5.4 step 2)
  labeled INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS pages_norm ON pages(norm);
CREATE TABLE IF NOT EXISTS robots (
  site TEXT PRIMARY KEY,     -- scheme://netloc (lower case)
  status INTEGER, error TEXT, text TEXT, ts TEXT
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


class BoundaryMiss(requests.ConnectionError):
    """The requested URL is not in the stored copy."""


def text_like(ctype):
    """Same rule as LoopCrawler._process for decoding a body."""
    ctype = (ctype or "").lower()
    return "html" in ctype or "xml" in ctype or "text" in ctype or not ctype


_DATA_URI = re.compile(rb"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=]{200,}")


def reduce_body(body):
    """Replace inline base64 data: URIs of 200+ chars by 'data:,'. They carry images, not text
    or http(s) links (some pages are 5 MB of inline images). Returns (body, changed)."""
    out = _DATA_URI.sub(b"data:,", body)
    return out, len(out) != len(body)


def site_key(url):
    p = urlsplit(url)
    return "%s://%s" % (p.scheme.lower(), p.netloc.lower())


def open_store(path, readonly=False):
    if readonly:
        # Timeout: wait for a writer lock instead of failing (a failed read would look like a
        # Failed fetch). The replay must still run on a frozen store: see Store.fingerprint.
        con = sqlite3.connect("file:%s?mode=ro" % path, uri=True, check_same_thread=False, timeout=120)
    else:
        con = sqlite3.connect(path, check_same_thread=False)
        con.executescript(SCHEMA)
    return con


def decode_body(body, headers):
    """Same decode as the crawler: resp.encoding (requests rule from the headers) or utf-8."""
    enc = requests.utils.get_encoding_from_headers(requests.structures.CaseInsensitiveDict(headers))
    try:
        return body.decode(enc or "utf-8", errors="replace")
    except LookupError:  # unknown charset name: requests would fail too; use utf-8
        return body.decode("utf-8", errors="replace")


class Store:
    """Read access. Lookup: exact URL first, then normalized URL (design 5.6, 10.1)."""

    COLS = ("url", "norm", "kind", "owner", "status", "error", "reason", "location", "ctype",
            "headers", "nbytes", "text_len", "text_sha1", "lid_label", "lid_conf",
            "pf_blocklist", "pf_ccbot")

    def __init__(self, path):
        self.path = path
        self.con = open_store(path, readonly=True)
        self.lock = threading.Lock()
        self._robots = {r[0]: (r[1], r[2], r[3]) for r in
                        self.con.execute("SELECT site, status, error, text FROM robots")}

    def fingerprint(self):
        """(size, mtime_ns) of the store file and whether a journal exists. A replay is valid
        only if this is the same before and after the run (no writer during the run)."""
        st = os.stat(self.path)
        return [st.st_size, st.st_mtime_ns, os.path.exists(self.path + "-journal")]

    def _row(self, where, arg):
        with self.lock:
            r = self.con.execute("SELECT %s FROM pages WHERE %s ORDER BY rowid LIMIT 1"
                                 % (",".join(self.COLS), where), (arg,)).fetchone()
        return dict(zip(self.COLS, r)) if r else None

    def lookup(self, url):
        """Row for a request to `url`, or None. A norm match that redirects to the same norm
        (http->https, www) is resolved to the end of its chain, so the replay cannot loop."""
        r = self._row("url = ?", url)
        if r is not None:
            return r
        n = normalize_url(url)
        r = self._row("norm = ?", n)
        seen = set()
        while r is not None and r["location"] and normalize_url(r["location"]) == n and r["url"] not in seen:
            seen.add(r["url"])
            nxt = self._row("url = ?", r["location"])
            if nxt is None:
                break
            r = nxt
        return r

    def body(self, url):
        with self.lock:
            b = self.con.execute("SELECT body FROM pages WHERE url = ?", (url,)).fetchone()
        return gzip.decompress(b[0]) if b and b[0] is not None else b""

    def terminal(self, url, max_hops=10):
        """Follow stored redirects from `url`. Returns the last row or None (miss)."""
        r = self.lookup(url)
        for _ in range(max_hops):
            if r is None or not (r["status"] and 300 <= r["status"] < 400 and r["location"]):
                break
            r = self.lookup(r["location"])
        return r

    def robots(self, site):
        """(status, error, text) for scheme://netloc; other scheme as fallback; None if absent."""
        hit = self._robots.get(site.lower())
        if hit is None:
            s, _, rest = site.lower().partition("://")
            hit = self._robots.get(("https" if s == "http" else "http") + "://" + rest)
        return hit

    def ccbot_fetcher(self):
        """Robots fetcher for postfilter.RobotsCache: text if the stored robots.txt was 2xx."""
        def fetch(robots_url):
            hit = self.robots(robots_url[: -len("/robots.txt")])
            if hit and hit[0] is not None and 200 <= hit[0] < 300:
                return hit[2] or ""
            return None
        return fetch


class ReplayResponse:
    """The part of requests.Response that the crawler and its Robots class read."""

    def __init__(self, url, status, reason, headers, body):
        self.url = url
        self.status_code = status
        self.reason = reason or ""
        self.headers = requests.structures.CaseInsensitiveDict(headers)
        self._body = body
        self.encoding = requests.utils.get_encoding_from_headers(self.headers)

    @property
    def is_redirect(self):
        return "location" in self.headers and self.status_code in (301, 302, 303, 307, 308)

    @property
    def text(self):
        return decode_body(self._body, self.headers)

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def close(self):
        pass


class ReplaySession:
    """Fetch backend that reads the stored copy. Same call shape as requests.Session.get.
    robots.txt requests (allow_redirects left at the default True) read the robots table.
    Every request is logged; a miss is a boundary request."""

    def __init__(self, store, log_path=None):
        self.store = store
        self.headers = {}
        self.lock = threading.Lock()
        self.n_page_requests = 0
        self.n_boundary = 0
        self.n_robots_miss = 0
        self.log = open(log_path, "w") if log_path else None

    def _log(self, rec):
        if self.log:
            self.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.log.flush()

    def get(self, url, timeout=None, allow_redirects=True, stream=False, headers=None):
        p = urlsplit(url)
        if allow_redirects and p.path == "/robots.txt" and not p.query:
            hit = self.store.robots(site_key(url))
            if hit is None or hit[0] is None:
                with self.lock:
                    self.n_robots_miss += 1
                raise BoundaryMiss("robots not stored: " + url)
            return ReplayResponse(url, hit[0], "", [("Content-Type", "text/plain")],
                                  (hit[2] or "").encode("utf-8"))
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
        if r["status"] is None:  # stored network error: replay it as a failed fetch
            raise requests.ConnectionError("stored error %s" % r["error"])
        hdrs = json.loads(r["headers"] or "[]")
        if r["location"]:  # absolute target, so urljoin in the crawler gives the stored hop
            hdrs = [(k, v) for k, v in hdrs if k.lower() != "location"] + [("Location", r["location"])]
        body = self.store.body(r["url"])
        return ReplayResponse(url, r["status"], r["reason"], hdrs, body)

    def close(self):
        if self.log:
            self.log.close()


def sha1_text(text):
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


def link_targets(html, base_url):
    """Dst_url list of linkctx.extract_links without the context (same parser, same filter)."""
    from bs4 import BeautifulSoup
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        soup = BeautifulSoup(html, "lxml")
    out = []
    for a in soup.find_all("a", href=True):
        dst = urljoin(base_url, a["href"].strip())
        if dst.lower().startswith(("http://", "https://")):
            out.append(dst)
    return out


def store_path(store_dir, lang):
    return os.path.join(store_dir, lang + ".sqlite")


class OracleScorer:
    """Upper reference (the budget pilot step 7): the link score is the true answer from the store.
    1.0 if the end of the stored redirect chain of dst_url is a verified page of `lang`
    (lid_label == lang, lid_conf >= threshold, status < 400) that passes post-filter steps 1-2;
    else 0.0 (also for a URL outside the store). Run it in crawler C (greedy by true label)."""

    def __init__(self, store, lang, threshold=0.7):
        self.store, self.lang, self.thr = store, lang, threshold
        self.cache = {}

    def __call__(self, rec):
        url = rec["dst_url"]
        hit = self.cache.get(url)
        if hit is None:
            r = self.store.terminal(url)
            ok = (r is not None and r["status"] is not None and r["status"] < 400
                  and r["lid_label"] == self.lang and r["lid_conf"] is not None and r["lid_conf"] >= self.thr
                  and not r["pf_blocklist"] and not r["pf_ccbot"])
            hit = self.cache[url] = 1.0 if ok else 0.0
        return hit


class ClosedGraph:
    """Link filter for the replay (D18 A, design 5.6, 5.8 point 3). Call with a dst_url
    (one distinct in-scope link of one fetched page): True if Store.lookup finds it, else False
    (the crawler drops the link). Counts per call: `extracted` (all links it sees), `removed`,
    and per destination netloc. `removed_robots` = removed links that the stored robots.txt
    blocks for the user agent (the crawler would skip them without a fetch in any case)."""

    def __init__(self, store, user_agent):
        self.store, self.ua = store, user_agent
        self.cache, self.rp = {}, {}
        self.extracted = self.removed = self.removed_robots = 0
        self.per_host = {}  # netloc -> [extracted, removed]
        self.lock = threading.Lock()

    def _robots_blocks(self, url):
        site = site_key(url)
        rp = self.rp.get(site)
        if rp is None:
            rp = urllib.robotparser.RobotFileParser()
            hit = self.store.robots(site)
            if hit is not None and hit[0] in (401, 403):
                rp.disallow_all = True
            elif hit is not None and hit[0] == 200:
                rp.parse((hit[2] or "").splitlines())
            else:
                rp.allow_all = True
            self.rp[site] = rp
        return not rp.can_fetch(self.ua, url)

    def __call__(self, url):
        with self.lock:
            return self._check(url)

    def _check(self, url):
        keep = self.cache.get(url)
        if keep is None:
            keep = self.cache[url] = self.store.lookup(url) is not None
        net = urlsplit(url).netloc.lower()
        h = self.per_host.setdefault(net, [0, 0])
        self.extracted += 1
        h[0] += 1
        if not keep:
            self.removed += 1
            h[1] += 1
            if self._robots_blocks(url):
                self.removed_robots += 1
        return keep

    def report(self):
        return {"extracted": self.extracted, "removed": self.removed, "removed_robots": self.removed_robots,
                "removed_share": self.removed / self.extracted if self.extracted else None,
                "removed_share_not_robots": ((self.removed - self.removed_robots) / self.extracted
                                             if self.extracted else None),
                "per_host": {k: {"extracted": v[0], "removed": v[1]} for k, v in sorted(self.per_host.items())}}
