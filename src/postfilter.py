"""GlotWeb post-filters (design 5.4) for the verified fetches of crawlers A, B and C.

Input:  <run_dir>/fetches.jsonl (schema design 10.2)
Output: <run_dir>/verified_filtered.jsonl, <run_dir>/postfilter_report.json

Steps, in this sequence, each a row-level port of the upstream script in
src/glotweb_fork/upstream/result_filtering/ (quirks are kept on purpose, see QUIRKS):
  1. domain blocklist    final_filtering.py (remove_entries_with_domains)
  2. robots CCBot filter formatted_output_robots_filtering.py (is_ccbot_blocked)
  3. http/https+www merge http_merge_2.py (merge_sites)
  4. fragment removal    remove_all_hash.py (deduplicate_links)

Upstream works on "sites" (scheme://netloc) with a list of links. Here a site is
the group of verified rows with the same scheme://netloc of `url`; a link is a row.
"""
import argparse
import json
import os
import sys
import time
from urllib.parse import urlparse, urlunparse

from .urlnorm import normalize_url

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BLOCKLIST = os.path.join(_ROOT, 'config', 'filterlist.txt')  # same file as GlotWeb metadata/filterlist.txt (config/filterlist.SOURCE)
ROBOTS_TTL = 24 * 3600
ROBOTS_TIMEOUT = 5  # upstream value

QUIRKS = [
    "blocklist: plain substring match of the entry on the whole url (host, path and query); 'bible.com' also removes 'ebible.com'",
    "blocklist: an empty line in the list would match every url (upstream strips lines but does not skip empty ones); kept",
    "robots: only the group 'User-agent: CCBot' (exact, case-sensitive 'User-agent:' prefix) is read; '*' is ignored",
    "robots: only 'Disallow: /' and 'Allow: /' count; the first one found decides; other paths are ignored",
    "robots: 'Disallow: / # c' (inline comment) is not '/', so it does not block",
    "robots: a later 'User-agent:' line replaces the current group (no group stacking, no blank-line reset)",
    "robots: any non-2xx status or network error = not blocked; redirects are followed",
    "robots: checked per scheme://netloc, so http and https of one host are separate checks",
    "merge: the site key is (site name, netloc.replace('www.','')); replace() hits 'www.' anywhere in the netloc",
    "merge: only exact url strings are unioned (set); http://a/x and https://a/x stay two rows",
    "merge: dedup and sort happen only in groups with 2 or more sites; single sites keep duplicates",
    "merge: upstream sorts the merged links; here the rows keep fetch_idx order",
    "fragment: urlparse/urlunparse round trip also drops an empty '?' and ';'; first occurrence wins; scope is the site",
]

IGNORED_SUBDOMAINS = [
    "www", "en", "de", "fr", "us", "uk", "ca", "mail", "webmail", "email", "ftp", "blog",
    "shop", "help", "support", "docs", "kb", "api", "cdn", "assets", "static", "analytics",
    "track", "metrics", "m", "beta", "staging", "dev", "portal", "dashboard", "media",
    "http", "https", "www1", "www2", "www3",
]  # copy of output_formatter.IGNORED_SUBDOMAINS


def site_of(url):
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}"


def site_name(site_url):
    """Copy of the name logic in output_formatter.categorize_urls."""
    netloc_parts = urlparse(site_url).netloc.split('.')
    primary = [p for p in netloc_parts if p.lower() not in IGNORED_SUBDOMAINS]
    if primary:
        if len(primary[0]) <= 3 and len(primary) > 1:
            return primary[1]
        return primary[0]
    return netloc_parts[0]


# ---- step 1: domain blocklist -------------------------------------------------

def load_blocklist(path=DEFAULT_BLOCKLIST):
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]


def step_blocklist(rows, domains):
    return [r for r in rows if not any(d in r['url'] for d in domains)]


# ---- step 2: robots CCBot filter -------------------------------------------------

def ccbot_blocked_from_text(text):
    """Line-for-line port of the parse loop in is_ccbot_blocked."""
    user_agent = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("User-agent:"):
            user_agent = line.split(":")[1].strip()
        elif user_agent == "CCBot" and line.startswith("Disallow:"):
            if line.split(":")[1].strip() == "/":
                return True
        elif user_agent == "CCBot" and line.startswith("Allow:"):
            if line.split(":")[1].strip() == "/":
                return False
    return False


def make_http_fetcher(user_agent=None, delay=1.0):
    """Real robots.txt fetcher: fetcher(robots_url) -> text, or None if not accessible.
    GET only on robots.txt, project user agent, at least `delay` s between requests to one host."""
    import requests
    last = {}

    def fetch(robots_url):
        host = urlparse(robots_url).netloc
        wait = last.get(host, 0) + delay - time.time()
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(robots_url, timeout=ROBOTS_TIMEOUT,
                             headers={'User-Agent': user_agent} if user_agent else None)
            last[host] = time.time()
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            last[host] = time.time()
            return None
    return fetch


class RobotsCache:
    """CCBot-blocked flag per scheme://netloc. Entries: {base: {"ts": float, "blocked": bool}}.
    ttl=None: entries never expire (frozen snapshot for reproducible reruns)."""

    def __init__(self, fetcher, path=None, ttl=ROBOTS_TTL, now=time.time):
        self.fetcher, self.path, self.ttl, self.now = fetcher, path, ttl, now
        self.data = {}
        self.n_fetched = 0
        if path and os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                self.data = json.load(f)

    def blocked(self, site_url):
        ent = self.data.get(site_url)
        if ent is None or (self.ttl is not None and self.now() - ent['ts'] > self.ttl):
            text = self.fetcher(site_url + '/robots.txt')
            ent = {'ts': self.now(), 'blocked': False if text is None else ccbot_blocked_from_text(text)}
            self.data[site_url] = ent
            self.n_fetched += 1
        return ent['blocked']

    def save(self):
        if self.path:
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=1, sort_keys=True)


def step_robots(rows, cache):
    blocked_sites = []
    kept = []
    for r in rows:
        s = site_of(r['url'])
        if cache.blocked(s):
            if s not in blocked_sites:
                blocked_sites.append(s)
        else:
            kept.append(r)
    return kept, blocked_sites


# ---- step 3: http/https + www merge ----------------------------------------------

def _merge_key(site_url):
    return (site_name(site_url), urlparse(site_url).netloc.replace('www.', ''))


def group_sites(rows):
    """Rows -> ordered {merge_key: {site_url: [rows]}}."""
    groups = {}
    for r in rows:
        s = site_of(r['url'])
        groups.setdefault(_merge_key(s), {}).setdefault(s, []).append(r)
    return groups


def step_merge(rows):
    """Returns (groups, n_removed). A group with 2+ sites is unioned by exact url
    (first row by fetch_idx wins). Single-site groups are untouched."""
    out = {}
    removed = 0
    for key, sites in group_sites(rows).items():
        if len(sites) == 1:
            out[key] = next(iter(sites.values()))
            continue
        seen, merged = set(), []
        for r in sorted((r for rs in sites.values() for r in rs), key=lambda r: r['fetch_idx']):
            if r['url'] in seen:
                removed += 1
                continue
            seen.add(r['url'])
            merged.append(r)
        out[key] = merged
    return out, removed


# ---- step 4: fragment removal ----------------------------------------------------

def strip_fragment(url):
    return urlunparse(urlparse(url)._replace(fragment=''))


def step_fragment(groups):
    """Per merge group, keep the first row (by fetch_idx) of each fragment-free url;
    rewrite url without fragment. Returns (rows sorted by fetch_idx, n_removed)."""
    out, removed = [], 0
    for rs in groups.values():
        seen = set()
        for r in sorted(rs, key=lambda r: r['fetch_idx']):
            u = strip_fragment(r['url'])
            if u in seen:
                removed += 1
                continue
            seen.add(u)
            out.append(dict(r, url=u))
    out.sort(key=lambda r: r['fetch_idx'])
    return out, removed


# ---- driver ----------------------------------------------------------------------

def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def run_postfilter(fetches, domains, cache):
    """Fetches: list of 9.2 records. Returns (output rows, report dict)."""
    rep = {'fetches_in': len(fetches)}
    rows = sorted((r for r in fetches if r.get('verified')), key=lambda r: r['fetch_idx'])
    rep['verified_in'] = len(rows)

    n = len(rows)
    rows = step_blocklist(rows, domains)
    rep['removed_blocklist'] = n - len(rows)

    n = len(rows)
    rows, blocked_sites = step_robots(rows, cache)
    rep['removed_robots_ccbot'] = n - len(rows)
    rep['robots_blocked_sites'] = blocked_sites
    rep['robots_requests'] = cache.n_fetched

    groups, rep['removed_http_www_merge'] = step_merge(rows)
    rows, rep['removed_fragment'] = step_fragment(groups)

    out = []
    for r in rows:
        un = normalize_url(r['url'])
        out.append({'fetch_idx': r['fetch_idx'], 'url': r['url'], 'final_url': r.get('final_url'),
                    'url_norm': un, 'text_sha1': r.get('text_sha1'),
                    'host': urlparse(un).hostname or ''})
    rep['verified_kept'] = len(out)
    top = max((r['fetch_idx'] for r in out), default=0)
    rep['unique_verified_final'] = (unique_verified_curve(out, top) or [0])[-1]
    return out, rep


def unique_verified_curve(rows, budget):
    """V(n) for n = 1..budget (design 9.1). rows: verified, filtered rows with fetch_idx,
    url_norm (computed if missing) and text_sha1. A row counts if its url_norm AND its text_sha1
    are both new relative to all earlier rows (fetch_idx order). A null text_sha1 never matches. Every row, counted or not,
    adds its url_norm and text_sha1 to the seen sets. Returns a list of length budget;
    V[n-1] is the count after n fetches."""
    delta = [0] * (budget + 1)
    seen_u, seen_h = set(), set()
    for r in sorted(rows, key=lambda r: r['fetch_idx']):
        un = r.get('url_norm') or normalize_url(r['url'])
        h = r.get('text_sha1')
        new = un not in seen_u and (h is None or h not in seen_h)
        seen_u.add(un)
        if h is not None:
            seen_h.add(h)
        if new and 1 <= r['fetch_idx'] <= budget:
            delta[r['fetch_idx']] += 1
    curve, total = [], 0
    for n in range(1, budget + 1):
        total += delta[n]
        curve.append(total)
    return curve


def postfilter_dir(run_dir, fetcher, blocklist=DEFAULT_BLOCKLIST, robots_cache=None, ttl=ROBOTS_TTL):
    cache = RobotsCache(fetcher, path=robots_cache, ttl=ttl)
    out, rep = run_postfilter(read_jsonl(os.path.join(run_dir, 'fetches.jsonl')),
                              load_blocklist(blocklist), cache)
    cache.save()
    with open(os.path.join(run_dir, 'verified_filtered.jsonl'), 'w', encoding='utf-8') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(run_dir, 'postfilter_report.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    return out, rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir')
    ap.add_argument('--robots-cache', help='JSON file: read before, written after. Entries then never expire unless --robots-ttl-hours is set.')
    ap.add_argument('--robots-ttl-hours', type=float, default=None)
    ap.add_argument('--blocklist', default=DEFAULT_BLOCKLIST)
    args = ap.parse_args(argv)
    import yaml
    with open(os.path.join(_ROOT, 'config', 'crawl.yaml')) as f:
        ua = yaml.safe_load(f).get('user_agent')
    if args.robots_ttl_hours is not None:
        ttl = args.robots_ttl_hours * 3600
    else:
        ttl = None if args.robots_cache else ROBOTS_TTL
    _, rep = postfilter_dir(args.run_dir, make_http_fetcher(ua), args.blocklist, args.robots_cache, ttl)
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    sys.exit(main())
