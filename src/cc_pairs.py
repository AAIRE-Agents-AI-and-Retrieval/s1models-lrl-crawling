"""Common Crawl link pairs for one host, refined route A (D4-cc-label-table-scale).

Per host H of language L (data-sources note section 4, design section 10):
  1. Query the CC columnar index for HTML-200 records of H (SURT range) with DuckDB.
  2. Step 1: sample up to S source pages (seeded), under a byte cap.
  3. Fetch the WARC records by HTTP byte range. Parse HTML, extract in-scope links (design 9.3).
  4. Step 2: look up the link targets in the index result of step 1. Fetch the targets that
     exist, until the per-host caps (records and bytes, both steps together) are reached.
  5. Run GlotLID v3 on the text of the source and target pages.
  6. Write one pair per link whose target has a label (confidence >= 0.7, design 10.2 step 3).
  7. Leakage (design 10.5): skip pairs with a source or target host in the excluded set.

Output per host: <out>/<lang>/<host>.pairs.jsonl and <host>.stats.json (the stats file is the
done marker; it is written last). Pair format: see the docstring of src/ablation.py.
No page text and no WARC data is stored.

Usage (run under scripts/watchdog.py):
  python -m src.cc_pairs --lang ike_Cans --hosts rcynu.ca
"""
import argparse
import json
import os
import random
import signal
import sys
import time
from urllib.parse import urlsplit

from src.linkctx import extract_links
from src.scope import in_scope
from src.urlnorm import normalize_url

BASE = "https://data.commoncrawl.org/"
UA = "LRLCrawlResearch/0.1 (contact: <your e-mail>)"
CRAWL = "CC-MAIN-2026-43"
from src.paths import DATA  # noqa  (env LRL_DATA)
FOOTERS = DATA + "/cc/e10/footers.parquet"
MODEL = DATA + "/models/model_v3.bin"
OUT = DATA + "/cc/e13"
# Crawler A runs: pilot labels in e8, the other panel labels in e16. Every dir is read for every label.
A_RUNS = [DATA + "/runs/e8/A", DATA + "/runs/e16/A"]
LID_MIN_CONF = 0.7
MIN_INTERVAL = 1.0
PARSE_TIMEOUT = 30

DEFAULTS = dict(sources=300, max_records=1000, max_bytes=50_000_000, step1_bytes=25_000_000,
                max_record_bytes=2_000_000, seed=13)


# ---------------------------------------------------------------- hosts and leakage
def host_of(url):
    h = (urlsplit(url).hostname or "").lower().strip(".")
    return h[4:] if h.startswith("www.") else h


def surt_host(host):
    return ",".join(reversed(host.split(".")))


def _as_list(x):
    return [x] if isinstance(x, str) else list(x)


def excluded_hosts(lang, seed_dir="data/seeds", a_runs=A_RUNS):
    """Seed hosts and crawl A hosts of language lang (design 10.5)."""
    hosts = set()
    p = os.path.join(seed_dir, lang + ".txt")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                hosts.add(host_of(line.strip()))
    for ar in _as_list(a_runs):
        f = os.path.join(ar, lang, "fetches.jsonl")
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                for k in ("url", "final_url"):
                    if r.get(k):
                        hosts.add(host_of(r[k]))
    hosts.discard("")
    return hosts


def is_excluded(host, excl):
    """Exact match or subdomain of an excluded host (conservative)."""
    host = host.lower()
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    return any(".".join(parts[i:]) in excl for i in range(len(parts)))


# ---------------------------------------------------------------- index
def index_files(host, footers=FOOTERS):
    """Parquet files whose url_surtkey span overlaps the host range (the Common Crawl host lists footers cache)."""
    import pyarrow.parquet as pq
    lo, hi = surt_host(host) + ")", surt_host(host) + ",~"
    t = pq.read_table(footers, columns=["file", "smin", "smax"]).to_pydict()
    return sorted({f for f, a, b in zip(t["file"], t["smin"], t["smax"]) if lo <= b and hi >= a})


def query_index(host, max_record_bytes, footers=FOOTERS, mem="1GB", threads=2):
    """HTML-200 records of host (and its subdomains). Returns list of dicts."""
    import duckdb
    con = duckdb.connect(config={"custom_user_agent": UA})
    con.execute(f"SET memory_limit='{mem}'; SET threads={threads}; SET http_retries=8; "
                "SET http_retry_wait_ms=2000")
    lo, hi = surt_host(host) + ")", surt_host(host) + ",~"
    rows = []
    for path in index_files(host, footers):
        q = ("select url, warc_filename, warc_record_offset, warc_record_length "
             f"from read_parquet('{BASE}{path}') where url_surtkey >= ? and url_surtkey < ? "
             "and fetch_status = 200 and content_mime_detected = 'text/html' "
             "and warc_record_length <= ?")
        for attempt in range(5):
            try:
                rows += con.execute(q, [lo, hi, max_record_bytes]).fetchall()
                break
            except Exception as e:  # noqa: BLE001
                print("query retry", path, str(e)[:120], file=sys.stderr)
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError("index query failed " + path)
    con.close()
    out, seen = [], set()
    for url, fn, off, ln in rows:
        n = normalize_url(url)
        if n in seen:
            continue
        seen.add(n)
        out.append(dict(url=url, norm=n, path=fn, offset=int(off), length=int(ln)))
    out.sort(key=lambda r: r["norm"])  # fixed order before seeded sampling
    return out


# ---------------------------------------------------------------- sampling and caps
def sample_sources(recs, n, byte_cap, seed):
    """Seeded random sample of up to n records. A record that would pass the byte cap is skipped."""
    order = list(recs)
    random.Random(seed).shuffle(order)
    out, tot = [], 0
    for r in order:
        if len(out) >= n:
            break
        if tot + r["length"] > byte_cap:
            continue
        out.append(r)
        tot += r["length"]
    return out


def plan_targets(links_by_src, idx_by_norm, done_norms, rec_budget, byte_budget, seed):
    """Step 2. Targets that exist in the index and are not fetched yet. Order: more incoming
    source pages first, ties by seeded shuffle. Stop at the record or byte budget.
    Returns (plan, number of candidate targets in the index)."""
    count = {}
    for src, links in links_by_src.items():
        for n in {normalize_url(l["dst_url"]) for l in links}:
            if n in idx_by_norm and n not in done_norms and n != src:
                count[n] = count.get(n, 0) + 1
    keys = sorted(count)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda k: -count[k])  # stable: shuffle order kept inside equal counts
    plan, tot = [], 0
    for k in keys:
        if len(plan) >= rec_budget:
            break
        r = idx_by_norm[k]
        if tot + r["length"] > byte_budget:
            continue
        plan.append(r)
        tot += r["length"]
    return plan, len(count)


def build_pairs(links_by_src, labels, src_hosts, lang, host, excl):
    """Labels: norm -> (label, conf), only pages with conf >= 0.7.
    One pair per (src, dst_norm); the first link wins. Self links are dropped."""
    pairs, seen = [], set()
    c = dict(links=0, target_labeled=0, removed_leak=0, self_links=0)
    for src_norm, links in links_by_src.items():
        s_lab, s_conf = labels.get(src_norm, (None, None))
        s_host = src_hosts[src_norm]
        for l in links:
            c["links"] += 1
            dn = normalize_url(l["dst_url"])
            if dn == src_norm:
                c["self_links"] += 1
                continue
            if dn not in labels or (src_norm, dn) in seen:
                continue
            seen.add((src_norm, dn))
            c["target_labeled"] += 1
            if is_excluded(s_host, excl) or is_excluded(host_of(l["dst_url"]), excl):
                c["removed_leak"] += 1
                continue
            lab, conf = labels[dn]
            pairs.append(dict(
                src_url=src_norm, dst_url=l["dst_url"], anchor=l["anchor"],
                ctx_left=l["ctx_left"], ctx_right=l["ctx_right"], attrs=l["attrs"],
                src_lid_label=s_lab, src_lid_conf=s_conf, label=lab, lid_conf=conf,
                host=host, crawl_lang=lang))
    return pairs, c


# ---------------------------------------------------------------- fetch and parse
class Fetcher:
    """Ranged GETs on data.commoncrawl.org. Min interval between requests. Counts requests."""

    def __init__(self, min_interval=MIN_INTERVAL):
        import requests
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.min_interval, self.last, self.requests, self.bytes = min_interval, 0.0, 0, 0

    def get(self, rec, retries=3):
        hdr = {"Range": "bytes=%d-%d" % (rec["offset"], rec["offset"] + rec["length"] - 1)}
        for i in range(retries):
            wait = self.min_interval - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self.requests += 1
            try:
                r = self.s.get(BASE + rec["path"], headers=hdr, timeout=60)
                if r.status_code == 206 or (r.status_code == 200 and len(r.content) == rec["length"]):
                    self.bytes += len(r.content)
                    return r.content
                r.raise_for_status()
            except Exception:
                if i == retries - 1:
                    raise
                time.sleep(2 * (i + 1))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def parse_record(data, want_links, timeout=PARSE_TIMEOUT):
    """WARC bytes -> (html, uri, links). Links are the in-scope links with context.
    Parsing runs under SIGALRM because the context code is slow on huge pages."""
    from src.cc_data import parse_warc_response
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        uri, html = parse_warc_response(data)
        if not html:
            return None, uri, []
        links = []
        if want_links:
            links = [l for l in extract_links(html, uri) if in_scope(l["dst_url"], [uri])]
        return html, uri, links
    finally:
        signal.alarm(0)


def html_text(html):
    import trafilatura
    return trafilatura.extract(html)


def lid_label(model, text, min_conf=LID_MIN_CONF):
    """(label, conf) if conf >= min_conf, else (None, None)."""
    if not text:
        return None, None
    from src.lid import predict
    lab, conf = predict(model, text)
    return (lab, conf) if lab and conf >= min_conf else (None, None)


# ---------------------------------------------------------------- one host
def process_host(host, lang, out_dir, excl, cfg=None, fetcher=None, model=None, index_fn=None,
                 text_fn=html_text, lid_fn=lid_label, subdir=None):
    cfg = {**DEFAULTS, **(cfg or {})}
    d = os.path.join(out_dir, subdir or lang)
    os.makedirs(d, exist_ok=True)
    pairs_p, stats_p = os.path.join(d, host + ".pairs.jsonl"), os.path.join(d, host + ".stats.json")
    if os.path.exists(stats_p):
        return json.load(open(stats_p))
    t0 = time.time()
    st = dict(host=host, lang=lang, crawl=CRAWL, status="ok", index_records=0, records=0, bytes=0,
              source_pages=0, links=0, targets_in_index=0, targets_fetched=0, fetch_errors=0,
              labeled_pages=0, pairs=0, positives=0, removed_leak=0, self_links=0,
              http_requests=0)
    if is_excluded(host, excl):
        st["status"] = "excluded_host"
    else:
        recs = (index_fn or query_index)(host, cfg["max_record_bytes"])
        st["index_records"] = len(recs)
        idx = {r["norm"]: r for r in recs}
        fetcher = fetcher or Fetcher()
        labels, links_by_src, src_hosts, done = {}, {}, {}, set()

        def fetch(rec, want_links):
            try:
                data = fetcher.get(rec)
                st["records"] += 1
                st["bytes"] += len(data)
                html, uri, links = parse_record(data, want_links)
            except Exception as e:  # noqa: BLE001
                st["fetch_errors"] += 1
                print("fetch error", rec["url"], repr(e)[:100], file=sys.stderr)
                return
            done.add(rec["norm"])
            if html:
                lab, conf = lid_fn(model, text_fn(html))
                if lab:
                    labels[rec["norm"]] = (lab, conf)
            if want_links:
                links_by_src[rec["norm"]] = links
                src_hosts[rec["norm"]] = host_of(rec["url"])

        step1 = sample_sources(recs, cfg["sources"], min(cfg["step1_bytes"], cfg["max_bytes"]),
                               cfg["seed"])
        step1 = step1[:cfg["max_records"]]
        for r in step1:
            fetch(r, True)
        st["source_pages"] = len(links_by_src)
        st["links"] = sum(len(v) for v in links_by_src.values())
        plan, n_in_idx = plan_targets(links_by_src, idx, done, cfg["max_records"] - st["records"],
                                      cfg["max_bytes"] - st["bytes"], cfg["seed"])
        st["targets_in_index"] = n_in_idx
        for r in plan:
            fetch(r, False)
        st["targets_fetched"] = sum(1 for r in plan if r["norm"] in done)
        st["labeled_pages"] = len(labels)
        pairs, c = build_pairs(links_by_src, labels, src_hosts, lang, host, excl)
        st.update(removed_leak=c["removed_leak"], self_links=c["self_links"], pairs=len(pairs),
                  positives=sum(p["label"] == lang for p in pairs),
                  http_requests=fetcher.requests)
        with open(pairs_p + ".tmp", "w") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        os.replace(pairs_p + ".tmp", pairs_p)
    st["wall_s"] = round(time.time() - t0, 1)
    with open(stats_p + ".tmp", "w") as f:
        json.dump(st, f)
    os.replace(stats_p + ".tmp", stats_p)
    return st


STOP_MARK = "_stopped.json"


def count_positives(d, with_hosts=False):
    """Sum of positives over the stats files of DIR. with_hosts: also the number of hosts with > 0."""
    n = k = 0
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.endswith(".stats.json"):
                p = json.load(open(os.path.join(d, f))).get("positives", 0)
                n += p
                k += p > 0
    return (n, k) if with_hosts else n


def run_hosts(hosts, lang, out, excl, cfg, model=None, stop_positives=None, process_fn=None,
              stop_min_hosts=None, **kw):
    """Process hosts in the given order. D10 stop rule: before a new host (no stats file), stop when the
    label has >= stop_positives positives; write DIR/_stopped.json. Hosts with a stats file are always read.
    stop_min_hosts (D17 C): stop only when also >= stop_min_hosts hosts have positives.
    Default None keeps the D10 rule."""
    process_fn = process_fn or process_host
    d = os.path.join(out, lang)
    for h in hosts:
        h = h.strip().lower()
        if stop_positives is not None and not os.path.exists(os.path.join(d, h + ".stats.json")):
            n, k = count_positives(d, with_hosts=True)
            if n >= stop_positives and (stop_min_hosts is None or k >= stop_min_hosts):
                os.makedirs(d, exist_ok=True)
                json.dump(dict(rule="D10" if stop_min_hosts is None else "D17C",
                               stop_positives=stop_positives, stop_min_hosts=stop_min_hosts,
                               positives=n, hosts_with_positives=k,
                               next_host=h), open(os.path.join(d, STOP_MARK), "w"))
                print(f"stop {lang}: {n} positives >= {stop_positives}, {k} hosts with positives", flush=True)
                return n
        st = process_fn(h, lang, out, excl, cfg, model=model, **kw)
        print(json.dumps(st), flush=True)
    return count_positives(d)


# ---------------------------------------------------------------- "other" sample (design 10.2 step 7)
OTHER_LANG = "other"
OTHER_DIR = "_other"


def all_excluded_hosts(seed_dir="data/seeds", a_runs=A_RUNS,
                       host_list_dirs=(DATA + "/cc/e10", DATA + "/cc/e24/hosts")):
    """Union over all panel labels: seed hosts, crawl A hosts, GlotCC host lists."""
    import glob
    excl = set()
    for p in glob.glob(os.path.join(seed_dir, "*.txt")):
        excl |= excluded_hosts(os.path.basename(p)[:-4], seed_dir, a_runs)
    for ar in _as_list(a_runs):
        if os.path.isdir(ar):
            for lang in os.listdir(ar):
                excl |= excluded_hosts(lang, seed_dir, a_runs)
    for p in [q for d in _as_list(host_list_dirs) for q in glob.glob(os.path.join(d, "hosts_*.tsv"))]:
        with open(p) as f:
            next(f, None)
            for line in f:
                h = line.split("\t")[0].strip().lower()
                if h:
                    excl.add(h[4:] if h.startswith("www.") else h)
    excl.discard("")
    return excl


def row_group_order(footers, seed):
    """All index row groups (file, rg, smin, smax, read_bytes) in seeded random order."""
    import pyarrow.parquet as pq
    t = pq.read_table(footers, columns=["file", "rg", "smin", "smax", "read_bytes"]).to_pylist()
    t.sort(key=lambda r: (r["file"], r["rg"]))
    random.Random(seed).shuffle(t)
    return t


def query_row_group_hosts(rg, con=None):
    """Distinct host names with HTML-200 records inside one row group (SURT span of the group)."""
    import duckdb
    own = con is None
    if own:
        con = duckdb.connect(config={"custom_user_agent": UA})
        con.execute("SET memory_limit='1GB'; SET threads=2; SET http_retries=8; "
                    "SET http_retry_wait_ms=2000")
    q = (f"select distinct url_host_name from read_parquet('{BASE}{rg['file']}') "
         "where url_surtkey >= ? and url_surtkey <= ? and fetch_status = 200 "
         "and content_mime_detected = 'text/html'")
    try:
        for attempt in range(5):
            try:
                return [r[0] for r in con.execute(q, [rg["smin"], rg["smax"]]).fetchall()]
            except Exception as e:  # noqa: BLE001
                print("rg query retry", str(e)[:120], file=sys.stderr)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError("row group query failed")
    finally:
        if own:
            con.close()


def other_hosts(excl, seed, footers=FOOTERS, groups_per_batch=2, rg_fn=None, order_fn=None,
                stats=None):
    """Generator of random hosts (not excluded). Seeded. Reads row groups in random order,
    groups_per_batch at a time. Within a batch the distinct hosts are shuffled (each host has the
    same chance, whatever its record count). stats: dict, counts row groups and bytes read."""
    order = (order_fn or row_group_order)(footers, seed)
    rg_fn = rg_fn or query_row_group_hosts
    rng, seen = random.Random(seed + 1), set()
    stats = stats if stats is not None else {}
    stats.setdefault("row_groups", 0)
    stats.setdefault("est_index_bytes", 0)
    for i in range(0, len(order), groups_per_batch):
        batch = set()
        for rg in order[i:i + groups_per_batch]:
            stats["row_groups"] += 1
            stats["est_index_bytes"] += int(rg.get("read_bytes") or 0)
            for h in rg_fn(rg):
                h = (h or "").lower().strip(".")
                h = h[4:] if h.startswith("www.") else h
                if "." in h and h not in seen and not is_excluded(h, excl):
                    batch.add(h)
        seen |= batch
        hs = sorted(batch)
        rng.shuffle(hs)
        yield from hs


def count_pairs(d):
    n = 0
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.endswith(".stats.json"):
                n += json.load(open(os.path.join(d, f))).get("pairs", 0)
    return n


def run_other(out, target, excl, cfg, seed, model=None, host_iter=None, max_hosts=None, **kw):
    """Process random hosts until the labeled pair count reaches target, the host list ends, or
    max_hosts new hosts are done. Resumable: hosts with a stats file are skipped (their pairs count)."""
    d = os.path.join(out, OTHER_DIR)
    total = count_pairs(d)
    done_new, hosts_done = 0, []
    it = host_iter if host_iter is not None else other_hosts(excl, seed)
    for h in it:
        if total >= target or (max_hosts is not None and done_new >= max_hosts):
            break
        if os.path.exists(os.path.join(d, h + ".stats.json")):
            continue
        st = process_host(h, OTHER_LANG, out, excl, cfg, model=model, subdir=OTHER_DIR, **kw)
        total += st["pairs"]
        done_new += 1
        hosts_done.append(h)
        print(json.dumps(st), "total_pairs", total, flush=True)
    return total, hosts_done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", help="for example ike_Cans (not with --other-target)")
    ap.add_argument("--hosts", help="comma-separated hosts")
    ap.add_argument("--other-target", type=int, help="'other' sample: stop at N labeled pairs")
    ap.add_argument("--other-max-hosts", type=int, help="'other' sample: stop after N new hosts")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sources", type=int, default=DEFAULTS["sources"])
    ap.add_argument("--max-records", type=int, default=DEFAULTS["max_records"])
    ap.add_argument("--max-bytes", type=int, default=DEFAULTS["max_bytes"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--stop-positives", type=int, help="D10: stop a label at N positives (hosts in given order)")
    ap.add_argument("--stop-min-hosts", type=int,
                    help="the host split (D17 C): with --stop-positives, stop only when also >= N hosts have positives")
    ap.add_argument("--exclude-hosts-file", help="extra excluded hosts, one per line (test-bed sites)")
    a = ap.parse_args(argv)
    from src.lid import load_model
    if a.other_target is not None:
        cfg = dict(sources=a.sources, max_records=a.max_records, max_bytes=a.max_bytes, seed=a.seed)
        excl = all_excluded_hosts()
        print("excluded hosts:", len(excl), flush=True)
        model = load_model(MODEL)
        ist = {}
        total, hs = run_other(a.out, a.other_target, excl, cfg, a.seed, model=model,
                              host_iter=other_hosts(excl, a.seed, stats=ist),
                              max_hosts=a.other_max_hosts)
        print("other pairs total", total, "new hosts", len(hs), "index", json.dumps(ist), flush=True)
        return
    if not a.lang or not a.hosts:
        ap.error("--lang and --hosts are required without --other-target")
    model = load_model(MODEL)
    excl = excluded_hosts(a.lang)
    if a.exclude_hosts_file:
        excl |= {l.strip().lower() for l in open(a.exclude_hosts_file) if l.strip()}
    print("excluded hosts:", len(excl), flush=True)
    cfg = dict(sources=a.sources, max_records=a.max_records, max_bytes=a.max_bytes, seed=a.seed)
    run_hosts(a.hosts.split(","), a.lang, a.out, excl, cfg, model=model, stop_positives=a.stop_positives,
              stop_min_hosts=a.stop_min_hosts)


if __name__ == "__main__":
    main()
