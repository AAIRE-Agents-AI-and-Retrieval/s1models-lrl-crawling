"""Read-only scan of test-bed stores on one host (no fetch, no write to a store).

Per label it gives:
- onehop_netlocs: the netlocs of the stored one-hop rows (for the dev/test one-hop overlap);
- onehop_selected / onehop_missing: the one-hop URLs that the build selected (same rule as `build_store.py onehop
  --repair`: candidates in discovery order, at most PER_HOST per netloc, without the norms of the site rows) and
  that the store does not have (this includes URLs that robots.txt blocks: they get no row);
- onehop_lost / onehop_lost_netlocs: the missing URLs on a netloc with an "onehop error" line in the log. This is
  the one-hop loss of a store built before the fd fix (4a27a11).
- onehop_error_lines: lines "onehop error <netloc> ..." in the given one-hop log(s) whose netloc is a selected
  netloc of the label.

    python scripts/dev_split_scan.py --store-dir ~/lrl-crawl-data/e44/store --log ~/lrl-crawl-data/e44/logs/onehop.log \
        --lang bre_Latn --lang ike_Cans --out scan_batch1.json
"""
import argparse
import gzip
import json
import os
import re
import sqlite3
from urllib.parse import urlsplit

PER_HOST = 25
ERR = re.compile(r"^onehop error (\S+) ")


def netloc(url):
    return urlsplit(url).netloc.lower()


def selection(candidates, stored_norms, per_host=PER_HOST):
    """Selected URLs in order: [(url, netloc)]. Same rule as build_store.run_onehop."""
    per_net, out = {}, []
    for c in candidates:
        if c["norm"] in stored_norms:
            continue
        net = netloc(c["url"])
        if per_net.get(net, 0) >= per_host:
            continue
        per_net[net] = per_net.get(net, 0) + 1
        out.append((c["url"], net))
    return out


def losses(selected, known_urls, err_nets=()):
    """Onehop_missing counts all selected URLs without a row; this includes URLs that robots.txt blocks (they get
    no row by design). onehop_lost counts only the missing URLs on a netloc with an error line in the log (the
    fd-leak loss)."""
    miss = [(u, n) for u, n in selected if u not in known_urls]
    lost = [(u, n) for u, n in miss if n in err_nets]
    return {"onehop_selected": len(selected), "onehop_missing": len(miss),
            "onehop_missing_netlocs": len({n for _, n in miss}),
            "onehop_lost": len(lost), "onehop_lost_netlocs": len({n for _, n in lost})}


def error_netlocs(lines):
    out = {}
    for line in lines:
        m = ERR.match(line)
        if m:
            out[m.group(1).lower()] = out.get(m.group(1).lower(), 0) + 1
    return out


def read_candidates(store_dir, lang):
    p = os.path.join(store_dir, lang + ".onehop.jsonl")
    f = open(p) if os.path.exists(p) else gzip.open(p + ".gz", "rt")
    with f:
        for line in f:
            yield json.loads(line)


def scan(store_dir, lang, errs):
    con = sqlite3.connect("file:%s?mode=ro" % os.path.join(store_dir, lang + ".sqlite"), uri=True)
    site_norms = {r[0] for r in con.execute("SELECT norm FROM pages WHERE kind != 'onehop'")}
    known = {r[0] for r in con.execute("SELECT url FROM pages")}
    nets = sorted({netloc(r[0]) for r in con.execute("SELECT url FROM pages WHERE kind = 'onehop'")})
    con.close()
    sel = selection(read_candidates(store_dir, lang), site_norms)
    out = losses(sel, known, set(errs))
    sel_nets = {n for _, n in sel}
    out["onehop_error_lines"] = sum(v for n, v in errs.items() if n in sel_nets)
    out["onehop_netlocs"] = nets
    return out


def job_times(logs_dir, lang):
    """Start and end (UTC ISO) of the site, label and replay jobs of a label, from the job logs of the controller."""
    out = {}
    for stage in ("site", "label", "replay"):
        p = os.path.join(logs_dir, "%s_%s.log" % (stage, lang))
        if not os.path.exists(p):
            continue
        for line in open(p, errors="replace"):
            w = line.split()
            if len(w) >= 3 and w[2] == "%s_%s" % (stage, lang) and w[1] in ("start", "end"):
                out["%s_%s" % (stage, w[1])] = w[0]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--lang", action="append", required=True)
    ap.add_argument("--log", action="append", default=[])
    ap.add_argument("--jobs-logs", help="logs dir of the controller jobs (adds start and end times)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sd = os.path.expanduser(a.store_dir)
    errs = {}
    for p in a.log:
        for n, v in error_netlocs(open(os.path.expanduser(p), errors="replace")).items():
            errs[n] = errs.get(n, 0) + v
    res = {"store_dir": sd, "error_lines_total": sum(errs.values()), "labels": {}}
    for l in a.lang:
        res["labels"][l] = scan(sd, l, errs)
        v = res["labels"][l]
        if a.jobs_logs:
            v["jobs"] = job_times(os.path.expanduser(a.jobs_logs), l)
        print(l, v["onehop_selected"], v["onehop_missing"], v["onehop_lost"], v["onehop_lost_netlocs"], v["onehop_error_lines"],
              len(v["onehop_netlocs"]), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
