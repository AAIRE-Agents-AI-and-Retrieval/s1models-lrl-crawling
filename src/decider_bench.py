"""The Decider runs benchmark client for the local pplx-decider server (src/decider_server.py). Used by slurm/bench_decider.sh.

Reads the link records of one replay run (<run dir>/links.jsonl), makes the OPENDM items (JEV question, state v2,
the same as src.opendm_scorer), and sends the first --n distinct links to the server once per batch size (requests
of b items, one after the other). Prints one JSON object:
  per batch size: judgments/s (wall), seconds, max |p - p(batch 1)| (batch-composition effect);
  tie share (1 - distinct p / n), share of p at 0 or 1, max |p - sigmoid(margin)|, max |p - sigmoid(margin / T)|,
  max |p - p(run cache)| when --cache is given, and the server stats (load seconds, peak GPU memory).
No network except the server URL (127.0.0.1).
"""
import argparse
import csv
import json
import os
import time

import requests

from src.decider_server import sigmoid
from src.jev_scorer import SCRIPT_NAMES, Cache, cache_key, link_state
from src.opendm_scorer import PPLX_MODEL, item

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_items(links_path, label, n):
    rows = {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")}
    names = {l: r["name"] for l, r in rows.items()}
    name, script = rows[label]["name"], SCRIPT_NAMES[rows[label]["script"]]
    its, keys, seen = [], [], set()
    for line in open(links_path):
        st = link_state(json.loads(line), 2, names)
        k = cache_key(label, st, 2)
        if k in seen:
            continue
        seen.add(k)
        its.append(item(name, script, st))
        keys.append(k)
        if len(its) >= n:
            break
    return its, keys


def run_batches(session, url, its, b, model=PPLX_MODEL, timeout=600):
    p, m = [], []
    t0 = time.time()
    for s in range(0, len(its), b):
        r = session.post(url, json={"model": model, "items": its[s:s + b]}, timeout=timeout)
        r.raise_for_status()
        d = r.json()
        p += d["p_true"]
        m += d.get("margin") or [None] * len(d["p_true"])
    return p, m, time.time() - t0


def summary(its, keys, res, temperature, cache=None, stats=None):
    out = {"n": len(its), "batches": {}}
    b1 = min(res)
    base = res[b1][0]
    for b in sorted(res):
        p, _, sec = res[b]
        out["batches"][str(b)] = {"seconds": round(sec, 2), "judgments_per_second": round(len(p) / sec, 2) if sec
                                  else None, "max_abs_dp_vs_batch_%d" % b1: max(abs(x - y) for x, y in zip(p, base))}
    bmax = max(res)
    p, m, _ = res[bmax]
    out["tie_share"] = round(1 - len(set(p)) / len(p), 4)
    out["share_p_0_or_1"] = round(sum(x in (0.0, 1.0) for x in p) / len(p), 4)
    pm = [(x, y) for x, y in zip(p, m) if y is not None]
    out["margin_known"] = len(pm)
    out["max_abs_p_minus_sigmoid_margin"] = max((abs(x - sigmoid(y)) for x, y in pm), default=None)
    out["max_abs_p_minus_sigmoid_margin_over_T"] = max((abs(x - sigmoid(y / temperature)) for x, y in pm),
                                                       default=None) if temperature else None
    out["distinct_p"] = len(set(p))
    out["distinct_p_margin"] = len(set(pm)) if pm else None  # > distinct_p: the margin breaks p ties
    if cache is not None:
        c = [(cache.get(k), x) for k, x in zip(keys, p) if cache.get(k) is not None]
        out["n_in_run_cache"] = len(c)
        out["max_abs_dp_vs_run_cache"] = max((abs(a - b) for a, b in c), default=None)
    out["temperature"] = temperature
    if stats:
        out["server"] = {k: stats.get(k) for k in ("load_seconds", "peak_gpu_bytes", "manifest_sha256", "fast",
                                                   "max_batch", "max_chars", "margin", "host", "fake",
                                                   "judgments_per_second_busy")}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True, help="server URL, e.g. http://127.0.0.1:8765/")
    ap.add_argument("--links", required=True, help="links.jsonl of one replay run")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=1024, help="distinct links to send")
    ap.add_argument("--batches", default="1,16,64,256", help="batch sizes (items per request)")
    ap.add_argument("--cache", default=None, help="OPENDM cache of the run (compare p)")
    ap.add_argument("--out", default=None, help="write the JSON here too")
    a = ap.parse_args(argv)
    s = requests.Session()
    s.trust_env = False
    url = a.url if a.url.endswith("/") else a.url + "/"
    health = s.get(url + "health", timeout=30).json()
    its, keys = load_items(a.links, a.label, a.n)
    if not its:
        raise SystemExit("no links in %s" % a.links)
    res = {}
    for b in sorted({int(x) for x in a.batches.split(",")}):
        res[b] = run_batches(s, url, its, b, model=health["model"])
        print("batch %d: %d judgments in %.1f s" % (b, len(its), res[b][2]), flush=True)
    stats = s.get(url + "stats", timeout=30).json()
    out = summary(its, keys, res, health.get("temperature"), Cache(a.cache) if a.cache else None, stats)
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
