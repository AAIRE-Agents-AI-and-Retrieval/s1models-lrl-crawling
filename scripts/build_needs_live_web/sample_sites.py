"""The budget pilot step 1: stratified random sample of GlotCC hosts per label (design 5.1).

python scripts/build_needs_live_web/sample_sites.py --lang bre_Latn --lang ike_Cans --lang chv_Cyrl --per-bin 8 --out data/dev_split/batch1

Host = lower-case netloc of the GlotCC URL (src.seeds.host_of), after the blocklist (design 5.1 step 1).
Size = number of distinct GlotCC URLs on the host. Bins: [1,10), [10,100), [100,inf).
Per bin: take min(per_bin, hosts in bin) hosts, random.Random(seed) on the sorted host list.
Seeds per host: up to 3 GlotCC URLs (design 5.1 step 4: dedupe, sort, shuffle seed 42).
No fetch check here: the store labels each seed (design 5.1 step 4).

--host-split DIR (data/host_split). For a test label with data (config/panel60.tsv data_group = with),
keep only the GlotCC URLs whose site (src.host_split.site of the hostname) is a test-bed site of DIR/<label>.tsv
(design 5.1 step 1, 8.3). Other labels do not change.
"""
import argparse
import json
import math
import os
import random
import sys
import csv
from collections import Counter
from urllib.parse import urlsplit

sys.path.insert(0, next(p for p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
     if os.path.isdir(os.path.join(p, "src"))))  # repo root; the release: also from scripts/<subdir>/
from src.seeds import (BLOCKLIST_PATH, GLOTCC_DIR, cap_per_host, drop_blocked, host_of,  # noqa
                       load_blocklist, read_glotcc_urls, shuffle)

from src.host_split import read_split, site  # noqa

BINS = [(1, 10), (10, 100), (100, None)]
BIN_NAMES = ["1-9", "10-99", "100+"]


def bin_of(n):
    for i, (lo, hi) in enumerate(BINS):
        if n >= lo and (hi is None or n < hi):
            return i
    raise ValueError(n)


def sample_hosts(sizes, per_bin, seed):
    """Sizes: {host: n}. Returns {bin index: [hosts]}; each list in sample order."""
    out = {}
    for i in range(len(BINS)):
        hosts = sorted(h for h, n in sizes.items() if bin_of(n) == i)
        rnd = random.Random("%d-%d" % (seed, i))
        rnd.shuffle(hosts)
        out[i] = hosts[:per_bin]
    return out


def with_data_labels(panel_path):
    return {r["label"] for r in csv.DictReader(open(panel_path), delimiter="\t") if r.get("data_group") == "with"}


def keep_test_bed(urls, test_sites):
    """Design 8.3: only URLs on test-bed sites."""
    return [u for u in urls if site(urlsplit(u).hostname or "") in test_sites]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", action="append", required=True)
    ap.add_argument("--per-bin", type=int, default=8)
    ap.add_argument("--seed", type=int, default=34)
    ap.add_argument("--seeds-per-host", type=int, default=3)
    ap.add_argument("--glotcc", default=GLOTCC_DIR)
    ap.add_argument("--out", default="data/dev_split/batch1")
    ap.add_argument("--host-split", default=None, help="the test bed: dir of the host split split files; filter labels with data")
    ap.add_argument("--panel", default="config/panel60.tsv")
    a = ap.parse_args(argv)
    with_data = with_data_labels(a.panel) if a.host_split else set()
    blocklist = load_blocklist(BLOCKLIST_PATH)
    os.makedirs(os.path.join(a.out, "seeds"), exist_ok=True)
    report = {"per_bin": a.per_bin, "seed": a.seed, "bins": BIN_NAMES, "labels": {}}
    for lang in a.lang:
        urls = drop_blocked(read_glotcc_urls(lang, a.glotcc), blocklist)
        split_info = None
        if lang in with_data:
            test_sites, train_sites = read_split(os.path.join(a.host_split, lang + ".tsv"))
            n0 = len(set(urls))
            urls = keep_test_bed(urls, test_sites)
            split_info = {"test_sites": len(test_sites), "train_sites": len(train_sites),
                          "glotcc_urls_before": n0, "glotcc_urls_test_bed": len(set(urls))}
        sizes = Counter(host_of(u) for u in set(urls))
        dist = Counter(bin_of(n) for n in sizes.values())
        picked = sample_hosts(sizes, a.per_bin, a.seed)
        shuffled = shuffle(urls)
        hosts = [h for i in sorted(picked) for h in picked[i]]
        hs = set(hosts)
        seeds = cap_per_host([u for u in shuffled if host_of(u) in hs], a.seeds_per_host)
        with open(os.path.join(a.out, "seeds", lang + ".txt"), "w") as f:
            f.write("".join(u + "\n" for u in seeds))
        report["labels"][lang] = {
            "glotcc_urls": len(set(urls)), "hosts": len(sizes),
            "hosts_per_bin": [dist.get(i, 0) for i in range(len(BINS))],
            "glotcc_urls_per_bin": [sum(n for n in sizes.values() if bin_of(n) == i) for i in range(len(BINS))],
            "max_host_size": max(sizes.values()) if sizes else 0,
            "median_host_size": sorted(sizes.values())[len(sizes) // 2] if sizes else 0,
            "sampled": [{"host": h, "bin": BIN_NAMES[i], "glotcc_urls": sizes[h]}
                        for i in sorted(picked) for h in picked[i]],
            "n_seeds": len(seeds),
            "host_split": split_info,
        }
        r = report["labels"][lang]
        print(lang, "hosts", r["hosts"], "per bin", r["hosts_per_bin"], "sampled", len(hosts),
              "seeds", len(seeds), flush=True)
    with open(os.path.join(a.out, "sample.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
