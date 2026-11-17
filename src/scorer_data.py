"""Scorer-retrain: training data for the final link scorer (design 10.2-10.6, 11.5).

Pure helpers (tested in tests/test_scorer_data.py):
  - pair_files: the CC pair files of one label (the first pair or the Common Crawl pairs layout: <root>/<label>/<host>.pairs.jsonl).
  - is_positive: target label = crawl language and lid_conf >= 0.7.
  - split_groups: labels with >= MIN_POS positives are "cc" labels, the others "fallback" labels.
  - leak_hosts: seed hosts + crawl A hosts of all labels (design 10.5).
  - leaky: True if the source or the target host of a pair is in the leak set (subdomains too).
  - scorer_map: label -> model entry for the study orchestrator (not shipped).
"""
import glob
import json
import os

from src.cc_pairs import excluded_hosts, host_of, is_excluded

MIN_POS = 500  # design 10.3 step 7 and 10.6
CONF_MIN = 0.7


def pair_files(root, label):
    return sorted(glob.glob(os.path.join(root, label, "*.pairs.jsonl")))


def iter_pairs(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def is_positive(rec, lang=None, conf_min=CONF_MIN):
    lang = lang or rec.get("crawl_lang")
    return rec.get("label") == lang and (rec.get("lid_conf") or 0) >= conf_min


def split_groups(pos_counts, min_pos=MIN_POS):
    """Pos_counts: {label: positives}. Returns (cc labels, fallback labels), both sorted."""
    cc = sorted(l for l, n in pos_counts.items() if n >= min_pos)
    fb = sorted(l for l, n in pos_counts.items() if n < min_pos)
    return cc, fb


def leak_hosts(labels, seed_dir, a_runs):
    """Union of seed hosts and crawl A hosts (url and final_url of all fetches) of all labels."""
    excl = set()
    for l in labels:
        excl |= excluded_hosts(l, seed_dir, a_runs)
    return excl


def leaky(rec, excl):
    return is_excluded(host_of(rec.get("src_url") or ""), excl) or \
        is_excluded(host_of(rec.get("dst_url") or rec.get("url") or ""), excl)


def scorer_map(cc, fallback, multi_path, target_path_fn, fset=2):
    """CC labels -> multiclass model; fallback labels -> their own target/other model."""
    m = {l: {"model": multi_path, "mode": "multiclass", "fset": fset} for l in cc}
    m.update({l: {"model": target_path_fn(l), "mode": "target", "fset": fset} for l in fallback})
    return dict(sorted(m.items()))
