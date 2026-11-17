"""Collect the Perplexity Decider runs (read-only, stdout only, stdlib only).

Runs on the cluster login node as a light command (it reads at most 40 small summary.json files):

  python3 - /shared/<user>/lrl-data/e73/runs [<run dir>] < scripts/collect_decider_harvest.py > results/decider_harvest.tsv

Output: one TSV row per label with a summary.json in <runs>/<run dir>/<label>/:
label, arm (OPENDM), status (done), V (= V_final, harvest after the post-filters), budget, fetches,
links_asked, cache_hits, judgments (unique model calls), api_seconds (wall time of the model calls on one H200),
run_seconds. scripts/paper_figures.py reads columns label, arm, status, V.
<run dir> = OPENDM-CN_seed_cg_s0.1_w1_<tag>: the second argument, else env LRL_E73_RUN, else the default RUN below
(tag "cluster"; the study run dir has the tag of the cluster, the release: not in the code).
"""
import json
import os
import sys

RUN = os.environ.get("LRL_E73_RUN") or "OPENDM-CN_seed_cg_s0.1_w1_cluster"
COLS = ["label", "arm", "status", "V", "budget", "fetches", "links_asked", "cache_hits", "judgments",
        "api_seconds", "run_seconds"]


def main(runs, run=None):
    base = os.path.join(runs, run or RUN)
    print("\t".join(COLS))
    for label in sorted(os.listdir(base)):
        p = os.path.join(base, label, "summary.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        o = d.get("opendm") or {}
        row = [label, "OPENDM", "done", d["V_final"], d["budget"], d["fetches"], o.get("links_asked"),
               o.get("cache_hits"), o.get("judgments"), o.get("api_seconds"), d.get("seconds")]
        print("\t".join(str(x) for x in row))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
