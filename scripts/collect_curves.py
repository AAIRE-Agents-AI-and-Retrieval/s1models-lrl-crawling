"""Collect compact V curves of the main runs (read-only, stdout only).

This script runs ON each run host. It reads only <run dir>/curve.json of the main runs (all arms,
all labels that exist). It writes nothing on the host and prints no page text. Stdlib only. Use `nice`:

  ssh <host> 'nice -n 19 python3 - ~/lrl-crawl-data/e39/runs' < scripts/collect_curves.py > $TMP/<host>.out
  (once per run host), then
  python scripts/figure_data.py merge-curves $TMP/*.out

the Decider runs Decider on the cluster (light command on the login node; <run dir> = the OPENDM run dir, see collect_decider_harvest.py):
  python3 - /shared/<user>/lrl-data/e73/runs OPENDM <run dir> < scripts/collect_curves.py > $TMP/decider.out
Output: one TSV line per run: label, arm, curve length (budget B), then V at 0, 5, ..., 100 % of the budget
(V at share s = curve[round(s/100 * B) - 1]; V at 0 % is 0).
"""
import json
import os
import sys

ARMS = {"B": "B", "ORACLE": "ORACLE-CN", "ZS": "ZS-CN", "ZSL": "ZSL-CN", "JEV": "JEV-CN", "PL": "PL-CN"}
TAIL = "_seed_cg_s0.1_w1_r1"
SHARES = list(range(0, 101, 5))


def points(curve):
    n = len(curve)
    return [0 if s == 0 or n == 0 else curve[max(1, int(round(s / 100.0 * n))) - 1] for s in SHARES]


def main(runs, only=None):
    """Only = (arm, full run dir name), e.g. ("OPENDM", "OPENDM-CN_seed_cg_s0.1_w1_<tag>") for the Decider runs cluster runs."""
    arms = {only[0]: only[1]} if only else {a: sub + TAIL for a, sub in ARMS.items()}
    print("\t".join(["label", "arm", "budget"] + ["s%d" % s for s in SHARES]))
    for arm, sub in arms.items():
        base = os.path.join(runs, sub)
        if not os.path.isdir(base):
            continue
        for label in sorted(os.listdir(base)):
            p = os.path.join(base, label, "curve.json")
            if not os.path.isfile(p):
                continue
            curve = json.load(open(p))
            print("\t".join([label, arm, str(len(curve))] + [str(v) for v in points(curve)]), flush=True)


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]), tuple(sys.argv[2:4]) if len(sys.argv) > 3 else None)
