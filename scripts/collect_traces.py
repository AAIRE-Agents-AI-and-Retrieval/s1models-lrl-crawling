"""Collect small per-run fetch traces of the main runs for the PL labels (read-only, stdout only).

This script runs ON each run host. It reads only <run dir>/fetches.jsonl and curve.json of the
the main runs of the 10 PL labels (all arms that exist) and the PL model metadata (pl_models/pl_<L>_F2.bin.json).
It writes nothing on the host. It prints one TSV (traces) and, after a line "#PLMETA", one JSON line per PL
model. Stdlib only. Use `nice`:

  ssh <host> 'nice -n 19 python3 - ~/lrl-crawl-data/e39/runs' < scripts/collect_traces.py > /tmp/<host>.out
  (once per run host), then
  python scripts/trained_scorer_weakness.py merge-traces /tmp/*.out

The merge step writes results/fetch_traces.tsv and results/trained_scorer_models.json (committed cache).
"""
import collections
import json
import os
import sys
from urllib.parse import urlsplit

LABELS = ["ast_Latn", "bew_Latn", "ceb_Latn", "cos_Latn", "dsb_Latn", "hsb_Latn", "lld_Latn", "ltg_Latn",
          "pfl_Latn", "rmn_Latn"]
ARMS = {"B": "B", "ORACLE": "ORACLE-CN", "ZS": "ZS-CN", "ZSL": "ZSL-CN", "JEV": "JEV-CN", "PL": "PL-CN"}
TAIL = "_seed_cg_s0.1_w1_r1"
FRACS = (0.1, 0.25, 0.5, 1.0)
COLS = ["label", "arm", "fetches", "verified_raw", "pages_text", "lid_L_share", "top_other_lid",
        "top_other_lid_share", "n_hosts", "top_host", "top_host_fetches", "top_host_share", "top_host_verified",
        "hosts_with_verified", "share_on_hosts_without_verified", "n_scored", "score_auc_verified",
        "median_score_verified", "median_score_not_verified", "median_score_top_host"] + ["V_at_%g" % f for f in FRACS]


def auc(pos, neg):
    """Mann-Whitney AUC of base scores: P(score of a verified fetch > score of a not verified fetch)."""
    if not pos or not neg:
        return ""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        rank_sum += r * sum(1 for k in range(i, j + 1) if allv[k][1])
        i = j + 1
    return round((rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)), 4)


def median(x):
    if not x:
        return ""
    x = sorted(x)
    m = len(x) // 2
    return round(x[m] if len(x) % 2 else (x[m - 1] + x[m]) / 2.0, 5)


def host(u):
    try:
        h = (urlsplit(u or "").hostname or "").lower()
    except ValueError:
        return ""
    return h[4:] if h.startswith("www.") else h


def one(d, label, arm):
    p = os.path.join(d, "fetches.jsonl")
    if not os.path.exists(p):
        return None
    n = ver = text = 0
    lid = collections.Counter()
    hf, hv = collections.Counter(), collections.Counter()
    sp, sn, sh = [], [], collections.defaultdict(list)
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            h = host(r.get("final_url") or r.get("url"))
            hf[h] += 1
            if r.get("verified"):
                ver += 1
                hv[h] += 1
            bs = r.get("base_score")
            if bs is not None and r.get("phase") == "loop":
                (sp if r.get("verified") else sn).append(bs)
                sh[h].append(bs)
            if r.get("lid_label") and (r.get("lid_conf") or 0) >= 0.7:
                text += 1
                lid[r["lid_label"]] += 1
    others = [(k, v) for k, v in lid.most_common() if k != label]
    th, tf = hf.most_common(1)[0] if hf else ("", 0)
    dead = sum(v for k, v in hf.items() if hv[k] == 0)
    row = dict(label=label, arm=arm, fetches=n, verified_raw=ver, pages_text=text,
               lid_L_share=round(lid[label] / text, 4) if text else "",
               top_other_lid=others[0][0] if others else "",
               top_other_lid_share=round(others[0][1] / text, 4) if others and text else "",
               n_hosts=len(hf), top_host=th, top_host_fetches=tf, top_host_share=round(tf / n, 4) if n else "",
               top_host_verified=hv[th], hosts_with_verified=sum(1 for v in hv.values() if v),
               share_on_hosts_without_verified=round(dead / n, 4) if n else "",
               n_scored=len(sp) + len(sn), score_auc_verified=auc(sp, sn), median_score_verified=median(sp),
               median_score_not_verified=median(sn), median_score_top_host=median(sh[th]))
    cp = os.path.join(d, "curve.json")
    curve = json.load(open(cp)) if os.path.exists(cp) else []
    for fr in FRACS:
        k = max(1, int(round(fr * len(curve)))) if curve else 0
        row["V_at_%g" % fr] = curve[k - 1] if curve else ""
    return row


def main(runs):
    print("\t".join(COLS))
    for label in LABELS:
        for arm, sub in ARMS.items():
            r = one(os.path.join(runs, sub + TAIL, label), label, arm)
            if r:
                print("\t".join(str(r[c]) for c in COLS), flush=True)
    print("#PLMETA")
    for label in LABELS:
        p = os.path.join(runs, "pl_models", "pl_%s_F2.bin.json" % label)
        if os.path.exists(p):
            m = json.load(open(p))
            print(json.dumps({k: m.get(k) for k in ("label", "pair_files", "store_sites", "split_test_sites",
                                                    "split_train_sites", "host_rule", "n_lines", "classes",
                                                    "sha1")}))


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1]))
