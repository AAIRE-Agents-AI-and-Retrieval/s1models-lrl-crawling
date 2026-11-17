"""Why is arm PL (per-language fastText scorer) not better than B in the main runs? Read-only analysis.

  python scripts/trained_scorer_weakness.py merge-traces <host1.out> <host2.out>
      Parse the stdout of scripts/collect_traces.py (run on the hosts) into the committed cache
      results/fetch_traces.tsv and results/trained_scorer_models.json.
  python scripts/trained_scorer_weakness.py analyze [--pairs-root <DATA>/cc/e43]
      Read the repo files (the main runs summaries, the own-data curve json, the trained-scorer analysis cache, data/host_split) and the local CC pair
      files of the 10 PL labels. Write results/trained_scorer_weakness.json and print the markdown tables.

Nothing here changes a method, a run or a main number. With n = 10 labels all correlations are descriptive.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import sys
from urllib.parse import urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.host_split import read_split, site  # noqa

RES = os.path.join(ROOT, "results")
PAIRS_ROOT = os.path.expanduser("~/lrl-crawl-data/cc/e43")
ARMS = ["B", "ORACLE", "ZS", "ZSL", "JEV", "PL"]
CONF_MIN = 0.7


# ---------- pure helpers (tested) ----------

def ranks(x):
    """Average ranks (1-based), ties get the mean rank."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(x, y):
    """Spearman rank correlation (Pearson on average ranks). None if a side is constant or n < 3."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def median(x):
    x = sorted(x)
    n = len(x)
    if not n:
        return None
    return x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2.0


def host_of(url):
    try:
        return (urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return ""


def is_pos(rec, lang):
    return rec.get("label") == lang and (rec.get("lid_conf") or 0) >= CONF_MIN


def pair_stats(recs, lang, train_sites=None):
    """Descriptive stats of CC training pairs of one label. If train_sites is given, keep only pairs whose
    source site is a training site (the split part of the PL host rule; the store part needs the store)."""
    n = pos = in_site = wiki = 0
    empty_anchor = collections.Counter()
    n_by = collections.Counter()
    pos_site = collections.Counter()
    for r in recs:
        s = site(host_of(r.get("src_url")))
        if train_sites is not None and s not in train_sites:
            continue
        d = site(host_of(r.get("dst_url") or r.get("url")))
        p = is_pos(r, lang)
        k = "pos" if p else "neg"
        n += 1
        n_by[k] += 1
        if p:
            pos += 1
            pos_site[s] += 1
        if d == s or d.endswith("." + s) or s.endswith("." + d):
            in_site += 1
        if "wiki" in s or "wiki" in d:
            wiki += 1
        if not (r.get("anchor") or "").strip():
            empty_anchor[k] += 1
    top = pos_site.most_common(1)[0][1] if pos_site else 0
    hhi = sum((v / pos) ** 2 for v in pos_site.values()) if pos else None
    return dict(pairs=n, positives=pos, negatives=n - pos, pos_share=round(pos / n, 4) if n else None,
                in_site_share=round(in_site / n, 4) if n else None, wiki_share=round(wiki / n, 4) if n else None,
                sites_with_pos=len(pos_site), top_site_pos_share=round(top / pos, 4) if pos else None,
                eff_sites_pos=round(1 / hhi, 2) if hhi else None,
                empty_anchor_pos=round(empty_anchor["pos"] / n_by["pos"], 4) if n_by["pos"] else None,
                empty_anchor_neg=round(empty_anchor["neg"] / n_by["neg"], 4) if n_by["neg"] else None)


def parse_collect(text):
    """Stdout of scripts/collect_traces.py -> (header, trace rows as dicts, PL meta dicts)."""
    rows, meta, header, in_meta = [], [], None, False
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#PLMETA"):
            in_meta = True
            continue
        if in_meta:
            meta.append(json.loads(line))
        elif header is None:
            header = line.split("\t")
        else:
            rows.append(dict(zip(header, line.split("\t"))))
    return header, rows, meta


def ratio(a, b):
    return a / b if a is not None and b else None


# ---------- commands ----------

def cmd_merge(a):
    header, rows, meta = None, [], {}
    for p in a.files:
        h, r, m = parse_collect(open(p, encoding="utf-8").read())
        header = header or h
        rows += r
        for x in m:
            meta[x["label"]] = x
    with open(os.path.join(RES, "fetch_traces.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, delimiter="\t")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["label"], ARMS.index(r["arm"]))):
            w.writerow(r)
    json.dump(dict(sorted(meta.items())), open(os.path.join(RES, "trained_scorer_models.json"), "w"), indent=1)
    print("traces %d rows, PL models %d" % (len(rows), len(meta)))


def load_main_runs():
    d = json.load(open(os.path.join(RES, "harvest_statistics.json")))
    return {r["label"]: r for r in d["per_label"] if r["data_group"] == "with"}


def load_traces():
    out = {}
    for r in csv.DictReader(open(os.path.join(RES, "fetch_traces.tsv")), delimiter="\t"):
        out[(r["label"], r["arm"])] = r
    return out


def f(x, nd=3):
    if x is None or x == "":
        return "-"
    if isinstance(x, str):
        try:
            x = float(x)
        except ValueError:
            return x
    if isinstance(x, float) and x.is_integer() and nd == 0:
        return "%d" % x
    return ("%%.%df" % nd) % x


def cmd_analyze(a):
    e39 = load_main_runs()
    labels = sorted(e39)
    meta = json.load(open(os.path.join(RES, "trained_scorer_models.json")))
    tr = load_traces()
    out = dict(labels=labels, per_label={}, correlations={}, own_data={}, notes=[])

    # 1. per label: training size and V
    for L in labels:
        V = e39[L]["V"]
        hr = meta[L]["host_rule"]
        cl = meta[L]["classes"]
        neg = sorted(((v, k.replace("__label__", "")) for k, v in cl.items() if k != "__label__" + L), reverse=True)
        out["per_label"][L] = dict(
            d26b=bool(e39[L]["D26-B"]), N_L=e39[L]["N_L"], l_pages=e39[L]["l_pages"],
            pairs_before_rule=hr["pairs"], pairs_kept=hr["kept"], positives=hr["positives_kept"],
            negatives=hr["kept"] - hr["positives_kept"], pos_share=round(hr["positives_kept"] / hr["kept"], 4),
            drop_store=hr["drop_store"], drop_not_train=hr["drop_not_train"],
            sites_with_positives=hr["sites_with_positives"],
            # Design 4.4 group rule (>= 1,000 positives on >= 9 hosts), here applied after the full PL host rule
            rule_after_store=hr["positives_kept"] >= 1000 and hr["sites_with_positives"] >= 9,
            top_neg_class=neg[0][1],
            top_neg_share=round(neg[0][0] / hr["kept"], 4), V=V,
            PL_B=ratio(V["PL"], V["B"]), PL_ZS=ratio(V["PL"], V["ZS"]), PL_ZSL=ratio(V["PL"], V["ZSL"]),
            PL_ORACLE=ratio(V["PL"], V["ORACLE"]), ZS_B=ratio(V["ZS"], V["B"]))

    # 2. rank correlations (descriptive)
    for setname, labs in (("all10", labels), ("D26-B", [L for L in labels if out["per_label"][L]["d26b"]])):
        c = {}
        for xk in ("positives", "pairs_kept", "pos_share", "sites_with_positives"):
            for yk in ("PL_B", "PL_ZS"):
                xs = [out["per_label"][L][xk] for L in labs]
                ys = [out["per_label"][L][yk] for L in labs]
                rho = spearman(xs, ys)
                c["%s~%s" % (yk, xk)] = None if rho is None else round(rho, 3)
        c["n"] = len(labs)
        out["correlations"][setname] = c
    d9 = [L for L in labels if out["per_label"][L]["d26b"]]
    out["sensitivity"] = dict(
        median_PL_B_D26B=median([out["per_label"][L]["PL_B"] for L in d9]),
        median_PL_B_D26B_without_pfl=median([out["per_label"][L]["PL_B"] for L in d9 if L != "pfl_Latn"]),
        median_ZS_B_D26B=median([out["per_label"][L]["ZS_B"] for L in d9]),
        median_ZS_B_D26B_without_pfl=median([out["per_label"][L]["ZS_B"] for L in d9 if L != "pfl_Latn"]),
        median_PL_ZS_D26B=median([out["per_label"][L]["PL_ZS"] for L in d9]),
        median_PL_ZS_D26B_without_pfl=median([out["per_label"][L]["PL_ZS"] for L in d9 if L != "pfl_Latn"]),
        PL_ZS_wins_ties_losses_D26B=[sum(1 for L in d9 if (out["per_label"][L]["PL_ZS"] or 0) > 1),
                                     sum(1 for L in d9 if out["per_label"][L]["PL_ZS"] == 1),
                                     sum(1 for L in d9 if (out["per_label"][L]["PL_ZS"] or 0) < 1)])

    # 3. training pairs (local CC files, split part of the host rule) vs test bed (the main runs ORACLE traces)
    train = {}
    for L in labels:
        files = sorted(glob.glob(os.path.join(a.pairs_root, L, "*.pairs.jsonl")))
        sp = os.path.join(ROOT, "data", "host_split", L + ".tsv")
        _, trs = read_split(sp)

        def it():
            for p in files:
                with open(p, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            yield json.loads(line)
        st = pair_stats(it(), L, trs)
        st["pair_files"] = len(files)
        o = tr.get((L, "ORACLE"), {})
        st["test_oracle_top_host"] = o.get("top_host")
        st["test_oracle_top_host_share_of_V"] = (round(int(o["top_host_verified"]) / int(o["verified_raw"]), 4)
                                                 if o.get("verified_raw") and int(o["verified_raw"]) else None)
        st["test_oracle_top_host_is_wiki"] = "wiki" in (o.get("top_host") or "")
        train[L] = st
    out["train_vs_test"] = train

    # 4. traces: neighbour-language share and host concentration of PL vs ZS; early V
    tt = {}
    for L in labels:
        row = {}
        for arm in ARMS:
            r = tr.get((L, arm))
            if not r:
                continue
            row[arm] = dict(lid_L_share=r["lid_L_share"], top_other_lid=r["top_other_lid"],
                            top_other_lid_share=r["top_other_lid_share"], top_host=r["top_host"],
                            top_host_share=r["top_host_share"], top_host_verified=r["top_host_verified"],
                            V_at=[r["V_at_0.1"], r["V_at_0.25"], r["V_at_0.5"], r["V_at_1"]],
                            fetched_auc=r.get("score_auc_verified"))
        tt[L] = row
    out["traces"] = tt
    early = {}
    for L in labels:
        p, z = tt[L].get("PL"), tt[L].get("ZS")
        early[L] = [round(int(p["V_at"][i]) / int(z["V_at"][i]), 3) if int(z["V_at"][i]) else None
                    for i in range(4)]
    out["PL_ZS_by_budget_share"] = early
    out["fetched_auc_median_D26B"] = {
        arm: median([float(tt[L][arm]["fetched_auc"]) for L in d9 if tt[L][arm]["fetched_auc"] not in ("", None)])
        for arm in ("ZS", "ZSL", "JEV", "PL")}
    out["PL_ZS_by_budget_share_median_D26B"] = [median([early[L][i] for L in d9]) for i in range(4)]

    # 5. The own-data curve (dev labels): own-data scorer at all positives vs zero-shot, by hosts with positives
    own_data = json.load(open(os.path.join(RES, "own_data_curve.json")))["per_label"]
    for L, d in sorted(own_data.items()):
        allr = [r["ap"] for r in d["runs"] if r["N"] == "all"]
        ap_all = sum(allr) / len(allr) if allr else None  # mean over seeds, as the own-data curve table
        out["own_data"][L] = dict(n_pos_all=d["n_pos_all"], hosts_pos_all=d["hosts_pos_all"],
                             ap_all=ap_all and round(ap_all, 3), zs_ap=round(d["zero_shot"]["ap"], 3),
                             own_beats_zs_at_all=bool(ap_all and ap_all >= d["zero_shot"]["ap"]))
    json.dump(out, open(os.path.join(RES, "trained_scorer_weakness.json"), "w"), indent=1)
    print_tables(out)


def print_tables(o):
    P = o["per_label"]
    print("### T1 per label (D26-B column: y = in the main set)\n")
    print("| Label | D26-B | pairs kept | positives | negatives | pos. share | sites with pos. | main neg. class (share) "
          "| B | ZS | ZSL | JEV | PL | ORACLE | PL/B | PL/ZS | PL/ORACLE |")
    print("|" + "---|" * 17)
    for L in o["labels"]:
        p, V = P[L], P[L]["V"]
        print("| %s | %s | %d | %d | %d | %.3f | %d | %s (%.2f) | %d | %d | %d | %s | %d | %d | %s | %s | %s |" % (
            L, "y" if p["d26b"] else "n", p["pairs_kept"], p["positives"], p["negatives"], p["pos_share"],
            p["sites_with_positives"], p["top_neg_class"], p["top_neg_share"], V["B"], V["ZS"], V["ZSL"],
            V["JEV"] if V["JEV"] is not None else "-", V["PL"], V["ORACLE"], f(p["PL_B"]), f(p["PL_ZS"]),
            f(p["PL_ORACLE"])))
    print("\nlabels with >= 1000 positives on >= 9 sites after the full host rule:",
          [L for L in o["labels"] if P[L]["rule_after_store"]])
    print("\n### T2 Spearman rho (descriptive)\n")
    keys = [k for k in o["correlations"]["all10"] if k != "n"]
    print("| pair | all10 (n %d) | D26-B (n %d) |" % (o["correlations"]["all10"]["n"], o["correlations"]["D26-B"]["n"]))
    print("|---|---|---|")
    for k in keys:
        print("| %s | %s | %s |" % (k, f(o["correlations"]["all10"][k]), f(o["correlations"]["D26-B"][k])))
    print("\nsensitivity:", json.dumps(o["sensitivity"]))
    print("\n### T3 training pairs (training-half sources, before the store rule) vs test bed (ORACLE run)\n")
    print("| Label | pairs | positives | pos. share | in-site share | wiki share | sites with pos. | top site share of pos. "
          "| eff. sites | empty anchor pos/neg | test: ORACLE top host | its share of ORACLE V |")
    print("|" + "---|" * 12)
    for L in o["labels"]:
        t = o["train_vs_test"][L]
        print("| %s | %d | %d | %s | %s | %s | %d | %s | %s | %s / %s | %s | %s |" % (
            L, t["pairs"], t["positives"], f(t["pos_share"]), f(t["in_site_share"]), f(t["wiki_share"]),
            t["sites_with_pos"], f(t["top_site_pos_share"]), f(t["eff_sites_pos"], 1), f(t["empty_anchor_pos"], 2),
            f(t["empty_anchor_neg"], 2), t["test_oracle_top_host"], f(t["test_oracle_top_host_share_of_V"])))
    print("\n### T4 fetched pages: share in L and main other language (GlotLID conf >= 0.7), top host share\n")
    print("Other = the most frequent other language of the fetches of that arm (it can differ by arm).\n")
    print("| Label | B other | ZS other | PL other | ZS in L | PL in L | PL top host (share of fetches) "
          "| PL/ZS at 10 / 25 / 50 / 100 % of budget |")
    print("|" + "---|" * 8)
    for L in o["labels"]:
        t = o["traces"][L]
        oth = ["%s %s" % (t[a]["top_other_lid"].split("_")[0] or "-", f(t[a]["top_other_lid_share"], 2))
               for a in ("B", "ZS", "PL")]
        print("| %s | %s | %s | %s | %s | %s | %s (%s) | %s |" % (
            L, oth[0], oth[1], oth[2], f(t["ZS"]["lid_L_share"], 2), f(t["PL"]["lid_L_share"], 2),
            t["PL"]["top_host"], f(t["PL"]["top_host_share"], 2),
            " / ".join(f(x, 2) for x in o["PL_ZS_by_budget_share"][L])))
    print("\nmedian PL/ZS by budget share, D26-B:", o["PL_ZS_by_budget_share_median_D26B"])
    print("median fetched-page AUC (base score vs verified; biased sample, own fetches only), D26-B:",
          json.dumps(o["fetched_auc_median_D26B"]))
    print("\n### T5 the own-data curve dev labels: own-data scorer with all positives vs zero-shot (AP on set B links)\n")
    print("| dev label | positives | hosts with pos. | own-data AP (all) | zero-shot AP | own >= zero-shot |")
    print("|---|---|---|---|---|---|")
    for L, d in o["own_data"].items():
        print("| %s | %d | %d | %s | %s | %s |" % (L, d["n_pos_all"], d["hosts_pos_all"], f(d["ap_all"]),
                                               f(d["zs_ap"]), "y" if d["own_beats_zs_at_all"] else "n"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge-traces")
    m.add_argument("files", nargs="+")
    z = sub.add_parser("analyze")
    z.add_argument("--pairs-root", default=PAIRS_ROOT)
    a = ap.parse_args(argv)
    return cmd_merge(a) if a.cmd == "merge-traces" else cmd_analyze(a)


if __name__ == "__main__":
    main()
