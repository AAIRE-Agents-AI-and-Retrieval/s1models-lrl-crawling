"""Main statistics of the main runs (design 9, D24, D26).

Input: summary JSON files of `scripts/run_many.py summary` (one or more; the rows are merged).
Output: <out>.md and <out>.json (default results/harvest_statistics).

  python scripts/harvest_statistics.py HOST1.json HOST2.json [--allow-missing] [--out results/harvest_statistics]
      [--confusion data/glotlid_confusion.tsv]

With --confusion, the V table gets a "GlotLID risk" column and a descriptive section compares the median
ZS/B and ZSL/B of high-risk and low-risk labels in set D26-B. There is no new test. The Holm family is unchanged.

Only numpy and the standard library are used. Wilcoxon p values are computed here (exact sign-flip
enumeration for n <= 20 non-zero differences, else a seeded Monte Carlo test with 200,000 flips).
"""
import argparse
import csv
import itertools
import json
import math
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["B", "ORACLE", "ZS", "ZSL", "JEV", "PL"]
SEED = 0
N_BOOT = 10000
EXACT_MAX_N = 20
MC_FLIPS = 200000
D24_MIN_NL = 1000
# Label sets: name -> minimum pages in L in the store (None = no second limit)
SETS = {"all40": None, "D24": None, "D26-A": 100, "D26-B": 300, "D26-C": None}
SET_DESC = {
    "all40": "all 40 test labels",
    "D24": "drop N_L < 1,000",
    "D26-A": "D24 and drop pages in L < 100",
    "D26-B": "D24 and drop pages in L < 300",
    "D26-C": "D24 only (no second limit)",
}
# Planned comparisons (X, Y): X over Y on the labels both arms have. The choice is made in this script.
COMPARISONS = [("ZS", "B"), ("ZSL", "B"), ("JEV", "B"), ("PL", "B"), ("ORACLE", "B"),
               ("ZSL", "ZS"), ("ZS", "JEV"), ("ZSL", "JEV"), ("ZS", "PL"), ("ZSL", "PL")]
# ORACLE/B (label oracle over B) is a greedy reference, not a bound: descriptive only, not in the Holm family (9 planned comparisons remain).
DESCRIPTIVE = {("ORACLE", "B")}
FAMILY = [c for c in COMPARISONS if c not in DESCRIPTIVE]
# Group reports (design 9.3): (name, panel column, value)
GROUPS = [("data_group=with", "data_group", "with"), ("data_group=without", "data_group", "without"),
          ("site_group=lt10", "site_group", "lt10"), ("site_group=ge10", "site_group", "ge10")]


# ---------------------------------------------------------------- inputs
def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def expected_jobs(panel_path, jev_path):
    """The (label, arm) jobs of the main runs (design 6.4): B/ORACLE/ZS/ZSL on all test labels, JEV on the JEV list,
    PL on the test labels with data_group 'with'."""
    test = [r for r in read_tsv(panel_path) if r["role"] == "test"]
    jev = {r["label"] for r in read_tsv(jev_path)}
    jobs = set()
    for r in test:
        l = r["label"]
        for a in ("B", "ORACLE", "ZS", "ZSL"):
            jobs.add((l, a))
        if l in jev:
            jobs.add((l, "JEV"))
        if r.get("data_group") == "with":
            jobs.add((l, "PL"))
    return sorted(r["label"] for r in test), jobs


def panel_groups(panel_path):
    """Label -> dict(data_group, site_group) of the test labels (config/panel60.tsv)."""
    return {r["label"]: dict(data_group=r.get("data_group") or "", site_group=r.get("site_group") or "")
            for r in read_tsv(panel_path) if r["role"] == "test"}


def merge_summaries(paths):
    """Merge host summaries. Returns (done {(label, arm): row}, bad {(label, arm): status}).
    A done row twice for one (label, arm) is an error. A non-done row is replaced by a done row."""
    done, other = {}, {}
    for p in paths:
        d = json.load(open(p))
        for r in d["rows"]:
            k = (r["label"], r["arm"])
            if r.get("status") == "done" and r.get("V_final") is not None:
                if k in done:
                    raise SystemExit("ERROR: (label, arm) %s appears twice as done (second file: %s)" % (k, p))
                done[k] = r
            else:
                other[k] = r.get("status") or "missing"
    return done, {k: v for k, v in other.items() if k not in done}


def read_l_pages_md(path):
    """Parse the table of results/test_bed_l_pages.md: label -> (N_L, pages in L).
    The table can have a text column (the run host) after the label; the public release drops it."""
    out = {}
    for line in open(path):
        m = re.match(r"\|\s*([a-z]{3}_[A-Za-z]{4})\s*\|(?:[^|\d]*\|)?\s*(\d+)\s*\|\s*(\d+)\s*\|", line)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def l_info(json_path, md_path):
    """Label -> dict(N_L, l_pages, l_pages_src). N_L from the test bed JSON. Pages in L from the test bed md table
    (the D26 numbers); if a label is not in the table, the JSON fallback: verified_L of site + onehop."""
    js = json.load(open(json_path))["labels"]
    md = read_l_pages_md(md_path) if os.path.exists(md_path) else {}
    info = {}
    for l, v in js.items():
        st = v.get("store") or {}
        n_l = v.get("N_L")
        if l in md:
            lp, src = md[l][1], "test_bed_l_pages.md"
            if n_l is None:
                n_l = md[l][0]
        else:
            vs = [(st.get(t) or {}).get("verified_L") for t in ("site", "onehop")]
            lp = sum(x for x in vs if x is not None) if any(x is not None for x in vs) else None
            src = "test_bed.json (site+onehop verified_L)"
        info[l] = dict(N_L=n_l, l_pages=lp, l_pages_src=src)
    return info


def label_sets(labels, info):
    out = {"all40": sorted(labels)}
    d24 = sorted(l for l in labels if info[l]["N_L"] is not None and info[l]["N_L"] >= D24_MIN_NL)
    out["D24"] = d24
    for name, lim in SETS.items():
        if not name.startswith("D26"):
            continue
        if lim is None:
            out[name] = list(d24)
        else:
            for l in d24:
                if info[l]["l_pages"] is None:
                    raise SystemExit("ERROR: pages in L unknown for %s" % l)
            out[name] = [l for l in d24 if info[l]["l_pages"] >= lim]
    return out


def read_confusion(path):
    """Label -> risk ("high" / "low") from data/glotlid_confusion.tsv; also label -> has a tier-J note."""
    rows = {r["label"]: r for r in read_tsv(path)}
    return {l: r["risk"] for l, r in rows.items()}, {l: bool(r.get("tier_J_note")) for l, r in rows.items()}


# ---------------------------------------------------------------- statistics
def wilcoxon_signed_rank(x, y, seed=SEED):
    """Two-sided paired Wilcoxon signed-rank test on d = x - y (zeros dropped, average ranks for ties).
    Exact sign-flip enumeration for n <= 20, else Monte Carlo (200,000 flips, fixed seed).
    Returns dict(n, n_zero, W_plus, W_minus, p, method, r_rb). r_rb = (W+ - W-)/(W+ + W-) (matched-pairs
    rank-biserial correlation)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    n_zero = int((d == 0).sum())
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return dict(n=0, n_zero=n_zero, W_plus=0.0, W_minus=0.0, p=None, method="none", r_rb=None)
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    sa = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    wp = float(ranks[d > 0].sum())
    wm = float(ranks.sum() - wp)
    tot = ranks.sum()
    obs = abs(wp - tot / 2)
    eps = 1e-9
    if n <= EXACT_MAX_N:
        signs = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int8)
        p = float((np.abs(signs @ ranks - tot / 2) >= obs - eps).mean())
        method = "exact sign-flip"
    else:
        rng = np.random.default_rng(seed)
        cnt = total = 0
        chunk = 20000
        while total < MC_FLIPS:
            s = rng.integers(0, 2, size=(chunk, n)).astype(np.float64)
            cnt += int((np.abs(s @ ranks - tot / 2) >= obs - eps).sum())
            total += chunk
        p = (cnt + 1) / (total + 1)
        method = "Monte Carlo"
    return dict(n=n, n_zero=n_zero, W_plus=wp, W_minus=wm, p=min(p, 1.0), method=method,
                r_rb=(wp - wm) / (wp + wm))


def holm(pvals):
    """Holm-Bonferroni adjusted p values. None stays None (but counts in m)."""
    m = len(pvals)
    idx = sorted([i for i, p in enumerate(pvals) if p is not None], key=lambda i: pvals[i])
    adj = [None] * m
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def boot_median_ci(vals, n_boot=N_BOOT, seed=SEED):
    """Median and 95% percentile bootstrap CI of the median over labels."""
    v = np.asarray(vals, float)
    if len(v) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    meds = np.median(v[idx], axis=1)
    return float(np.median(v)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def compare(V, labels, x, y):
    """X over Y on the labels (of the set) where both V exist. A ratio needs V_Y > 0."""
    sh = [l for l in labels if (l, x) in V and (l, y) in V]
    xs = np.array([V[(l, x)] for l in sh], float)
    ys = np.array([V[(l, y)] for l in sh], float)
    pos = ys > 0
    med, lo, hi = boot_median_ci(xs[pos] / ys[pos])
    w = wilcoxon_signed_rank(xs, ys)
    p_log = None
    if y == "B" and pos.any():  # secondary: same test on log(V_X/V_B), ratio labels only (V_X > 0 needed)
        okx = pos & (xs > 0)
        p_log = wilcoxon_signed_rank(np.log(xs[okx] / ys[okx]), np.zeros(int(okx.sum())))["p"]
    return dict(p_log_secondary=p_log, descriptive=(x, y) in DESCRIPTIVE, x=x, y=y, n=len(sh), n_ratio=int(pos.sum()), median_ratio=med, ci_lo=lo, ci_hi=hi,
                wins=int((xs > ys).sum()), ties=int((xs == ys).sum()), losses=int((xs < ys).sum()),
                labels=sh, wilcoxon_n=w["n"],
                **{k: w[k] for k in ("n_zero", "W_plus", "W_minus", "p", "method", "r_rb")})


# ---------------------------------------------------------------- ceiling
BUDGET_SHARE = 0.10  # design 5.5: B_L = ceil(0.10 * N_L)


def budget_L(n_l):
    """Per-label page budget B_L = ceil(0.10 * N_L) (design 5.5). Integer arithmetic avoids float error."""
    return -(-int(n_l) // 10)


def ceilings(info, labels):
    """Label -> C = min(B_L, pages in L in the store). C ignores reachability (a link path may not exist).
    A label without N_L or pages in L has no entry."""
    out = {}
    for l in labels:
        i = info[l]
        if i["N_L"] is not None and i["l_pages"] is not None:
            out[l] = min(budget_L(i["N_L"]), i["l_pages"])
    return out


def ceiling_stats(V, labels, C):
    """Per arm: share of the gap closed (V_arm - V_B) / (C - V_B) and V_arm / C, medians over the labels of the set
    that have the arm, V_B and C. A label with C <= V_B has no gap share (left out of it only); C = 0 has no V/C.
    Also the count of labels with V_arm > V_ORACLE (arms ZS, ZSL, JEV, PL; both V exist)."""
    arms = {}
    for a in ARMS:
        gap, vc, no_gap = [], [], 0
        for l in labels:
            if (l, a) not in V or l not in C:
                continue
            if C[l] > 0:
                vc.append(V[(l, a)] / C[l])
            if a == "B":
                continue
            if (l, "B") in V and C[l] > V[(l, "B")]:
                gap.append((V[(l, a)] - V[(l, "B")]) / (C[l] - V[(l, "B")]))
            else:
                no_gap += 1
        arms[a] = dict(n_gap=len(gap), n_gap_excluded=no_gap if a != "B" else None, n_vc=len(vc),
                       median_gap_closed=float(np.median(gap)) if gap else None,
                       median_V_over_C=float(np.median(vc)) if vc else None)
    over = {}
    for a in ("ZS", "ZSL", "JEV", "PL"):
        sh = [l for l in labels if (l, a) in V and (l, "ORACLE") in V]
        ab = [l for l in sh if V[(l, a)] > V[(l, "ORACLE")]]
        over[a] = dict(n=len(sh), n_over=len(ab), labels=ab)
    return dict(arms=arms, over_oracle=over, n_C=sum(1 for l in labels if l in C))


def analyse_set(V, labels, C=None):
    comps = [compare(V, labels, x, y) for x, y in COMPARISONS]
    fam = [c for c in comps if not c["descriptive"]]
    for c, a in zip(fam, holm([c["p"] for c in fam])):
        c["p_holm"] = a
    for c in comps:
        c.setdefault("p_holm", None)
    arms = {}
    for a in ARMS:
        ls = [l for l in labels if (l, a) in V]
        r_b = [V[(l, a)] / V[(l, "B")] for l in ls if (l, "B") in V and V[(l, "B")] > 0]
        r_o = [V[(l, a)] / V[(l, "ORACLE")] for l in ls if (l, "ORACLE") in V and V[(l, "ORACLE")] > 0]
        arms[a] = dict(n=len(ls), median_V=float(np.median([V[(l, a)] for l in ls])) if ls else None,
                       median_ratio_B=boot_median_ci(r_b)[0], median_ratio_ORACLE=boot_median_ci(r_o)[0])
    res = dict(n_labels=len(labels), labels=labels, comparisons=comps, arms=arms)
    if C is not None:
        res["ceiling"] = ceiling_stats(V, labels, C)
    return res


# ---------------------------------------------------------------- report
def f(x, nd=2):
    return "-" if x is None else ("%.*f" % (nd, x))


def disp(a):
    """Printed arm name: ORACLE is shown as "label oracle". Data keys keep ORACLE."""
    return "label oracle" if a == "ORACLE" else a


def fp(x):
    return "-" if x is None else ("%.4f" % x)


def risk_descriptive(V, labels, flag):
    """Descriptive: per flag value, the labels of the set with V_ZS/V_B and V_ZSL/V_B (V_B > 0), their medians.
    flag: label -> group name. No test."""
    out = {}
    for g in sorted(set(flag[l] for l in labels if l in flag)):
        ls = [l for l in labels if flag.get(l) == g]
        d = dict(n_labels=len(ls), labels=ls)
        for x in ("ZS", "ZSL"):
            r = [V[(l, x)] / V[(l, "B")] for l in ls if (l, x) in V and (l, "B") in V and V[(l, "B")] > 0]
            d["n_" + x] = len(r)
            d["median_%s_over_B" % x] = float(np.median(r)) if r else None
        out[g] = d
    return out


def md_set_tables(L, s):
    L.append("| Arm | n labels | median V | median V/B | median V/label oracle |\n|---|---|---|---|---|")
    for a in ARMS:
        r = s["arms"][a]
        L.append("| %s | %d | %s | %s | %s |" % (disp(a), r["n"], f(r["median_V"], 0), f(r["median_ratio_B"], 3),
                                              f(r["median_ratio_ORACLE"], 3)))
    L.append("\nMedian V/B and V/label oracle: each arm on its own labels of the set.\n")
    L.append("| X / Y | n | median ratio [95% CI] | W+ / W- | wins/ties/losses | r_rb | p | p Holm | p log-ratio (secondary) |\n"
             "|---|---|---|---|---|---|---|---|---|")
    for c in s["comparisons"]:
        ci = ("%s [%s, %s]" % (f(c["median_ratio"], 3), f(c["ci_lo"], 3), f(c["ci_hi"], 3))
              if c["n_ratio"] else "-")
        L.append("| %s / %s%s | %d | %s | %s / %s | %d/%d/%d | %s | %s | %s | %s |" % (
            disp(c["x"]), disp(c["y"]), " (descriptive)" if c["descriptive"] else "", c["n"], ci, f(c["W_plus"], 1),
            f(c["W_minus"], 1), c["wins"], c["ties"], c["losses"], f(c["r_rb"], 2), fp(c["p"]), fp(c["p_holm"]),
            fp(c["p_log_secondary"])))
    L.append("")


def md_ceiling(L, s):
    c = s.get("ceiling")
    if not c:
        return
    L.append("Ceiling C = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B). Median over the labels "
             "of the set that have the arm (a label with C <= V_B has no gap share). The label oracle is a greedy "
             "reference, not a bound; C ignores reachability.\n")
    L.append("| Arm | n gap | median gap closed | n V/C | median V/C |\n|---|---|---|---|---|")
    for a in ARMS:
        r = c["arms"][a]
        L.append("| %s | %d | %s | %d | %s |" % (
            disp(a), r["n_gap"], "-" if a == "B" else f(r["median_gap_closed"], 3), r["n_vc"], f(r["median_V_over_C"], 3)))
    L.append("\nArm-label cases with V above the label oracle: " + "; ".join(
        "%s %d of %d%s" % (disp(a), o["n_over"], o["n"], " (%s)" % ", ".join(o["labels"]) if o["labels"] else "")
        for a, o in c["over_oracle"].items()) + ". Total %d of %d.\n" % (
        sum(o["n_over"] for o in c["over_oracle"].values()), sum(o["n"] for o in c["over_oracle"].values())))


def write_md(res, path):
    m = res["meta"]
    L = ["# Harvest statistics of the main runs\n"]
    L.append("Inputs: %s. Jobs expected %d, done %d, missing %d." % (
        ", ".join(m["inputs"]), m["expected"], m["done"], len(m["missing_list"])))
    if m["missing_list"]:
        L.append("\n**Interim result, jobs missing** (`--allow-missing`): " +
                 ", ".join("%s/%s" % tuple(k) for k in m["missing_list"]) + ".")
    if m["N_L_mismatch_summary_vs_test_bed"]:
        L.append("\nN_L differs between the run summary and the test bed file for: %s." %
                 ", ".join(sorted(m["N_L_mismatch_summary_vs_test_bed"])))
    L.append("""
## Method (design 9)
- V = V_final = V_X,L(B_L) per arm and label after the post-filters (budget = 10 %% of N_L). Ratio = V_X / V_Y per label.
- Paired Wilcoxon signed-rank test on V_X - V_Y over the labels both arms have; zero differences are dropped. p values: %s.
- Holm-Bonferroni over the %d planned comparisons of one label set (the Holm family): %s. label oracle / B is descriptive only (the label oracle is a greedy reference, not an upper bound): no Holm p; its raw p is shown for information.
- Secondary: for comparisons with B, the same Wilcoxon test on log(V_X/V_B) (labels with V_X, V_B > 0). It is not in the Holm family.
- Group reports (design 9.3): every set is repeated for the test labels with / without training data (`data_group`) and for the seed-site groups `lt10` / `ge10` (`site_group`). Groups come from `config/panel60.tsv`. Holm is applied inside each group table. Small groups give weak tests.
- Median ratio over labels with a 95 %% percentile bootstrap CI (%d resamples, seed %d). A label with V_Y = 0 has no ratio and is left out of the ratio only.
- Effect size: matched-pairs rank-biserial r = (W+ - W-)/(W+ + W-); also wins / ties / losses.
- JEV is compared on its 20 labels, PL on its 10 labels with data. Every comparison uses the shared labels only; "n" is the number of shared labels in the set.
- Label sets: D24 drops labels with N_L < 1,000 (design 9.2). D26 variants add (D26 B decided: main set) a limit on the pages in L in the store: A < 100, B < 300, C none. N_L and pages in L come from the test bed files. A D26 variant is not a decision.
- Run noise: two FIFO runs differ by a factor <= 1.44 in 90 %% of pairs. Do not report single-label wins.
""" % (m["wilcoxon_methods"], len(FAMILY), ", ".join("%s/%s" % c for c in FAMILY), N_BOOT, SEED))
    for name, s in res["sets"].items():
        L.append("## Set %s: %s (%d labels)\n" % (name, SET_DESC[name], s["n_labels"]))
        base = {"all40": None, "D24": "all40"}.get(name, "D24")
        if base:
            out = [l for l in res["sets"][base]["labels"] if l not in s["labels"]]
            L.append("Dropped relative to %s: %s.\n" % (base, ", ".join(out) or "none"))
        md_set_tables(L, s)
        md_ceiling(L, s)
        rs = s["removed_share_median"]
        L.append("Median removed-link share of the closed graph (arm B, labels of the set): %s.\n" % f(rs, 3))
        for gname, g in s["groups"].items():
            L.append("### %s, %s (%d labels)\n" % (name, gname, g["n_labels"]))
            md_set_tables(L, g)
    conf = res.get("glotlid_risk")
    if conf:
        L.append("## GlotLID risk, descriptive (set D26-B)\n")
        L.append("Risk flag: `%s` (design 9.3, D3 A): high = tier P or tier M, else low. GlotLID errors are the "
                 "same for all arms, so this is a caveat, not a test. Median of V_X/V_B over the labels of D26-B "
                 "with V_B > 0. No test. The Holm family is unchanged.\n" % conf["source"])
        for g, d in conf["D26-B_by_risk"].items():
            L.append("- %s risk (%d labels): median ZS/B %s (n %d), median ZSL/B %s (n %d)." % (
                g, d["n_labels"], f(d["median_ZS_over_B"], 3), d["n_ZS"], f(d["median_ZSL_over_B"], 3), d["n_ZSL"]))
        if "high" not in conf["D26-B_by_risk"]:
            L.append("- high risk (0 labels): no median. No panel label passes tier P or tier M "
                     "(the D3 A panel rule excluded them).")
        for g, d in conf["D26-B_by_jnote"].items():
            L.append("- %s (%d labels): median ZS/B %s (n %d), median ZSL/B %s (n %d)." % (
                g, d["n_labels"], f(d["median_ZS_over_B"], 3), d["n_ZS"], f(d["median_ZSL_over_B"], 3), d["n_ZSL"]))
        L.append("")
    L.append("## V per label\n")
    L.append("N_L and pages in L: the test bed files. Flags: D24 = in the D24 set; A, B = in D26 variant A, B. "
             "Groups: data_group / site_group of `config/panel60.tsv`. Removed share = removed-link share of the "
             "closed graph (design 5.6), arm B run. " + (
                 "GlotLID risk: high / low from `%s`, with the tier-J note in brackets if any.\n" % conf["source"]
                 if conf else "`config/panel60.tsv` has no GlotLID confusion-risk column, "
                 "so there is no caveat column (design 9.3 asks for it).\n"))
    L.append("| Label | N_L | pages in L | data | site | removed share | D24 | A | B | " + " | ".join(disp(a) for a in ARMS) +
             (" | GlotLID risk" if conf else "") + " |\n|" + "---|" * (9 + len(ARMS) + (1 if conf else 0)))
    for r in res["per_label"]:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["label"], r["N_L"], r["l_pages"], r["data_group"] or "-", r["site_group"], f(r["removed_share"], 3), *["y" if r[k] else "n" for k in ("D24", "D26-A", "D26-B")],
            " | ".join("-" if r["V"].get(a) is None else str(r["V"][a]) for a in ARMS)) +
            ((" %s%s |" % (r["glotlid_risk"], (" (%s)" % r["glotlid_J"]) if r["glotlid_J"] else "")) if conf else ""))
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- main
def run(inputs, panel, jev, test_bed_json, test_bed_md, allow_missing=False, confusion=None):
    labels, exp = expected_jobs(panel, jev)
    done, bad = merge_summaries(inputs)
    unexpected = sorted(k for k in done if k not in exp)
    if unexpected:
        raise SystemExit("ERROR: jobs not in the main runs job list: %s" % unexpected)
    missing = sorted(k for k in exp if k not in done)
    if missing and not allow_missing:
        raise SystemExit("ERROR: %d of %d jobs missing: %s" % (len(missing), len(exp), missing))
    info = l_info(test_bed_json, test_bed_md)
    for l in labels:
        if l not in info:
            raise SystemExit("ERROR: label %s not in the test bed file" % l)
    V = {k: r["V_final"] for k, r in done.items()}
    sets = label_sets(labels, info)
    grp = panel_groups(panel)
    rem = {l: r.get("removed_share") for (l, a), r in done.items() if a == "B"}
    C = ceilings(info, labels)
    res_sets = {}
    for k in SETS:
        s_ = analyse_set(V, sets[k], C)
        rv = [rem[l] for l in sets[k] if rem.get(l) is not None]
        s_["removed_share_median"] = float(np.median(rv)) if rv else None
        s_["groups"] = {}
        for gname, col, val in GROUPS:
            s_["groups"][gname] = analyse_set(V, [l for l in sets[k] if grp[l][col] == val], C)
        res_sets[k] = s_
    mism = {l: dict(summary=r["N_L"], test_bed=info[l]["N_L"]) for (l, a), r in done.items()
            if r.get("N_L") is not None and info[l]["N_L"] != r["N_L"]}
    per_label = [dict(label=l, N_L=info[l]["N_L"], l_pages=info[l]["l_pages"], l_pages_src=info[l]["l_pages_src"],
                      data_group=grp[l]["data_group"], site_group=grp[l]["site_group"], removed_share=rem.get(l),
                      B_L=budget_L(info[l]["N_L"]) if info[l]["N_L"] is not None else None, C=C.get(l),
                      D24=l in sets["D24"], **{"D26-A": l in sets["D26-A"], "D26-B": l in sets["D26-B"]},
                      V={a: V.get((l, a)) for a in ARMS}) for l in labels]
    methods = sorted({c["method"] for s in res_sets.values() for c in s["comparisons"] if c["method"] != "none"})
    meta = dict(inputs=[os.path.basename(p) for p in inputs], expected=len(exp), done=len(done),
                not_done_status={"%s/%s" % k: v for k, v in bad.items()},
                missing_list=[list(k) for k in missing], allow_missing=allow_missing, seed=SEED, n_boot=N_BOOT,
                wilcoxon_methods="own numpy implementation, " + " and ".join(methods) +
                                 " (exact for up to %d non-zero differences, else Monte Carlo)" % EXACT_MAX_N,
                N_L_mismatch_summary_vs_test_bed=mism)
    res = dict(meta=meta, sets=res_sets, per_label=per_label)
    if confusion:
        risk, jnote = read_confusion(confusion)
        for l in labels:
            if l not in risk:
                raise SystemExit("ERROR: label %s not in the confusion file %s" % (l, confusion))
        jtext = {r["label"]: r.get("tier_J_note", "") for r in read_tsv(confusion)}
        for r in per_label:
            r["glotlid_risk"] = risk[r["label"]]
            r["glotlid_J"] = jtext[r["label"]]
        jflag = {l: ("with tier-J note" if jnote[l] else "without tier-J note") for l in labels}
        b = sets["D26-B"]
        res["glotlid_risk"] = {"source": os.path.relpath(confusion, ROOT) if os.path.isabs(confusion) else confusion,
                               "D26-B_labels": b, "risk": {l: risk[l] for l in labels},
                               "D26-B_by_risk": risk_descriptive(V, b, risk),
                               "D26-B_by_jnote": risk_descriptive(V, b, jflag)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="summary JSON files of run_many.py summary")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "harvest_statistics"))
    ap.add_argument("--panel", default=os.path.join(ROOT, "config", "panel60.tsv"))
    ap.add_argument("--jev", default=os.path.join(ROOT, "config", "jev_labels.tsv"))
    ap.add_argument("--test-bed-json", default=os.path.join(ROOT, "results", "test_bed.json"))
    ap.add_argument("--test-bed-md", default=os.path.join(ROOT, "results", "test_bed_l_pages.md"))
    ap.add_argument("--confusion", default=None,
                    help="data/glotlid_confusion.tsv: adds a GlotLID risk column and a descriptive section")
    a = ap.parse_args(argv)
    res = run(a.inputs, a.panel, a.jev, a.test_bed_json, a.test_bed_md, a.allow_missing, a.confusion)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print("done=%d expected=%d missing=%d -> %s.{md,json}" % (
        res["meta"]["done"], res["meta"]["expected"], len(res["meta"]["missing_list"]), a.out))
    return res


if __name__ == "__main__":
    main()
