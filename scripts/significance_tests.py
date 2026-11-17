"""Rule arms R1, R2 and ZSL seeds 1, 2 next to the main runs arms (companion of scripts/harvest_statistics.py).

  python scripts/significance_tests.py --main-runs results/runs/main_runs.json results/runs/jev_extra_languages.json \
      --rule-runs results/runs/rules.json results/runs/zero_shot_learning_seed*.json --out results/significance_tests

Inputs: summary JSON files of `scripts/run_many.py summary`. The rule runs files: arms R1, R2 (tag r1) and ZSL with tag
zseed<S> (seed S); a ZSL row of the rule runs file becomes arm `ZSL_s<S>`. The main runs ZSL is seed 0 (`ZSL`).
Statistics: the functions of the harvest statistics script (Wilcoxon signed-rank, bootstrap CI of the median, Holm).
Holm family of the rule runs (per label set): R1/B, R2/B, ZS/R2, ZSL/R2. It is separate from the harvest statistics family (unchanged).
Label sets: all40, D24, D26-B (the harvest statistics rules). Seed spread: per label min/max of V of ZSL seeds 0, 1, 2.
"""
import argparse
import importlib.util
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("stats", os.path.join(ROOT, "scripts", "harvest_statistics.py"))
STATS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STATS)

SETS = ("all40", "D24", "D26-B")
FAMILY = [("R1", "B"), ("R2", "B"), ("ZS", "R2"), ("ZSL", "R2")]
DESCR = [("R2", "R1"), ("ZS", "R1"), ("ZSL", "R1"), ("ZS", "B"), ("ZSL", "B"), ("ZSL", "ZS")]
SEEDS = ("ZSL", "ZSL_s1", "ZSL_s2")
ARMS = ["B", "R1", "R2", "ZS", "ZSL", "ZSL_s1", "ZSL_s2", "ORACLE"]


def arm_name(row, tag):
    if row["arm"] != "ZSL":
        return row["arm"]
    m = re.fullmatch(r"zseed(\d+)", tag or "")
    return "ZSL_s%s" % m.group(1) if m else "ZSL"


def load(main_runs, rule_runs):
    """V {(label, arm): V_final}, rows {(label, arm): row}. A done (label, arm) twice is an error."""
    V, rows, not_done = {}, {}, []
    for p in list(main_runs) + list(rule_runs):
        d = json.load(open(p))
        tag = d["meta"].get("tag")
        for r in d["rows"]:
            a = arm_name(r, tag) if p in rule_runs else r["arm"]
            if p in rule_runs and a in ("ZSL",):
                raise SystemExit("ERROR: the rule runs file %s has a ZSL row without a seed tag" % p)
            k = (r["label"], a)
            if r.get("status") != "done" or r.get("V_final") is None:
                not_done.append(k)
                continue
            if k in V:
                raise SystemExit("ERROR: %s twice as done (%s)" % (k, p))
            V[k], rows[k] = r["V_final"], r
    return V, rows, sorted(k for k in not_done if k not in V)


def comps(V, labels, pairs, holm=True):
    out = [STATS.compare(V, labels, x, y) for x, y in pairs]
    if holm:
        for c, h in zip(out, STATS.holm([c["p"] for c in out])):
            c["p_holm"] = h
    return out


DECIDER_V = {}
DECIDER_PAIRS = []  # set by --decider: OPENDM/B and ZSL/OPENDM join the wide family (D38)


def wide_family(V, labels):
    """Holm over the 9 planned comparisons of the harvest statistics plus the 3 rule comparisons R1/B, R2/B, ZSL/R2 (12).
    With --decider also OPENDM/B and ZSL/OPENDM (14). Raw p as STATS."""
    pairs = list(STATS.FAMILY) + [("R1", "B"), ("R2", "B"), ("ZSL", "R2")] + DECIDER_PAIRS
    return comps(V, labels, pairs)


def seed_spread(V, labels):
    """Per label with all 3 seeds: min/max of V (1 = same V; max 0 gives no ratio). Median over labels."""
    per, r = {}, []
    for l in labels:
        vs = [V.get((l, s)) for s in SEEDS]
        if None in vs:
            continue
        mx = max(vs)
        q = min(vs) / mx if mx > 0 else None
        per[l] = dict(V=vs, min_over_max=q)
        if q is not None:
            r.append(q)
    return dict(n=len(r), median_min_over_max=float(np.median(r)) if r else None,
                min_min_over_max=float(min(r)) if r else None,
                n_below_0_9=int(sum(x < 0.9 for x in r)), per_label=per)


def gap_closed(V, labels, C):
    out = {}
    for a in ARMS:
        g, vc = [], []
        for l in labels:
            if (l, a) not in V or l not in C:
                continue
            if C[l] > 0:
                vc.append(V[(l, a)] / C[l])
            if a != "B" and (l, "B") in V and C[l] > V[(l, "B")]:
                g.append((V[(l, a)] - V[(l, "B")]) / (C[l] - V[(l, "B")]))
        out[a] = dict(n_gap=len(g), median_gap_closed=float(np.median(g)) if g else None,
                      n_vc=len(vc), median_V_over_C=float(np.median(vc)) if vc else None)
    return out


def analyse(V, labels, C):
    arms = {}
    for a in ARMS:
        ls = [l for l in labels if (l, a) in V]
        rb = [V[(l, a)] / V[(l, "B")] for l in ls if V.get((l, "B"), 0) > 0]
        med, lo, hi = STATS.boot_median_ci(rb)
        arms[a] = dict(n=len(ls), median_V=float(np.median([V[(l, a)] for l in ls])) if ls else None,
                       median_V_over_B=med, ci_lo=lo, ci_hi=hi)
    seeds = {s: dict(over_ZS=STATS.compare(V, labels, s, "ZS"), over_B=STATS.compare(V, labels, s, "B"))
             for s in SEEDS}
    seeds_vs0 = {s: STATS.compare(V, labels, s, "ZSL") for s in SEEDS[1:]}
    return dict(n_labels=len(labels), labels=labels, arms=arms, family=comps(V, labels, FAMILY), family12=wide_family(V, labels),
                descriptive=comps(V, labels, DESCR, holm=False), seeds=seeds, seeds_vs_seed0=seeds_vs0,
                seed_spread=seed_spread(V, labels), ceiling=gap_closed(V, labels, C))


def run(main_runs, rule_runs, panel, jev, test_bed_json, test_bed_md):
    labels, _ = STATS.expected_jobs(panel, jev)
    V, rows, not_done = load(main_runs, rule_runs)
    for k, v in DECIDER_V.items():
        if k in V:
            raise SystemExit("ERROR: %s twice as done (decider)" % (k,))
        V[k] = v
    expected = [(l, a) for l in labels for a in ("R1", "R2", "ZSL_s1", "ZSL_s2")]
    missing = [k for k in expected if k not in V]
    info = STATS.l_info(test_bed_json, test_bed_md)
    sets = STATS.label_sets(labels, info)
    C = STATS.ceilings(info, labels)
    res = dict(meta=dict(main_runs=[os.path.basename(p) for p in main_runs], rule_runs=[os.path.basename(p) for p in rule_runs],
                         expected_rule_runs=len(expected), done_rule_runs=len(expected) - len(missing), missing=missing,
                         not_done=not_done, family=["%s/%s" % c for c in FAMILY], seed=STATS.SEED, n_boot=STATS.N_BOOT),
               sets={k: analyse(V, sets[k], C) for k in SETS},
               per_label=[dict(label=l, N_L=info[l]["N_L"], l_pages=info[l]["l_pages"], D24=l in sets["D24"],
                               D26B=l in sets["D26-B"], V={a: V.get((l, a)) for a in ARMS}) for l in labels])
    res["peak_rss_mb"] = {a: max([r.get("peak_rss_mb") or 0 for (l, x), r in rows.items() if x == a] or [0])
                          for a in ("R1", "R2", "ZSL_s1", "ZSL_s2")}
    return res


def f(x, nd=3):
    return "-" if x is None else "%.*f" % (nd, x)


def fp(x):
    return "-" if x is None else "%.4f" % x


def ctable(L, cs, holm=True):
    L.append("| X / Y | n | median ratio [95% CI] | wins/ties/losses | r_rb | p |" + (" p Holm |" if holm else "") +
             "\n|---|---|---|---|---|---|" + ("---|" if holm else ""))
    for c in cs:
        L.append("| %s / %s | %d | %s [%s, %s] | %d/%d/%d | %s | %s |%s" % (
            c["x"], c["y"], c["n"], f(c["median_ratio"]), f(c["ci_lo"]), f(c["ci_hi"]), c["wins"], c["ties"],
            c["losses"], f(c["r_rb"], 2), fp(c["p"]), (" %s |" % fp(c["p_holm"])) if holm else ""))
    L.append("")


def write_md(res, path):
    m = res["meta"]
    L = ["# Significance tests: rule arms and ZSL seeds (scripts/significance_tests.py)\n",
         "Inputs: main runs %s; rule runs %s. Rule runs: jobs expected %d, done %d%s.\n" % (
             ", ".join(m["main_runs"]), ", ".join(m["rule_runs"]), m["expected_rule_runs"], m["done_rule_runs"],
             ("; missing: " + ", ".join("%s/%s" % tuple(k) for k in m["missing"])) if m["missing"] else ""),
         "Method: as the harvest statistics (paired Wilcoxon signed-rank on V_X - V_Y, median ratio with 95 %% bootstrap CI, "
         "%d resamples, seed %d). Holm family of the rule runs per set: %s. The other rows are descriptive (raw p only). "
         "ZSL = seed 0 (main runs); ZSL_s1, ZSL_s2 = seeds 1, 2 (rule runs). Seed spread = per label min(V)/max(V) over the "
         "3 ZSL seeds.\n" % (m["n_boot"], m["seed"], ", ".join(m["family"]))]
    for k, s in res["sets"].items():
        L.append("## Set %s (%d labels)\n" % (k, s["n_labels"]))
        L.append("| Arm | n | median V | median V/B [95% CI] | median gap closed | median V/C |\n|---|---|---|---|---|---|")
        for a, r in s["arms"].items():
            c = s["ceiling"][a]
            L.append("| %s | %d | %s | %s [%s, %s] | %s | %s |" % (
                "label oracle" if a == "ORACLE" else a, r["n"], f(r["median_V"], 0), f(r["median_V_over_B"]),
                f(r["ci_lo"]), f(r["ci_hi"]), "-" if a == "B" else f(c["median_gap_closed"]), f(c["median_V_over_C"])))
        L.append("\nC = min(B_L, pages in L in the store); gap closed = (V - V_B) / (C - V_B).\n")
        L.append("### Planned comparisons (Holm over 4)\n")
        ctable(L, s["family"])
        L.append("### Same three rule comparisons, Holm over 12 (the 9 planned comparisons of the harvest statistics + R1/B, R2/B, ZSL/R2)\n")
        ctable(L, [c for c in s["family12"] if (c["x"], c["y"]) in (("R1", "B"), ("R2", "B"), ("ZSL", "R2"))] +
               [c for c in s["family12"] if (c["x"], c["y"]) in (("ZS", "B"), ("ZSL", "B"), ("ZSL", "ZS"), ("OPENDM", "B"), ("ZSL", "OPENDM"))])
        L.append("### Descriptive comparisons\n")
        ctable(L, s["descriptive"], holm=False)
        L.append("### ZSL seeds\n")
        ctable(L, [s["seeds"][x]["over_ZS"] for x in SEEDS] + [s["seeds"][x]["over_B"] for x in SEEDS] +
               list(s["seeds_vs_seed0"].values()), holm=False)
        sp = s["seed_spread"]
        L.append("Seed spread: median of per-label min/max of V over seeds 0, 1, 2 = %s (n %d); lowest %s; "
                 "labels with min/max < 0.9: %d.\n" % (f(sp["median_min_over_max"]), sp["n"],
                                                        f(sp["min_min_over_max"]), sp["n_below_0_9"]))
    L.append("## V per label\n")
    L.append("| Label | N_L | pages in L | D24 | D26-B | " + " | ".join(ARMS) + " |\n|" + "---|" * (5 + len(ARMS)))
    for r in res["per_label"]:
        L.append("| %s | %s | %s | %s | %s | %s |" % (r["label"], r["N_L"], r["l_pages"], "y" if r["D24"] else "n",
                                                   "y" if r["D26B"] else "n",
                                                   " | ".join("-" if r["V"][a] is None else str(r["V"][a]) for a in ARMS)))
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main-runs", nargs="+", required=True)
    ap.add_argument("--rule-runs", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "significance_tests"))
    ap.add_argument("--panel", default=os.path.join(ROOT, "config", "panel60.tsv"))
    ap.add_argument("--jev", default=os.path.join(ROOT, "config", "jev_labels.tsv"))
    ap.add_argument("--test-bed-json", default=os.path.join(ROOT, "results", "test_bed.json"))
    ap.add_argument("--test-bed-md", default=os.path.join(ROOT, "results", "test_bed_l_pages.md"))
    ap.add_argument("--decider", help="the Decider runs TSV (scripts/collect_decider_harvest.py): adds OPENDM to the Holm family")
    a = ap.parse_args(argv)
    DECIDER_V.clear()
    del DECIDER_PAIRS[:]
    if a.decider:
        import csv
        for r in csv.DictReader(open(a.decider), delimiter="\t"):
            if r["status"] == "done":
                DECIDER_V[(r["label"], "OPENDM")] = float(r["V"])
        DECIDER_PAIRS.extend([("OPENDM", "B"), ("ZSL", "OPENDM")])
    res = run(a.main_runs, a.rule_runs, a.panel, a.jev, a.test_bed_json, a.test_bed_md)
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh, indent=1)
    write_md(res, a.out + ".md")
    print("rule runs done %d of %d -> %s.{md,json}" % (res["meta"]["done_rule_runs"], res["meta"]["expected_rule_runs"], a.out))
    return res


if __name__ == "__main__":
    main()
