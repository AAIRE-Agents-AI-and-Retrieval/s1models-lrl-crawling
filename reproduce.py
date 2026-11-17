#!/usr/bin/env python3
"""One command per experiment of the paper.

    python reproduce.py --list                 # the experiments: name, paper item, time, needs
    python reproduce.py <name> [options]       # run one experiment
    python reproduce.py all                    # run every experiment that needs no download

The experiments write to reproduced/ and compare each file with the shipped file in results/ or figures/.
"Same" means byte for byte. docs/reproduce.md tells what each experiment does.
"""
import argparse
import csv
import filecmp
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "reproduced")
RES = os.path.join(ROOT, "results")
PY = sys.executable

# Plain crawler names (command line, docs) and the arm codes in the result files and the data set.
CRAWLERS = [
    ("bfs", "B", "BFS crawler (first in, first out)"),
    ("page-language-rule", "R1", "Page-language rule"),
    ("address-code-rule", "R2", "Address-code rule"),
    ("zero-shot-fixed", "ZS", "Zero-shot scorer, fixed"),
    ("zero-shot-learning", "ZSL", "Zero-shot scorer, learning"),
    ("jev", "JEV", "Jev (decision model, TypeSafe API)"),
    ("decider", "OPENDM", "Perplexity Decider (open-weight decision model)"),
    ("trained-per-language", "PL", "Trained per-language scorer"),
    ("oracle", "ORACLE", "Label oracle"),
]
CODE = {n: c for n, c, _ in CRAWLERS}
PLAIN = {c: n for n, c, _ in CRAWLERS}
# Crawlers that replay from the data set without a score table (DATA.md).
REPLAYABLE = ["bfs", "oracle", "page-language-rule", "address-code-rule", "zero-shot-fixed", "zero-shot-learning"]

MAIN_RUNS = ["results/runs/main_runs.json", "results/runs/jev_extra_languages.json"]
RULE_RUNS = ["results/runs/rules.json", "results/runs/zero_shot_learning_seed1.json",
             "results/runs/zero_shot_learning_seed2.json"]
JEV_LANGS = "results/runs/jev_languages.tsv"


def rel(p):
    return os.path.relpath(p, ROOT)


def run(cmd):
    print("$ " + " ".join(rel(c) if c.startswith(ROOT) else c for c in cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def same(new, ref):
    """Print if the new file equals the shipped file. Returns True if equal."""
    ok = os.path.exists(ref) and filecmp.cmp(new, ref, shallow=False)
    print("  %-48s %s %s" % (rel(new), "same as" if ok else "DIFFERS from", rel(ref)))
    return ok


def need_matplotlib():
    try:
        import matplotlib  # noqa
        return True
    except ImportError:
        print("  skipped: needs matplotlib (pip install -r requirements-figures.txt)")
        return False


def figures_module(figdir):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import paper_figures as pf
    pf.FIGDIR = figdir
    pf.STRIP_DIR = os.path.join(figdir, "table_main")
    return pf


# --- experiments --------------------------------------------------------------------------------------------

def harvest_statistics():
    out = os.path.join(OUT, "harvest_statistics")
    run([PY, os.path.join(ROOT, "scripts", "harvest_statistics.py")] + [os.path.join(ROOT, p) for p in MAIN_RUNS]
        + ["--jev", os.path.join(ROOT, JEV_LANGS), "--confusion", os.path.join(ROOT, "data", "glotlid_confusion.tsv"),
           "--out", out])
    return all([same(out + ".md", os.path.join(RES, "harvest_statistics.md")),
                same(out + ".json", os.path.join(RES, "harvest_statistics.json"))])


def significance_tests(args=None):
    out = os.path.join(OUT, "significance_tests")
    run([PY, os.path.join(ROOT, "scripts", "significance_tests.py"),
         "--main-runs"] + [os.path.join(ROOT, p) for p in MAIN_RUNS]
        + ["--rule-runs"] + [os.path.join(ROOT, p) for p in RULE_RUNS]
        + ["--jev", os.path.join(ROOT, JEV_LANGS), "--decider", os.path.join(RES, "decider_harvest.tsv"),
           "--out", out])
    return all([same(out + ".md", os.path.join(RES, "significance_tests.md")),
                same(out + ".json", os.path.join(RES, "significance_tests.json"))])


def cost_numbers():
    """{arm: cost text of Table 1} and the details, from the shipped ledger and run summaries."""
    led = list(csv.DictReader(open(os.path.join(RES, "costs_ledger.csv"), encoding="utf-8")))
    jev = [r for r in led if r["experiment"] in ("main-runs", "jev-extra-languages") and float(r["usd"]) > 0]
    usd = sum(float(r["usd"]) for r in jev)
    tokens = sum(int(r["input_tokens"]) for r in jev)
    dec = list(csv.DictReader(open(os.path.join(RES, "decider_harvest.tsv"), encoding="utf-8"), delimiter="\t"))
    gpu_h = sum(float(r["api_seconds"]) for r in dec) / 3600
    judg = sum(int(r["judgments"]) for r in dec)
    rows = {}
    for p in ("main_runs.tsv", "jev_extra_languages.tsv"):
        for r in csv.DictReader(open(os.path.join(RES, "runs", p), encoding="utf-8"), delimiter="\t"):
            if r["status"] == "done" and r["role"] == "test":
                rows[(r["arm"], r["label"])] = float(r["seconds"])
    cpu = {}
    for a in ("ZS", "ZSL"):
        labs = [lab for (arm, lab) in rows if arm == a and ("B", lab) in rows]
        cpu[a] = (len(labs), sum(rows[(a, lab)] - rows[("B", lab)] for lab in labs) / 3600)
    return dict(usd=usd, jev_rows=len(jev), tokens=tokens, gpu_h=gpu_h, decider_langs=len(dec), judgments=judg,
                cpu=cpu)


def costs(args=None):
    c = cost_numbers()
    lines = ["# Cost of the link decisions (Table 1, column Cost; Section 5)", "",
             "- Jev: $%.2f for all 40 test languages (%d paid rows of `results/costs_ledger.csv` with the experiment"
             " `main-runs` or `jev-extra-languages`; %s input tokens)." % (c["usd"], c["jev_rows"], format(c["tokens"], ",")),
             "- Perplexity Decider: %.1f GPU hours on %d languages (sum of `api_seconds` in"
             " `results/decider_harvest.tsv`; %s answers)." % (c["gpu_h"], c["decider_langs"], format(c["judgments"], ","))]
    for a, (n, h) in c["cpu"].items():
        lines.append("- %s: %.2f CPU hours more than BFS on %d languages (sum of `seconds` in `results/runs/`, %s"
                     " minus bfs, one CPU core per run)." % (PLAIN[a], h, n, PLAIN[a]))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "costs.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[2:]))
    print("  written: %s" % rel(p))
    return True


def main_table(args=None):
    ok = harvest_statistics()
    ok = significance_tests() and ok
    pf = figures_module(os.path.join(OUT, "figures"))
    labels, V = pf.harvests(pf.read_decider())
    rl = pf.ratio_lists(labels, V)
    stats = pf.summary(rl)
    checked = pf.check_committed(stats)
    print("  medians and CIs equal results/significance_tests.json for: %s" % ", ".join(checked))
    c = cost_numbers()
    cost = {"JEV": "$%.2f" % c["usd"], "OPENDM": "%.0f GPU h" % c["gpu_h"],
            "ZS": "%.1f CPU h" % c["cpu"]["ZS"][1], "ZSL": "%.1f CPU h" % c["cpu"]["ZSL"][1]}
    lines = ["# Table 1: harvest relative to BFS (median over the test languages, 95 % bootstrap CI)", "",
             "| Crawler | Command-line name | Languages | Median | 95 % CI | Better than BFS | Cost |",
             "|---|---|---:|---:|---|---:|---|"]
    for a, (n, med, lo, hi, better) in stats.items():
        lines.append("| %s | %s | %d | %s | %s-%s | %d | %s |" % (pf.NAME[a], PLAIN[a], n, pf.fmt2(med), pf.fmt2(lo),
                                                               pf.fmt2(hi), better, cost.get(a, "-")))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "table1.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("  written: %s" % rel(p))
    if need_matplotlib():
        pf.table_strips(rl, stats)
        print("  written: %s/ (the plots in the last column of Table 1)" % rel(pf.STRIP_DIR))
    return ok


def harvest_curves(args=None):
    if not need_matplotlib():
        return True
    pf = figures_module(os.path.join(OUT, "figures"))
    labels, V = pf.harvests(pf.read_decider())
    pf.fig_over_budget(pf.figure_data.read_curves(), labels, V)
    print("  written: %s (Figure 2, from results/harvest_curves.tsv)"
          % rel(os.path.join(pf.FIGDIR, "harvest_over_budget.pdf")))
    return True


def dev_split_check(args=None):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "dev_split_shared_hosts.tsv")
    run([PY, os.path.join(ROOT, "scripts", "dev_split_report.py"), "shared", "--out", p])
    ok = same(p, os.path.join(RES, "dev_split_shared_hosts.tsv"))
    d = json.load(open(os.path.join(RES, "dev_split.json")))
    sites = sum(r["sampled_hosts"] for r in d["labels"].values())
    seeds = sum(r["seeds"] for r in d["labels"].values())
    print("  dev split (results/dev_split.json): %d languages, %s sites, %s seed URLs, %s stored pages"
          % (len(d["labels"]), format(sites, ","), format(seeds, ","), format(d["totals"]["stored_pages"], ",")))
    return ok


def trained_scorer_weakness(args=None):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import trained_scorer_weakness as tsw
    print("  The full analysis needs Common Crawl link files that are not shipped (docs/reproduce.md).")
    print("  The tables below come from the shipped result results/trained_scorer_weakness.json.")
    tsw.print_tables(json.load(open(os.path.join(RES, "trained_scorer_weakness.json"))))
    return True


def build_test_bed(args=None):
    print("""Build a new test bed from the live web (days of crawling; not run by `all`).
Read scripts/build_needs_live_web/README.md and docs/reproduce.md first. A new crawl gives a different test bed.
1. Put your own contact in `user_agent` of config/crawl.yaml.
2. Install requirements-build.txt and the GlotLID v3 model (env LRL_GLOTLID_MODEL).
3. Sample the sites and the seeds (seed 34, up to 8 sites per size group):
   python scripts/build_needs_live_web/sample_sites.py --per-bin 8 --host-split data/host_split --out <D>/test_split --lang <L>
4. For each language, under scripts/watchdog.py:
   python scripts/build_needs_live_web/build_store.py site --lang <L> --seeds <D>/test_split/seeds/<L>.txt --store-dir <D>/store --cap 2000 --cap-raise 10000
   python scripts/build_needs_live_web/build_store.py onehop <L> --store-dir <D>/store --per-host 25
   python scripts/build_needs_live_web/label_pages.py --lang <L> --store-dir <D>/store
   Then make <D>/store/<L>.sqlite read-only.
5. Replay from the stores: python scripts/replay.py ... --store-dir <D>/store (flags: docs/reproduce.md).""")
    return True


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_download(hf_root, split, lang):
    p = os.path.join(hf_root, "checksums", split, lang + ".sha256")
    if not os.path.exists(p):
        print("  download check: no %s; skipped" % p)
        return True
    bad = n = 0
    for line in open(p, encoding="utf-8"):
        digest, name = line.split()
        f = os.path.join(hf_root, name)
        if not os.path.exists(f):
            continue
        n += 1
        if sha256(f) != digest:
            bad += 1
            print("  download check: WRONG SHA-256 %s" % name)
    print("  download check: %d files, %d wrong" % (n, bad))
    return bad == 0


def shipped_rows(lang):
    rows = {}
    for p in glob.glob(os.path.join(RES, "runs", "*.tsv")):
        if os.path.basename(p) == "jev_languages.tsv" or "seed" in os.path.basename(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"):
            if r["label"] == lang and r["status"] == "done":
                rows[r["arm"]] = (r["digest"], r["V_final"], "results/runs/" + os.path.basename(p))
    return rows


def replay(args):
    lang, split, hf = args.lang, args.split, os.path.abspath(args.hf_root)
    names = args.crawler or [c for c in REPLAYABLE if not c.startswith("zero-shot")
                             or os.path.exists(os.path.join(hf, "models", "zs_final.pkl"))]
    for c in names:
        if c not in CODE:
            raise SystemExit("unknown crawler %s; names: %s" % (c, ", ".join(CODE)))
        if c not in REPLAYABLE:
            raise SystemExit("%s does not replay from the data set without a score table (DATA.md)" % c)
    ok = check_download(hf, split, lang)
    data = os.path.join(ROOT, "data", "release")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import convert_hf_download
    if os.path.exists(os.path.join(data, lang)):
        shutil.rmtree(os.path.join(data, lang))
    convert_hf_download.convert(hf, split, lang, data)
    print("  converted: %s" % rel(os.path.join(data, lang)))
    runs = os.path.join(OUT, "runs")
    cmd = [PY, os.path.join(ROOT, "scripts", "replay.py"), "--lang", lang, "--release-dir", data, "--runs-dir", runs,
           "--share", "0.1", "--workers", "1", "--tag", "r1", "--closed-graph", "--scope", "seed", "--mode", "CN"]
    for c in names:
        cmd += ["--arm", CODE[c]]
    if any(c.startswith("zero-shot") for c in names):
        cmd += ["--zs-model-dir", os.path.join(hf, "models"), "--zs-model-name", "zs_final"]
    if os.path.isdir(runs):
        for c in names:
            for d in glob.glob(os.path.join(runs, CODE[c] + "[-_]*", lang)):
                shutil.rmtree(d)
    run(cmd)
    ship = shipped_rows(lang)
    for c in names:
        a = CODE[c]
        found = glob.glob(os.path.join(runs, ("%s-CN_" % a if a != "B" else "B_") + "seed_cg_s0.1_w1_r1", lang,
                                       "summary.json"))
        if not found:
            print("  %-20s no summary.json" % c)
            ok = False
            continue
        s = json.load(open(found[0]))
        if a not in ship:
            print("  %-20s harvest %s, digest %s (no shipped row for %s)" % (c, s.get("V_final"), s.get("digest"), lang))
            continue
        d, v, src = ship[a]
        eq = s.get("digest") == d and str(s.get("V_final")) == v
        ok = ok and eq
        print("  %-20s harvest %s, digest %s: %s %s" % (c, s.get("V_final"), s.get("digest")[:12],
                                                      "same as" if eq else "DIFFERS from", src))
    return ok


# Name, paper item, output, time, needs, function, in `all`
EXPERIMENTS = [
    ("main-table", "Table 1", "reproduced/table1.md, reproduced/figures/table_main/", "1 min", "nothing",
     main_table, True),
    ("significance-tests", "Section 5 (p values; Holm over 14 tests)", "reproduced/significance_tests.{md,json}",
     "1 min", "nothing", significance_tests, True),
    ("harvest-curves", "Figure 2", "reproduced/figures/harvest_over_budget.{pdf,png}", "10 s",
     "nothing (matplotlib)", harvest_curves, True),
    ("costs", "Table 1 (Cost), Section 5", "reproduced/costs.md", "1 s", "nothing", costs, True),
    ("dev-split-check", "Section 4 (development split)", "reproduced/dev_split_shared_hosts.tsv", "5 s", "nothing",
     dev_split_check, True),
    ("trained-scorer-weakness", "Section 5 (reference crawlers)", "printed tables", "1 s",
     "nothing (full run: Common Crawl files, not shipped)", trained_scorer_weakness, True),
    ("replay", "Table 1 runs, one language", "reproduced/runs/", "1 to 30 min per language",
     "download (GlotCrawl-60)", replay, False),
    ("build-test-bed", "Section 4 (snapshots)", "printed steps", "days", "live web, GlotLID", build_test_bed, False),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run one experiment of the paper. `--list` shows them.")
    ap.add_argument("name", nargs="?", help="experiment name, or `all`")
    ap.add_argument("--list", action="store_true", help="list the experiments")
    ap.add_argument("--lang", help="replay: language label, for example maz_Latn")
    ap.add_argument("--split", default="test", choices=("test", "dev"), help="replay: split of the language")
    ap.add_argument("--hf-root", default="hf", help="replay: folder of the GlotCrawl-60 download (DATA.md)")
    ap.add_argument("--crawler", action="append",
                    help="replay: crawler name (repeat for more): %s; default: all of them" % ", ".join(REPLAYABLE))
    a = ap.parse_args(argv)
    if a.list or not a.name:
        print("%-24s %-38s %-26s %s" % ("name", "gives", "time", "needs"))
        for n, item, out, t, needs, _, _ in EXPERIMENTS:
            print("%-24s %-38s %-26s %s" % (n, item, t, needs))
        print("\n`python reproduce.py all` runs the experiments that need no download.")
        print("Crawler names: " + ", ".join("%s (%s)" % (n, c) for n, c, _ in CRAWLERS))
        return 0
    todo = [e for e in EXPERIMENTS if e[6]] if a.name == "all" else [e for e in EXPERIMENTS if e[0] == a.name]
    if not todo:
        raise SystemExit("unknown experiment %s (python reproduce.py --list)" % a.name)
    if a.name == "replay" and not a.lang:
        raise SystemExit("replay needs --lang, for example: python reproduce.py replay --lang maz_Latn --hf-root hf")
    os.makedirs(OUT, exist_ok=True)
    bad = []
    for n, item, out, _, _, fn, _ in todo:
        print("=== %s (%s)" % (n, item), flush=True)
        if not fn(a):
            bad.append(n)
        print("    output: %s" % out)
    print("done: %d experiments, %s" % (len(todo), "all same as shipped" if not bad else "differences in " + ", ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
