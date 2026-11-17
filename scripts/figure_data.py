"""Build the three paper figures from committed files only.

  python scripts/figure_data.py merge-curves <host1.out> <host2.out>    # writes results/harvest_curves.tsv (cache)
  python scripts/figure_data.py [--set all40|D24|D26-B]                  # writes figures/fig{1,2,3}_*.{pdf,png}
  python scripts/figure_data.py numbers [--set all40|D24|D26-B]          # prints the values used in the report

Label set (--set): all40 (default, D28 A: all 40 test labels), D24 (39 labels) or D26-B (30 labels, the old
main set). Output names of figures 1 and 2 end with "_<set>" (for example fig2_v_over_budget_all40.pdf); the
files without a suffix are the old D26-B figures of the figure build. Figure 1 has two layouts: fig1_v_ratio (tall, one column)
and fig1_v_ratio_wide (short, two columns; the 4-page paper uses fig1_v_ratio_wide_all40).

Inputs (committed): results/harvest_statistics.json (V per label, main-set flags), results/harvest_curves.tsv (V over
budget), results/fetch_traces.tsv (fetch traces of the 10 labels with data).
Plotting needs matplotlib and numpy. The logic functions need only the standard library (numpy for bootstrap).
"""
import csv
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_JSON = os.path.join(ROOT, "results", "harvest_statistics.json")
CURVES = os.path.join(ROOT, "results", "harvest_curves.tsv")
TRACES = os.path.join(ROOT, "results", "fetch_traces.tsv")
FIGDIR = os.path.join(ROOT, "figures")

SHARES = list(range(0, 101, 5))
# Internal arm key -> plain name in the figures. One colour and one marker per arm in all figures.
ARM_NAME = {"B": "BFS", "ZS": "ours (fixed)", "ZSL": "ours (learning)", "JEV": "Jev",
            "PL": "trained per-language scorer", "ORACLE": "label oracle"}
ARM_COLOR = {"B": "#898781", "ZS": "#2a78d6", "ZSL": "#eb6834", "JEV": "#6250d6", "PL": "#1baf7a",
             "ORACLE": "#0b0b0b"}
ARM_MARKER = {"B": "s", "ZS": "o", "ZSL": "D", "JEV": "^", "PL": "v", "ORACLE": "P"}
COMPARED = ["ZS", "ZSL", "JEV", "PL", "ORACLE"]  # plotted against plain


SETS = ("all40", "D24", "D26-A", "D26-B")
DEFAULT_SET = "all40"  # D28 A: the main set is all 40 test labels


def main_set(name=DEFAULT_SET):
    """Rows of a label set from the main runs main-run file. Keys: label, data_group, V{arm: int|None}.
    all40 = every test label; D24 / D26-A / D26-B = the rows with that flag in the file."""
    if name not in SETS:
        raise ValueError("unknown set %r; use one of %s" % (name, ", ".join(SETS)))
    d = json.load(open(MAIN_JSON))
    if name == "all40":
        return list(d["per_label"])
    return [r for r in d["per_label"] if r[name]]


def ratios(rows):
    """{label: {arm: V_arm / V_plain}} for the arms with a V value."""
    out = {}
    for r in rows:
        b = r["V"]["B"]
        out[r["label"]] = {a: r["V"][a] / b for a in COMPARED if r["V"].get(a) is not None and b}
    return out


def read_curves(path=CURVES):
    """{(label, arm): [V at 0, 5, ..., 100 % of the budget]}"""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            out[(row["label"], row["arm"])] = [int(row["s%d" % s]) for s in SHARES]
    return out


def merge_curves(paths, out_path=CURVES):
    """Merge the collector outputs of the hosts into the committed cache. Stops on a duplicate run."""
    seen, header = {}, None
    for p in paths:
        with open(p) as f:
            rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
        header = header or rows[0]
        if rows[0] != header:
            raise ValueError("header differs in " + p)
        for r in rows[1:]:
            key = (r[0], r[1])
            if key in seen:
                raise ValueError("duplicate run %s" % (key,))
            seen[key] = r
    order = {a: i for i, a in enumerate(ARM_NAME)}
    with open(out_path, "w") as f:
        f.write("\t".join(header) + "\n")
        for key in sorted(seen, key=lambda k: (k[0], order.get(k[1], 99))):
            f.write("\t".join(seen[key]) + "\n")
    return len(seen)


def normalized_curves(curves, labels, arm):
    """List of (label, [V(s) / V_plain(B_L) for s in SHARES]) for the labels where the arm has a curve."""
    out = []
    for lab in labels:
        c, b = curves.get((lab, arm)), curves.get((lab, "B"))
        if c and b and b[-1] > 0:
            out.append((lab, [v / b[-1] for v in c]))
    return out


def median(x):
    x = sorted(x)
    m = len(x) // 2
    return x[m] if len(x) % 2 else (x[m - 1] + x[m]) / 2.0


def median_band(curves_list, n_boot=2000, seed=0):
    """Median over labels at each share point with a 95 % percentile bootstrap band over labels."""
    n, k = len(curves_list), len(SHARES)
    med = [median([c[j] for c in curves_list]) for j in range(k)]
    rnd = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        pick = [curves_list[rnd.randrange(n)] for _ in range(n)]
        boots.append([median([c[j] for c in pick]) for j in range(k)])
    lo, hi = [], []
    for j in range(k):
        col = sorted(b[j] for b in boots)
        lo.append(col[int(0.025 * n_boot)])
        hi.append(col[int(0.975 * n_boot) - 1])
    return med, lo, hi


def read_traces(path=TRACES):
    """{(label, arm): row} of the trained-scorer analysis fetch traces."""
    with open(path) as f:
        return {(r["label"], r["arm"]): r for r in csv.DictReader(f, delimiter="\t")}


def neighbour_rows(rows_all, traces):
    """Figure 3 data for the labels with data: neighbour share of PL and ZS and V(PL)/V(ZS), sorted by the ratio."""
    out = []
    for r in rows_all:
        lab = r["label"]
        if r["V"].get("PL") is None or (lab, "PL") not in traces:
            continue
        zs, pl = traces[(lab, "ZS")], traces[(lab, "PL")]
        out.append(dict(label=lab, zs=float(zs["top_other_lid_share"]), pl=float(pl["top_other_lid_share"]),
                        zs_lang=zs["top_other_lid"][:3], pl_lang=pl["top_other_lid"][:3],
                        ratio=r["V"]["PL"] / r["V"]["ZS"]))
    return sorted(out, key=lambda d: d["ratio"])


# ----------------------------------------------------------------------------------------------- plotting
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})
    return plt


OUT_SUFFIX = {"suffix": ""}  # main() sets "_<set>", so figures of different label sets do not overwrite each other


def _save(fig, name, per_set=True):
    os.makedirs(FIGDIR, exist_ok=True)
    suffix = OUT_SUFFIX["suffix"] if per_set else ""
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, "%s%s.%s" % (name, suffix, ext)), bbox_inches="tight", pad_inches=0.03)


def _arm_legend_handles(plt, arms, line=False):
    from matplotlib.lines import Line2D
    return [Line2D([], [], color=ARM_COLOR[a], marker=ARM_MARKER[a], markersize=4, lw=1.2 if line else 0,
                   label=ARM_NAME[a]) for a in arms]


def fig1(rows):
    plt = _setup()
    rat = ratios(rows)
    groups = [("without training data", [r["label"] for r in rows if r["data_group"] == "without"]),
              ("with training data", [r["label"] for r in rows if r["data_group"] == "with"])]
    groups = [(t, sorted(ls, key=lambda l: rat[l]["ORACLE"])) for t, ls in groups]
    h = [len(ls) + 3.5 for _, ls in groups]
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 0.165 * sum(h)), sharex=True, gridspec_kw={"height_ratios": h})
    allv = [v for l in rat.values() for v in l.values()]
    for ax, (title, labs) in zip(axes, groups):
        for i, lab in enumerate(labs):
            ax.axhline(i, color=GRID, lw=0.5, zorder=0)
            for a in COMPARED:
                if a in rat[lab]:
                    ax.plot(rat[lab][a], i, ARM_MARKER[a], color=ARM_COLOR[a], ms=3.3, mec="#fcfcfb", mew=0.4,
                            zorder=3 if a != "ORACLE" else 2)
        ax.axvline(1, color=INK2, lw=0.8, zorder=1)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels([l.split("_")[0] + " (" + l.split("_")[1] + ")" for l in labs])
        ax.set_ylim(-0.8, len(labs) - 0.2)
        ax.set_xscale("log")
        ax.set_title(title, loc="left", color=INK2, fontsize=7.5, pad=2)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    lo, hi = min(allv), max(allv)
    ticks = [t for t in (0.02, 0.1, 0.5, 1, 2, 4) if lo * 0.9 <= t <= hi * 1.1]
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels([("%g" % t) for t in ticks])
    axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].set_xlim(lo * 0.85, hi * 1.15)
    axes[1].set_xlabel("harvest relative to the BFS crawler (log scale)")
    fig.legend(handles=_arm_legend_handles(plt, COMPARED), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.035), handletextpad=0.2, columnspacing=1.0)
    fig.subplots_adjust(hspace=0.22)
    _save(fig, "fig1_v_ratio")
    plt.close(fig)


def fig1_wide(rows):
    """Figure 1, short layout for a two-column figure: languages on the x-axis, V / plain on a log y-axis."""
    plt = _setup()
    rat = ratios(rows)
    groups = [("without training data", [r["label"] for r in rows if r["data_group"] == "without"]),
              ("with training data", [r["label"] for r in rows if r["data_group"] == "with"])]
    groups = [(t, sorted(ls, key=lambda l: rat[l]["ORACLE"])) for t, ls in groups if ls]
    w = [len(ls) + 1.0 for _, ls in groups]
    fig, axes = plt.subplots(1, len(groups), figsize=(7.0, 2.0), sharey=True, gridspec_kw={"width_ratios": w},
                             squeeze=False)
    axes = axes[0]
    allv = [v for l in rat.values() for v in l.values() if v > 0]
    for ax, (title, labs) in zip(axes, groups):
        for i, lab in enumerate(labs):
            ax.axvline(i, color=GRID, lw=0.5, zorder=0)
            for a in COMPARED:
                if a in rat[lab] and rat[lab][a] > 0:
                    ax.plot(i, rat[lab][a], ARM_MARKER[a], color=ARM_COLOR[a], ms=3.3, mec="#fcfcfb", mew=0.4,
                            zorder=3 if a != "ORACLE" else 2)
        ax.axhline(1, color=INK2, lw=0.8, zorder=1)
        ax.set_xticks(range(len(labs)))
        ax.set_xticklabels([l.split("_")[0] for l in labs], rotation=90, fontsize=6)
        ax.set_xlim(-0.8, len(labs) - 0.2)
        ax.set_yscale("log")
        ax.set_title(title, loc="left", color=INK2, fontsize=7.5, pad=2)
        ax.tick_params(axis="x", length=0)
    lo, hi = min(allv), max(allv)
    ticks = [t for t in (0.02, 0.1, 0.5, 1, 2, 4, 8) if lo * 0.9 <= t <= hi * 1.1]
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([("%g" % t) for t in ticks])
    axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_ylim(lo * 0.85, hi * 1.15)
    axes[0].set_ylabel("harvest / harvest of BFS (log)")
    fig.legend(handles=_arm_legend_handles(plt, COMPARED), loc="upper center", ncol=len(COMPARED), frameon=False,
               bbox_to_anchor=(0.5, 1.06), handletextpad=0.2, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.04)
    _save(fig, "fig1_v_ratio_wide")
    plt.close(fig)


def fig2(rows, curves):
    plt = _setup()
    labels = [r["label"] for r in rows]
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
    stats = {}
    order = ["ORACLE", "JEV", "ZSL", "ZS", "PL", "B"]
    for a in order:
        cl = [c for _, c in normalized_curves(curves, labels, a)]
        med, lo, hi = median_band(cl)
        stats[a] = (len(cl), med, lo, hi)
        col = ARM_COLOR[a]
        if a in ("ZS", "ZSL", "B"):  # bands of the other arms would hide the lines
            ax.fill_between(SHARES, lo, hi, color=col, alpha=0.15, lw=0, zorder=1)
        ax.plot(SHARES, med, color=col, lw=1.3 if a != "B" else 1.0, ls="-" if a != "ORACLE" else (0, (4, 1.5)),
                marker=ARM_MARKER[a], ms=2.6, markevery=4, mec="#fcfcfb", mew=0.3, zorder=3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, None)
    ax.set_xlabel("request budget used (%)")
    ax.set_ylabel("harvest / harvest of BFS at full budget")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xticks(range(0, 101, 20))
    handles = _arm_legend_handles(plt, ["ORACLE", "JEV", "ZSL", "ZS", "PL", "B"], line=True)
    ax.legend(handles=handles, loc="upper left", frameon=False, handlelength=2.0, labelspacing=0.25)
    _save(fig, "fig2_v_over_budget")
    plt.close(fig)
    return stats


def fig3(rows_all, traces):
    plt = _setup()
    data = neighbour_rows(rows_all, traces)
    fig, ax = plt.subplots(figsize=(3.3, 2.9))
    for i, d in enumerate(data):
        ax.plot([d["zs"], d["pl"]], [i, i], color=MUTED, lw=0.9, zorder=1)
        for a, k in (("ZS", "zs"), ("PL", "pl")):
            ax.plot(d[k], i, ARM_MARKER[a], color=ARM_COLOR[a], ms=4.2, mec="#fcfcfb", mew=0.4, zorder=3)
        ax.text(1.06, i, "%.2f" % d["ratio"], ha="right", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(["%s (%s)" % (d["label"].split("_")[0], d["pl_lang"]) for d in data])
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("share of fetched pages in neighbour language")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.text(1.06, len(data) - 0.15, "harvest PL\n/ harvest ours (fixed)", ha="right", va="bottom", fontsize=6,
            color=INK2, linespacing=1.1)
    ax.legend(handles=_arm_legend_handles(plt, ["ZS", "PL"]), loc="lower center", ncol=2, frameon=False,
              bbox_to_anchor=(0.45, -0.3), handletextpad=0.2)
    _save(fig, "fig3_pl_neighbour", per_set=False)  # uses the 10 labels with data; no label set
    plt.close(fig)
    return data


def numbers(rows, curves, traces):
    rat = ratios(rows)
    print("Fig 1: main set %d labels; median V/plain per arm" % len(rows))
    for a in COMPARED:
        v = [r[a] for r in rat.values() if a in r]
        print("  %-16s n=%2d median %.3f  above 1: %d" % (ARM_NAME[a], len(v), median(v), sum(1 for x in v if x > 1)))
    print("Fig 2: median V(s)/V_plain(B) at 25, 50, 100 %")
    for a in COMPARED + ["B"]:
        cl = [c for _, c in normalized_curves(curves, [r["label"] for r in rows], a)]
        med = median_band(cl, n_boot=200)[0]
        print("  %-16s n=%2d %s" % (ARM_NAME[a], len(cl), " ".join("%.3f" % med[SHARES.index(s)] for s in (25, 50, 100))))
    print("Fig 3: neighbour share ZS / PL, ratio PL/ZS")
    for d in neighbour_rows(rows_with_pl(), traces):
        print("  %-9s %.2f %.2f %.3f" % (d["label"], d["zs"], d["pl"], d["ratio"]))


def rows_with_pl():
    return json.load(open(MAIN_JSON))["per_label"]


def pop_set(argv):
    """Remove '--set NAME' from argv and return (name, rest). Default: DEFAULT_SET."""
    rest, name = list(argv), DEFAULT_SET
    if "--set" in rest:
        i = rest.index("--set")
        if i + 1 >= len(rest):
            raise ValueError("--set needs a name: " + ", ".join(SETS))
        name = rest[i + 1]
        del rest[i:i + 2]
    if name not in SETS:
        raise ValueError("unknown set %r; use one of %s" % (name, ", ".join(SETS)))
    return name, rest


def main(argv):
    if argv and argv[0] == "merge-curves":
        print(merge_curves(argv[1:]), "runs written to", CURVES)
        return
    name, argv = pop_set(argv)
    rows, curves, traces = main_set(name), read_curves(), read_traces()
    if argv and argv[0] == "numbers":
        print("Label set:", name)
        numbers(rows, curves, traces)
        return
    OUT_SUFFIX["suffix"] = "_" + name
    # '--only fig1_wide,fig2' builds only the named figures (the paper uses fig1_wide and fig2).
    only = None
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
    build = {"fig1": lambda: fig1(rows), "fig1_wide": lambda: fig1_wide(rows), "fig2": lambda: fig2(rows, curves),
             "fig3": lambda: fig3(rows_with_pl(), traces)}
    for key, make in build.items():
        if only is None or key in only:
            make()


if __name__ == "__main__":
    main(sys.argv[1:])
