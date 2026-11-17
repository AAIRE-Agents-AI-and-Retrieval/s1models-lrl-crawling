"""Result figures of the 4-page paper (label set all40, D28 A). Vector PDF for print, PNG preview.

  python scripts/paper_figures.py            # writes figures/harvest_per_language.{pdf,png}, harvest_over_budget.{pdf,png}
  python scripts/paper_figures.py numbers    # prints the plotted medians and CIs (and the Decider values, if present)
  python scripts/paper_figures.py --demo-decider   # test only: fake Decider data (writes figures/demo_*.png, no PDF)

Also writes figures/table_main/row_<arm>.pdf and axis.pdf: the plot strips in the last column of Table 1.
harvest_per_language is no longer in the paper (Table 1 holds the same plot); the script still writes it.

Figures:
  harvest_per_language  every crawler against BFS: one dot per test language (harvest / harvest of BFS, log axis),
                        median with its 95 % bootstrap CI. One row per crawler, same order as Table 1.
  harvest_over_budget   harvest over the used budget, divided by the harvest of BFS at the full budget, median over
                        languages with a 95 % bootstrap band. One panel: all 40 test languages (every crawler
                        in the figure ran on all 40).

Inputs (committed): results/harvest_statistics.json (harvest V per label: B, ZS, ZSL, JEV on 40 labels, PL, ORACLE),
results/significance_tests.json (per_label V of the rules R1, R2; statistics with Jev on 40 labels),
results/harvest_curves.tsv (V over the budget).

Perplexity Decider (arm OPENDM). The script reads it when the files exist; the figures keep a free slot until
then. No other change is needed:
  1. Harvest per label: results/decider_harvest.tsv. Either two columns `label`, `V` (harvest after the
     post-filters, V_final), or the main runs summary format (columns `label`, `arm`, `status`, `V_final`; rows with
     arm OPENDM and status done are used). One row per label.
  2. Curves: rows with arm OPENDM in results/harvest_curves.tsv. Collect them with scripts/collect_curves.py on the
     host that holds the run dirs (argument: the OPENDM run dir, see scripts/collect_decider_harvest.py), then
     `python scripts/figure_data.py merge-curves <out files>` (all hosts in one call, the cache is rewritten).
Medians and CIs use the bootstrap of the significance tests (10,000 resamples, seed 0). For the arms in the main and rule runs the
script checks that its values equal the committed ones, so no result number changes.
Python: the figure venv (matplotlib, numpy), see docs/reproduce.md.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figure_data as figure_data  # noqa  (data readers, curve helpers)

ROOT = figure_data.ROOT
FIGDIR = figure_data.FIGDIR
# Jev on all 40 test labels. V per label: results/harvest_statistics.json (the harvest statistics output, same format as
# Results/harvest_statistics.json plus the Jev runs on 40 languages). Statistics: results/significance_tests.json (scripts/significance_tests.py, Jev and Decider on 40, Holm 14).
figure_data.MAIN_JSON = os.path.join(ROOT, "results", "harvest_statistics.json")
STATS_JSON = os.path.join(ROOT, "results", "significance_tests.json")
DECIDER_TSV = os.path.join(ROOT, "results", "decider_harvest.tsv")
FONT_DIRS = ["/usr/share/fonts/opentype/linux-libertine", "/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine"]

# One name, one colour per crawler in all figures. Neutral grey: BFS and the rules (baselines). Blue: our scorer
# (light = fixed, dark = learning). Orange / dark orange: the general decision models. Green: the trained
# Per-language scorer. Near-black: the label oracle. The five chromatic colours pass the dataviz validator
# (all pairs, light surface, CVD and normal vision); the lightness steps keep the pairs apart in greyscale.
NAME = {"B": "BFS crawler", "R1": "Page-language rule", "R2": "Address-code rule",
        "ZS": "Zero-shot scorer, fixed", "ZSL": "Zero-shot scorer, learning", "JEV": "Jev", "OPENDM": "Perplexity Decider",
        "PL": "Trained per-language scorer", "ORACLE": "Label oracle"}
SHORT = {"B": "BFS", "ZS": "fixed scorer", "ZSL": "learning scorer", "JEV": "Jev",
         "OPENDM": "Decider", "ORACLE": "label oracle", "PL": "per-language scorer"}
LINE_LABEL = {"B": "BFS", "ZSL": "learning\nscorer", "ZS": "fixed\nscorer", "JEV": "Jev",
              "OPENDM": "Decider", "ORACLE": "label oracle", "PL": "per-language"}
COLOR = {"B": "#8a8984", "R1": "#8a8984", "R2": "#8a8984", "ZS": "#6fa3e0", "ZSL": "#1d5aa6",
         "JEV": "#e8762c", "OPENDM": "#9a3a0e", "PL": "#1baf7a", "ORACLE": "#2b2b29"}
INK, INK2, MUTED, HAIR = "#1a1a19", "#4a4945", "#8a8984", "#d9d8d2"
# Rows of the per-language figure, in groups (Table 1 order): rules, our scorer, decision models, references.
GROUPS = [["R1", "R2"], ["ZS", "ZSL"], ["JEV", "OPENDM"], ["PL", "ORACLE"]]


# ------------------------------------------------------------------------------------------------ data
def read_decider(path=DECIDER_TSV):
    """{label: V} of the Perplexity Decider runs, or {} if the file does not exist."""
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if "arm" in r and r["arm"] != "OPENDM":
                continue
            if "status" in r and r["status"] != "done":
                continue
            v = r.get("V", r.get("V_final"))
            if r["label"] in out:
                raise ValueError("duplicate Decider row for " + r["label"])
            out[r["label"]] = int(v)
    return out


def harvests(decider=None):
    """(labels, {label: {arm: V}}) for the 40 test labels: the main runs arms, the rule runs rules, Decider if given."""
    rows = figure_data.main_set("all40")
    e68 = {r["label"]: r["V"] for r in json.load(open(STATS_JSON))["per_label"]}
    out = {}
    for r in rows:
        lab = r["label"]
        v = {a: x for a, x in r["V"].items() if x is not None}
        if e68[lab]["B"] != v["B"]:
            raise ValueError("BFS harvest of %s differs between the main runs and the rule runs" % lab)
        v["R1"], v["R2"] = e68[lab]["R1"], e68[lab]["R2"]
        if decider and lab in decider:
            v["OPENDM"] = decider[lab]
        out[lab] = v
    if decider:
        unknown = set(decider) - set(out)
        if unknown:
            raise ValueError("Decider labels not in the test set: %s" % sorted(unknown))
    return [r["label"] for r in rows], out


def ratio_lists(labels, V):
    """{arm: [(label, V_arm / V_B)]} over the labels where the arm ran (V_B > 0 for all 40 labels)."""
    out = {}
    for a in NAME:
        if a == "B":
            continue
        out[a] = [(l, V[l][a] / V[l]["B"]) for l in labels if a in V[l]]
    return out


def summary(rl):
    """{arm: (n, median, ci_lo, ci_hi, better)} with the harvest statistics bootstrap. better = labels with V_arm > V_B."""
    import harvest_statistics as stats
    out = {}
    for a, pairs in rl.items():
        if not pairs:
            continue
        med, lo, hi = stats.boot_median_ci([r for _, r in pairs])
        out[a] = (len(pairs), med, lo, hi, sum(1 for _, r in pairs if r > 1))
    return out


def check_committed(stats):
    """The plotted medians and CIs must equal the committed significance test values (family 12 and arms of set all40)."""
    s = json.load(open(STATS_JSON))["sets"]["all40"]
    ref = {a: (v["median_V_over_B"], v["ci_lo"], v["ci_hi"]) for a, v in s["arms"].items() if a in stats}
    for c in s["family12"]:
        if c["y"] == "B":
            ref[c["x"]] = (c["median_ratio"], c["ci_lo"], c["ci_hi"])
    for a, (m, lo, hi) in ref.items():
        got = stats[a][1:4]
        if any(abs(x - y) > 1e-9 for x, y in zip(got, (m, lo, hi))):
            raise ValueError("%s: plotted %s differs from committed %s" % (a, got, (m, lo, hi)))
    return sorted(ref)


# ------------------------------------------------------------------------------------------------ style
def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for d in FONT_DIRS:
        for fn in ("LinLibertine_R.otf", "LinLibertine_RI.otf", "LinLibertine_RB.otf"):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                font_manager.fontManager.addfont(p)
    plt.rcParams.update({
        "font.family": "Linux Libertine O", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.linewidth": 0.5, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "custom",
        "mathtext.rm": "Linux Libertine O", "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
        "axes.unicode_minus": False})
    return plt


def _save(fig, name, demo=False):
    os.makedirs(FIGDIR, exist_ok=True)
    if demo:
        fig.savefig(os.path.join(FIGDIR, "demo_%s.png" % name), dpi=200)
        return
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=200)


def fmt2(x):
    """Paper rounding (main.tex header): two decimals, half-up, from the three-decimal value."""
    from decimal import Decimal, ROUND_HALF_UP
    d3 = Decimal(x).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return str(d3.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _jitter(label, arm, width=0.2):
    """Deterministic vertical offset of a dot (the same label keeps its offset in every run)."""
    import zlib
    h = zlib.crc32(("%s|%s" % (label, arm)).encode()) / 2.0 ** 32
    return (h - 0.5) * 2 * width


# ------------------------------------------------------------------------------------------------ figures
COL_W = 3.33  # acmart sigconf \columnwidth = 241.14 pt


def fig_per_language(rl, stats, demo=False):
    plt = _setup()
    xmin, xmax = 0.2, 9.0
    fig = plt.figure(figsize=(COL_W, 2.15))
    ax = fig.add_axes([0.425, 0.17, 0.475, 0.77])
    # Y positions: rows top to bottom, a small gap between groups
    ypos, y = {}, 0.0
    for g in GROUPS:
        for a in g:
            ypos[a] = -y
            y += 1.0
        y += 0.45
    ax.axvline(1.0, color=MUTED, lw=0.6, zorder=1)
    ax.text(1.0, 0.75, "BFS", ha="center", va="bottom", fontsize=7.5, color=INK2)
    for a, y in ypos.items():
        pts = rl.get(a, [])
        if not pts:
            ax.text(1.0 * 1.12, y, "runs pending", ha="left", va="center", fontsize=7, color=MUTED, style="italic")
            continue
        for lab, r in pts:
            yy = y + _jitter(lab, a)
            if r < xmin:  # off the axis on the left: a small arrow at the edge, the value beside it
                ax.plot(xmin * 1.04, yy, marker="<", ms=3.2, color=COLOR[a], mew=0, zorder=2, clip_on=False)
                ax.text(xmin * 1.16, yy, "%.2f" % r, ha="left", va="center", fontsize=7, color=INK2)
                continue
            ax.plot(r, yy, "o", ms=2.7, color=COLOR[a], alpha=0.7, mew=0, zorder=2)
        n, med, lo, hi, _ = stats[a]
        ax.plot([lo, hi], [y, y], color=INK, lw=0.9, solid_capstyle="butt", zorder=4)
        ax.plot([med, med], [y - 0.34, y + 0.34], color="white", lw=3.0, solid_capstyle="butt", zorder=5)
        ax.plot([med, med], [y - 0.3, y + 0.3], color=INK, lw=1.5, solid_capstyle="butt", zorder=6)
        ax.text(1.03, y, fmt2(med), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5,
                color=INK)
    ax.text(1.03, 0.75, "median", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=7,
            color=INK2)
    ax.set_yticks([ypos[a] for a in ypos])
    ax.set_yticklabels([NAME[a] for a in ypos], fontsize=7.5)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(min(ypos.values()) - 0.6, 0.75)
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ticks = [0.25, 0.5, 1, 2, 4, 8]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%g" % t for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("harvest relative to BFS (log scale)")
    _save(fig, "harvest_per_language", demo)
    plt.close(fig)


# Table 1 with one small plot per row. The plot strips are placed at their natural size in the last column
# Of the table (main.tex, macro \rowplot), so these sizes must agree with main.tex:
#   STRIP_W  width of the plot column (pt)
#   PITCH    row pitch = \baselineskip of \small (10 pt) x \arraystretch (TABLE_STRETCH)
#   GAP      \defaultaddspace of booktabs (0.5 em of the 9.25 pt main font = 4.625 pt)
# Each row strip is PITCH + GAP high: the top PITCH holds the dots, the lower GAP only the hairline at 1, so that the
# Hairline goes on through the space between the groups (the strip of the next row covers the same place).
TP = 72.27  # TeX points per inch
STRIP_W = 225.0
TABLE_STRETCH = 1.2
PITCH = 10.0 * TABLE_STRETCH
GAP = 4.625
AXIS_H = 12.0  # main.tex: axis row \\raisebox{-3.6pt}[8.4pt][3.6pt]
STRIP_XMIN, STRIP_XMAX = 0.2, 9.0
STRIP_DIR = os.path.join(FIGDIR, "table_main")


def _strip_axes(plt, h):
    """Figure STRIP_W x h pt, one axes on the full figure, log x on the shared range, y in pt (0 = top)."""
    fig = plt.figure(figsize=(STRIP_W / TP, h / TP))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.patch.set_alpha(0)
    ax.set_xscale("log")
    ax.set_xlim(STRIP_XMIN, STRIP_XMAX)
    ax.set_ylim(-h, 0)
    return fig, ax


def table_strips(rl, stats, demo=False):
    """One PDF per crawler row (figures/table_main/row_<arm>.pdf) and the shared x axis (axis.pdf)."""
    plt = _setup()
    os.makedirs(STRIP_DIR, exist_ok=True)
    out = STRIP_DIR if not demo else os.path.join(STRIP_DIR, "demo")
    os.makedirs(out, exist_ok=True)
    h = PITCH + GAP
    yc = -PITCH / 2  # centre of the row
    for g in GROUPS:
        for a in g:
            fig, ax = _strip_axes(plt, h)
            ax.plot([1, 1], [0, -h], color=MUTED, lw=0.5, zorder=1, solid_capstyle="butt")
            pts = rl.get(a, [])
            if not pts:
                ax.text(1.12, yc, "runs pending", ha="left", va="center", fontsize=7, color=MUTED,
                        style="italic")
            else:
                for lab, r in pts:
                    yy = yc + _jitter(lab, a, width=0.26 * PITCH)
                    if r < STRIP_XMIN:  # off the axis on the left: an arrow at the edge, the value beside it
                        ax.plot(STRIP_XMIN * 1.045, yy, marker="<", ms=3.2, color=COLOR[a], mew=0, zorder=2)
                        ax.text(STRIP_XMIN * 1.16, yy, "%.2f" % r, ha="left", va="center", fontsize=7,
                                color=INK2)
                        continue
                    ax.plot(r, yy, "o", ms=2.6, color=COLOR[a], alpha=0.7, mew=0, zorder=2)
                n, med, lo, hi, _ = stats[a]
                ax.plot([lo, hi], [yc, yc], color=INK, lw=0.9, solid_capstyle="butt", zorder=4)
                m = 0.36 * PITCH
                ax.plot([med, med], [yc - m - 0.4, yc + m + 0.4], color="white", lw=3.0, solid_capstyle="butt",
                        zorder=5)
                ax.plot([med, med], [yc - m, yc + m], color=INK, lw=1.4, solid_capstyle="butt", zorder=6)
            fig.savefig(os.path.join(out, "row_%s.pdf" % a))
            if demo:
                fig.savefig(os.path.join(out, "row_%s.png" % a), dpi=300)
            plt.close(fig)
    # Shared x axis in the header (second header row): labels on top, tick marks pointing down to the data
    fig, ax = _strip_axes(plt, AXIS_H)
    ticks = [0.25, 0.5, 1, 2, 4, 8]
    tick_len = 2.5
    for t in ticks:
        ax.plot([t, t], [-AXIS_H, -AXIS_H + tick_len], color=MUTED, lw=0.5, solid_capstyle="butt")
        ax.text(t, -AXIS_H + tick_len + 0.8, "%g" % t, ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.savefig(os.path.join(out, "axis.pdf"))
    plt.close(fig)


def _spread(vals, sizes, unit):
    """Label centres near `vals`, moved apart so that labels do not overlap. sizes = number of text lines,
    unit = height of one text line in data units. The order of the labels is kept."""
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    pos = [vals[i] for i in idx]
    half = [sizes[i] * unit / 2 + unit * 0.15 for i in idx]
    for _ in range(200):
        moved = False
        for k in range(1, len(pos)):
            need = half[k] + half[k - 1]
            if pos[k] - pos[k - 1] < need - 1e-9:
                d = (need - (pos[k] - pos[k - 1])) / 2
                pos[k - 1] -= d
                pos[k] += d
                moved = True
        if not moved:
            break
    out = [0] * len(vals)
    for k, i in enumerate(idx):
        out[i] = pos[k]
    return out


def fig_over_budget(curves, labels, V, demo=False):
    """One panel: median harvest over the used budget on all 40 test languages (every crawler ran on all 40)."""
    plt = _setup()
    arms = ["B", "ZSL", "JEV", "OPENDM", "ORACLE"]
    fig, ax = plt.subplots(1, 1, figsize=(COL_W, 1.75))
    fig.subplots_adjust(left=0.115, right=0.80, bottom=0.21, top=0.97)
    x = figure_data.SHARES
    ax.axhline(1.0, color=HAIR, lw=0.6, zorder=0)
    ends = []
    for a in arms:
        cl = [c for _, c in figure_data.normalized_curves(curves, labels, a)]
        if not cl:
            continue
        if a == "OPENDM" and len(cl) != len(labels):
            continue  # the Decider line appears only when all 40 languages have a curve
        med, lo, hi = figure_data.median_band(cl)
        if a in ("B", "ZSL", "JEV"):
            ax.fill_between(x, lo, hi, color=COLOR[a], alpha=0.14, lw=0, zorder=1)
        ls = (0, (3, 1.5)) if a == "ORACLE" else "-"
        ax.plot(x, med, color=COLOR[a], lw=1.3 if a != "ORACLE" else 1.0, ls=ls, zorder=3, solid_capstyle="round")
        ends.append((a, med[-1]))
    ys = _spread([v for _, v in ends], [LINE_LABEL[a].count("\n") + 1 for a, _ in ends], 0.135)
    for (a, v), yl in zip(ends, ys):
        ax.plot([100.5, 102, 103.5], [v, yl, yl], color=COLOR[a], lw=0.6, clip_on=False, zorder=3)
        ax.text(104.5, yl, LINE_LABEL[a], ha="left", va="center", fontsize=7.5, color=INK, clip_on=False,
                linespacing=0.95)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, 2.1)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_yticklabels(["0", "0.5", "1", "1.5", "2"])
    ax.set_ylabel("harvest (BFS at 100% = 1)")
    ax.set_xlabel("request budget used (%)")
    _save(fig, "harvest_over_budget", demo)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def _demo_decider(labels, V):
    """Fake Decider data for a layout test: 0.9 x Jev harvest on the Jev labels. Never used for the paper."""
    return {l: int(round(0.9 * V[l]["JEV"])) for l in labels if "JEV" in V[l]}


def main(argv):
    demo = "--demo-decider" in argv
    decider = read_decider()
    labels, V = harvests(decider)
    if demo:
        labels, V = harvests(_demo_decider(*harvests({})))
    rl = ratio_lists(labels, V)
    stats = summary(rl)
    checked = check_committed(stats)
    if argv and argv[0] == "numbers":
        print("checked against the committed significance test values:", ", ".join(checked))
        for a, (n, med, lo, hi, better) in stats.items():
            print("  %-28s n=%2d median %.3f [%.3f, %.3f] better than BFS on %d" % (NAME[a], n, med, lo, hi, better))
        if not decider:
            print("Perplexity Decider: no file %s" % os.path.relpath(DECIDER_TSV, ROOT))
        return
    curves = figure_data.read_curves()
    if demo:
        for (lab, arm), c in list(curves.items()):
            if arm == "JEV":
                curves[(lab, "OPENDM")] = [int(round(0.9 * v)) for v in c]
    fig_per_language(rl, stats, demo)
    table_strips(rl, stats, demo)
    fig_over_budget(curves, labels, V, demo)


if __name__ == "__main__":
    main(sys.argv[1:])
