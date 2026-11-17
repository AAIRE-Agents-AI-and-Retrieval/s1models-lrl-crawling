"""Offline feature ablation (design 11). ablation-harness.

Trains one fastText model per feature set F1..F4 (design 11.2) with the 11.3 hyperparameters.
Scores the links of crawler A logs (the evaluation set, design 11.4).

PAIR FILE FORMAT (training input, JSONL, one link pair per line; design 9.3 + 10.3)
  Link fields (design 9.3): dst_url (or url), anchor, ctx_left, ctx_right, attrs (dict),
    src_lid_label (str or null), src_lid_conf (float or null).
  Label field (design 10.2/10.3): label = GlotLID label of the TARGET page (str, for example
    "bre_Latn"). A label outside the panel becomes "other" at training time.
  Optional field: crawl_lang. Only the leave-one-language-out mode (label mode "target") uses it.
  Missing optional fields are allowed. The Common Crawl pairs of design 10.3 plug in here.

EVALUATION SET (built from crawler A run directories, each with fetches.jsonl + links.jsonl)
  - Target label = phase B GlotLID result (lid_label, lid_conf) of the target page, matched on
    normalized URL (design 9.1). Positive = label equals the crawl language AND lid_conf >= 0.7.
  - Links whose target has no phase B label (not fetched, error, robots skip, no text) are dropped.
  - Source label = phase B result of the source page (the A logs have null there, design 11.4).
  - One record per (src_url_norm, dst_url_norm). The first record wins.
  - "New host" link = target host (no leading www.) that no phase A fetch visited.

LABEL MODES
  multiclass: label = panel language or "other". Score = P(__label__L). Design 11.1.
  target:     label = "target" if label == crawl_lang else "other". Score = P(__label__target).
              This is the language-agnostic form that leave-one-language-out needs, because
              a multiclass model has no class for the held-out language.
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from urllib.parse import urlsplit

import numpy as np

from src.features import LID_THRESHOLD, build_features
from src.urlnorm import normalize_url

HYPER = dict(dim=100, minn=2, maxn=5, wordNgrams=2, epoch=10, lr=0.5, loss="softmax", bucket=200000)
THREAD = 2
FSETS = (1, 2, 3, 4)
K = 100


# ---------------------------------------------------------------- metrics
def average_precision(scores, y):
    """AP = sum_n (R_n - R_{n-1}) P_n over distinct score thresholds (ties form one step)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    npos = int(y.sum())
    if npos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    tp = np.cumsum(y)
    n = np.arange(1, len(y) + 1)
    last = np.r_[s[1:] != s[:-1], True]  # last index of each tie group
    tp_g, n_g = tp[last], n[last]
    prec = tp_g / n_g
    rec = tp_g / npos
    drec = np.diff(np.r_[0.0, rec])
    return float((prec * drec).sum())


def precision_at_k(scores, y, k=K):
    """Precision of the top k. A tie group at the cut counts with its expected positive share."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=int)
    k = min(k, len(y))
    if k == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    cut = s[k - 1]
    above = s > cut
    tie = s == cut
    need = k - int(above.sum())
    tp = int(y[above].sum()) + need * (y[tie].sum() / tie.sum())
    return float(tp / k)


def bootstrap_ci(values, n_boot=10000, seed=0):
    """Mean of values and 95% percentile CI. Resamples the languages (design 11.4)."""
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- data
def _rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _host(url):
    h = (urlsplit(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


SUBSETS = ("new_host", "new_section", "src_not_l", "mixed_host")
MIN_SUBSET_N, MIN_SUBSET_POS = 50, 5
MIXED_LO, MIXED_HI, MIXED_MIN_OTHERS = 0.2, 0.8, 5


def _section(url):
    """Host plus first path segment of a URL (the "section" of a site)."""
    parts = [p for p in urlsplit(url).path.split("/") if p]
    return _host(url) + "/" + (parts[0].lower() if parts else "")


def add_hard_flags(recs, lang, first_sec, src_idx_of, conf_min=LID_THRESHOLD):
    """Add the hard-link flags new_section, src_not_l and mixed_host to the records (in place).

    All flags use only facts known when the source page was fetched, except mixed_host, which is a
    host stratum made from labels of other targets (see design 11.4).
    first_sec: {section: smallest fetch_idx of any fetch in that section}.
    src_idx_of(rec): fetch index of the source page, or None.
    """
    tot, pos, seen_t = {}, {}, set()
    for r in recs:  # distinct targets per host; the label of a target is the same in every record
        dn = normalize_url(r["dst_url"])
        if dn in seen_t:
            continue
        seen_t.add(dn)
        h = _host(r["dst_url"])
        tot[h] = tot.get(h, 0) + 1
        pos[h] = pos.get(h, 0) + r["y"]
    for r in recs:
        si = src_idx_of(r)
        fs = first_sec.get(_section(r["dst_url"]))
        r["new_section"] = int(si is not None and (fs is None or fs > si))
        sl, sc = r.get("src_lid_label"), r.get("src_lid_conf")
        r["src_not_l"] = int(sl is not None and (sl != lang or (sc or 0) < conf_min))
        h = _host(r["dst_url"])
        others, others_pos = tot[h] - 1, pos[h] - r["y"]
        r["mixed_host"] = int(others >= MIXED_MIN_OTHERS and MIXED_LO <= others_pos / others <= MIXED_HI)


def _subset_stats(recs):
    d = {}
    for k in SUBSETS:
        d[k + "_n"] = sum(x[k] for x in recs)
        d[k + "_pos"] = sum(x["y"] for x in recs if x[k])
    return d


def load_eval_run(run_dir, conf_min=LID_THRESHOLD):
    """Build the evaluation records of one crawler A run. Returns (lang, records, stats)."""
    fetches = list(_rows(os.path.join(run_dir, "fetches.jsonl")))
    lang = fetches[0]["lang"]
    lab, visited, idx, first_sec = {}, set(), {}, {}
    for f in fetches:
        if f.get("phase") == "B" and f.get("lid_label"):
            lab.setdefault(normalize_url(f["url"]), (f["lid_label"], f.get("lid_conf")))
        if f.get("phase") == "A" and f.get("url"):
            visited.add(_host(f["url"]))
            i = f.get("fetch_idx")
            if i is not None:
                idx.setdefault(normalize_url(f["url"]), i)
                sec = _section(f["url"])
                if sec not in first_sec or i < first_sec[sec]:
                    first_sec[sec] = i
    seen, recs = set(), []
    n_links = n_nolabel = 0
    for r in _rows(os.path.join(run_dir, "links.jsonl")):
        n_links += 1
        dn, sn = normalize_url(r["dst_url"]), normalize_url(r["src_url"])
        if (sn, dn) in seen:
            continue
        seen.add((sn, dn))
        tl = lab.get(dn)
        if tl is None:
            n_nolabel += 1
            continue
        sl = lab.get(sn)
        rec = dict(r)
        rec["src_lid_label"], rec["src_lid_conf"] = (sl if sl else (None, None))
        rec["label"] = tl[0]
        rec["y"] = int(tl[0] == lang and (tl[1] or 0) >= conf_min)
        rec["new_host"] = int(_host(r["dst_url"]) not in visited)
        rec["crawl_lang"] = lang
        recs.append(rec)
    add_hard_flags(recs, lang, first_sec,
                   lambda r: r.get("src_fetch_idx") if r.get("src_fetch_idx") is not None
                   else idx.get(normalize_url(r["src_url"])))
    stats = dict(links_logged=n_links, unique_pairs=len(seen), labeled=len(recs),
                 dropped_no_label=n_nolabel, src_labeled=sum(1 for x in recs if x["src_lid_label"]),
                 positives=sum(x["y"] for x in recs), new_host=sum(x["new_host"] for x in recs),
                 new_host_pos=sum(x["y"] for x in recs if x["new_host"]))
    stats.update(_subset_stats(recs))
    return lang, recs, stats


def load_eval_run_b(run_dir, conf_min=LID_THRESHOLD):
    """Build the evaluation records of one crawler B (FIFO loop) run. Returns (lang, records, stats).

    Same fields and label rule as load_eval_run. Differences: B logs have no phase A/B split.
    Every fetch with a GlotLID label gives a label (first one wins). "New host" link = the target
    host had no fetch yet when the source page was fetched (first fetch_idx of the host >
    fetch_idx of the source page). Files are read as streams; only small dicts are kept.
    """
    fpath = os.path.join(run_dir, "fetches.jsonl")
    lang = next(iter(_rows(fpath)))["lang"]
    lab, idx, first_host, first_sec, nlinks = {}, {}, {}, {}, {}
    for f in _rows(fpath):
        if not f.get("url"):
            continue
        n, i = normalize_url(f["url"]), f.get("fetch_idx")
        if i is not None and f.get("n_links") is not None:
            nlinks[i] = f["n_links"]  # links extracted from this fetch (known at link time)
        idx.setdefault(n, i)
        h = _host(f["url"])
        if i is not None and (h not in first_host or i < first_host[h]):
            first_host[h] = i
        sec = _section(f["url"])
        if i is not None and (sec not in first_sec or i < first_sec[sec]):
            first_sec[sec] = i
        if f.get("lid_label"):
            lab.setdefault(n, (f["lid_label"], f.get("lid_conf")))
    seen, recs = set(), []
    n_links = n_nolabel = 0
    for r in _rows(os.path.join(run_dir, "links.jsonl")):
        n_links += 1
        dn, sn = normalize_url(r["dst_url"]), normalize_url(r["src_url"])
        if (sn, dn) in seen:
            continue
        seen.add((sn, dn))
        tl = lab.get(dn)
        if tl is None:
            n_nolabel += 1
            continue
        sl = lab.get(sn)
        rec = dict(r)
        rec["src_lid_label"], rec["src_lid_conf"] = (sl if sl else (None, None))
        rec["label"] = tl[0]
        rec["y"] = int(tl[0] == lang and (tl[1] or 0) >= conf_min)
        si, fh = idx.get(sn), first_host.get(_host(r["dst_url"]))
        rec["new_host"] = int(si is not None and fh is not None and fh > si)
        rec["src_n_extracted"] = nlinks.get(r.get("src_fetch_idx"))
        rec["crawl_lang"] = lang
        recs.append(rec)
    add_hard_flags(recs, lang, first_sec, lambda r: idx.get(normalize_url(r["src_url"])))
    stats = dict(links_logged=n_links, unique_pairs=len(seen), labeled=len(recs),
                 dropped_no_label=n_nolabel, src_labeled=sum(1 for x in recs if x["src_lid_label"]),
                 positives=sum(x["y"] for x in recs), new_host=sum(x["new_host"] for x in recs),
                 new_host_pos=sum(x["y"] for x in recs if x["new_host"]))
    stats.update(_subset_stats(recs))
    return lang, recs, stats


def load_pairs(path):
    return list(_rows(path))


def train_label(rec, mode, panel):
    if mode == "target":
        return "target" if rec.get("label") == rec.get("crawl_lang") else "other"
    return rec["label"] if rec.get("label") in panel else "other"


def make_train_lines(recs, fset, mode, panel=None, seed=0):
    lines = ["__label__%s %s" % (train_label(r, mode, panel), build_features(r, fset)) for r in recs]
    random.Random(seed).shuffle(lines)
    return lines


# ---------------------------------------------------------------- model
def train_model(lines, workdir, name, hyper=None, thread=THREAD, seed=0):
    import fasttext
    path = os.path.join(workdir, name + ".txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    h = dict(HYPER, **(hyper or {}))
    model = fasttext.train_supervised(input=path, thread=thread, seed=seed, verbose=0, **h)
    mpath = os.path.join(workdir, name + ".bin")
    model.save_model(mpath)
    os.remove(path)
    size = os.path.getsize(mpath) / 2**20
    os.remove(mpath)  # only the size is needed; the model stays in memory
    return model, size


def _predict(model, text):
    return model.predict(text.replace("\n", " "), k=-1)


def score_links(model, recs, fset, positive_label, time_n=2000):
    """Return scores and mean latency per link in us (features + predict, one core)."""
    scores = []
    for r in recs:
        ls, ps = _predict(model, build_features(r, fset))
        scores.append(float(dict(zip(ls, ps)).get("__label__" + positive_label, 0.0)))
    sub = recs[:time_n]
    t0 = time.perf_counter()
    for r in sub:
        _predict(model, build_features(r, fset))
    lat = (time.perf_counter() - t0) / max(len(sub), 1) * 1e6
    return np.asarray(scores), lat


def subset_metrics(scores, y, mask):
    """N, n_pos, random AP and AP of one subset. AP is NaN if n < 50 or n_pos < 5."""
    n, npos = int(mask.sum()), int(y[mask].sum())
    ok = n >= MIN_SUBSET_N and npos >= MIN_SUBSET_POS
    return dict(n=n, n_pos=npos, random_ap=npos / n if n else float("nan"),
                ap=average_precision(scores[mask], y[mask]) if ok else float("nan"))


def evaluate_lang(scores, recs):
    y = np.array([r["y"] for r in recs])
    nh = np.array([r["new_host"] for r in recs], dtype=bool)
    return dict(n=len(y), n_pos=int(y.sum()), pos_rate=float(y.mean()) if len(y) else float("nan"),
                ap=average_precision(scores, y), p_at_100=precision_at_k(scores, y),
                n_new=int(nh.sum()), n_new_pos=int(y[nh].sum()),
                ap_new_host=average_precision(scores[nh], y[nh]) if nh.any() else float("nan"),
                subsets={k: subset_metrics(scores, y, np.array([r[k] for r in recs], dtype=bool))
                         for k in SUBSETS})


def _macro_subset(ms):
    """Macro AP and macro random AP over the languages with a valid AP; k_valid = their count."""
    v = [m for m in ms if not math.isnan(m["ap"])]
    return dict(k_valid=len(v), k_total=len(ms),
                ap=float(np.mean([m["ap"] for m in v])) if v else float("nan"),
                random_ap=float(np.mean([m["random_ap"] for m in v])) if v else float("nan"))


def run_ablation(train_fn, eval_sets, mode, panel, workdir, fsets=FSETS, hyper=None, thread=THREAD):
    """Train_fn(eval_lang) -> list of training records.

    eval_sets: {set_name: {lang: records}}, for example {"A": {...}, "B": {...}}.
    One model per (feature set, language) is scored on every eval set that has the language.
    Returns {fset: {set_name: {...metrics...}}}.
    """
    langs = list(dict.fromkeys(lg for es in eval_sets.values() for lg in es))
    res = {}
    for fs in fsets:
        per = {n: {} for n in eval_sets}
        lats = {n: [] for n in eval_sets}
        sizes = []
        for lang in langs:
            tr = train_fn(lang)
            lines = make_train_lines(tr, fs, mode, panel)
            model, size = train_model(lines, workdir, "F%d_%s" % (fs, lang), hyper, thread=thread)
            del lines
            sizes.append(size)
            pos = "target" if mode == "target" else lang
            for n, es in eval_sets.items():
                if lang not in es:
                    continue
                sc, lat = score_links(model, es[lang], fs, pos)
                per[n][lang] = evaluate_lang(sc, es[lang])
                per[n][lang].update(latency_us=lat, size_mb=size, n_train=len(tr))
                lats[n].append(lat)
            del model
        res["F%d" % fs] = {}
        for n in eval_sets:
            pl = per[n]
            aps = [m["ap"] for m in pl.values()]
            apn = [m["ap_new_host"] for m in pl.values()]
            res["F%d" % fs][n] = dict(
                per_lang=pl, latency_us=float(np.mean(lats[n])), size_mb=float(np.mean(sizes)),
                macro_ap=dict(zip(("mean", "ci_lo", "ci_hi"), bootstrap_ci(aps))),
                macro_ap_new_host=dict(zip(("mean", "ci_lo", "ci_hi"), bootstrap_ci(apn))),
                macro_subsets={k: _macro_subset([m["subsets"][k] for m in pl.values()]) for k in SUBSETS},
                macro_p100=float(np.nanmean([m["p_at_100"] for m in pl.values()])),
                macro_pos_rate=float(np.mean([m["pos_rate"] for m in pl.values()])))
    return res


# ---------------------------------------------------------------- report
def _f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else ("%.*f" % (d, x))


def render_md(res, eval_stats, title, note):
    """Res: {fset: {set: metrics}}. eval_stats: {set: {lang: stats}}."""
    L = ["# %s" % title, "", note]
    for n, st in eval_stats.items():
        L += ["", "## Eval set %s: evaluation links" % n, "",
              "| lang | logged links | unique pairs | labeled | positives | positive rate (= AP of a random scorer) | new-host links | new-host positives |",
              "|---|---|---|---|---|---|---|---|"]
        for lg, s in st.items():
            L.append("| %s | %d | %d | %d | %d | %s | %d | %d |" % (
                lg, s["links_logged"], s["unique_pairs"], s["labeled"], s["positives"],
                _f(s["positives"] / max(s["labeled"], 1)), s["new_host"], s["new_host_pos"]))
        L += ["", "### Eval set %s: AP and P@100 per feature set and language" % n, "",
              "| feature set | lang | AP | random AP (pos. rate) | AP - random | P@100 | AP new hosts | n train |",
              "|---|---|---|---|---|---|---|---|"]
        for fs, r in res.items():
            for lg, m in r[n]["per_lang"].items():
                L.append("| %s | %s | %s | %s | %s | %s | %s | %d |" % (
                    fs, lg, _f(m["ap"]), _f(m["pos_rate"]), _f(m["ap"] - m["pos_rate"]),
                    _f(m["p_at_100"]), _f(m["ap_new_host"]), m["n_train"]))
        L += ["", "### Eval set %s: macro average over languages" % n, "",
              "| feature set | macro AP | 95% CI | macro random AP | macro AP new hosts | macro P@100 | latency us/link | size MB |",
              "|---|---|---|---|---|---|---|---|"]
        for fs, r in res.items():
            m = r[n]
            a = m["macro_ap"]
            L.append("| %s | %s | [%s, %s] | %s | %s | %s | %.0f | %.1f |" % (
                fs, _f(a["mean"]), _f(a["ci_lo"]), _f(a["ci_hi"]), _f(m["macro_pos_rate"]),
                _f(m["macro_ap_new_host"]["mean"]), _f(m["macro_p100"]), m["latency_us"], m["size_mb"]))
        L += ["", "### Eval set %s: hard-link subsets" % n, "",
              "AP is n/a if n < %d or n_pos < %d. Macro values use only languages with a valid AP (k)." % (
                  MIN_SUBSET_N, MIN_SUBSET_POS), "",
              "| subset | feature set | lang | n | n_pos | random AP | AP |", "|---|---|---|---|---|---|---|"]
        for k in SUBSETS:
            for fs, r in res.items():
                for lg, m in r[n]["per_lang"].items():
                    q = m["subsets"][k]
                    L.append("| %s | %s | %s | %d | %d | %s | %s |" % (
                        k, fs, lg, q["n"], q["n_pos"], _f(q["random_ap"]), _f(q["ap"])))
        L += ["", "| subset | feature set | macro AP | macro random AP | k valid of total |", "|---|---|---|---|---|"]
        for k in SUBSETS:
            for fs, r in res.items():
                q = r[n]["macro_subsets"][k]
                L.append("| %s | %s | %s | %s | %d of %d |" % (
                    k, fs, _f(q["ap"]), _f(q["random_ap"]), q["k_valid"], q["k_total"]))
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval", nargs="+", required=True, help="crawler A run directories")
    ap.add_argument("--train", help="pairs.jsonl (see module docstring). Omit with --lolo.")
    ap.add_argument("--eval-b", nargs="*", default=[], help="crawler B run directories (second eval set)")
    ap.add_argument("--bucket", type=int, default=HYPER["bucket"], help="fastText bucket (default %(default)s)")
    ap.add_argument("--thread", type=int, default=THREAD, help="fastText threads (default %(default)s)")
    ap.add_argument("--lolo", action="store_true",
                    help="leave-one-language-out: train on the other --eval runs (design 10.6)")
    ap.add_argument("--label-mode", choices=("multiclass", "target"), default=None)
    ap.add_argument("--panel", nargs="*", help="panel labels (multiclass). Default: eval languages")
    ap.add_argument("--fsets", type=int, nargs="+", default=list(FSETS))
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--title", default="Feature ablation")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args(argv)
    if bool(a.train) == a.lolo:
        ap.error("give exactly one of --train and --lolo")
    mode = a.label_mode or ("target" if a.lolo else "multiclass")
    hyper = dict(HYPER, bucket=a.bucket)
    eval_sets, stats = {"A": {}}, {"A": {}}
    for d in a.eval:
        lang, recs, st = load_eval_run(d)
        eval_sets["A"][lang], stats["A"][lang] = recs, st
    if a.eval_b:
        eval_sets["B"], stats["B"] = {}, {}
        for d in a.eval_b:
            lang, recs, st = load_eval_run_b(d)
            eval_sets["B"][lang], stats["B"][lang] = recs, st
    panel = set(a.panel) if a.panel else set(eval_sets["A"])
    if a.lolo:
        train_a = eval_sets["A"]

        def train_fn(lang):
            return [r for lg, rs in train_a.items() if lg != lang for r in rs]
        note = "Leave-one-language-out (design 10.6 fallback), label mode %s. Training data: crawler A links of the other languages. Eval sets: A (crawler A links), B (crawler B links)." % mode
    else:
        pairs = load_pairs(a.train)

        def train_fn(lang):
            return pairs
        note = "Train file: %s (%d pairs), label mode %s." % (a.train, len(pairs), mode)
    with tempfile.TemporaryDirectory(dir=a.workdir) as wd:
        res = run_ablation(train_fn, eval_sets, mode, panel, wd, tuple(a.fsets), hyper, a.thread)
    note += " Hyperparameters: %s. Positive = target label equals crawl language and conf >= %.1f." % (
        json.dumps(hyper), LID_THRESHOLD)
    with open(a.out_json, "w") as f:
        json.dump(dict(mode=mode, hyper=hyper, eval_stats=stats, results=res), f, indent=1)
    with open(a.out_md, "w") as f:
        f.write(render_md(res, stats, a.title, note))
    return 0


if __name__ == "__main__":
    sys.exit(main())
