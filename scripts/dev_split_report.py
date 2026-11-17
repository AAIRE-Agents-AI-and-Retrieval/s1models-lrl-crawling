"""Dev split of GlotCrawl-60. Shared-host list, dev/test one-hop overlap and the report of the 20 dev stores.

    python scripts/dev_split_report.py shared --out results/dev_split_shared_hosts.tsv
    python scripts/dev_split_report.py old --src <dev batch 1 result file> --sample data/dev_split/batch1/sample.json \
        --out results/dev_split_runs/batch1.json   # and the same for dev batch 2 (data/dev_split/batch2/sample.json)
    python scripts/dev_split_report.py report --summary results/dev_split_runs/batch3_<host>.json ... (one per run host) \
        --summary results/dev_split_runs/batch1.json --summary results/dev_split_runs/batch2.json \
        --scan-dev results/dev_split_runs/scan_<host>.json ... --scan-test results/dev_split_runs/scan_test_<host>.json ... \
        --old-scan results/dev_split_runs/old_batch1.json --old-scan results/dev_split_runs/old_batch2.json --out results/dev_split
The public release ships one merged summary file (results/dev_split_runs/batch3.json) without run hosts.

Inputs: data/dev_split/batch3/sample.json (14 new labels), data/dev_split/batch1/sample.json and data/dev_split/batch2/sample.json (6 old dev labels),
data/test_split/sample.json (40 test labels), host files of `the store summary script (not shipped) host` and of `scripts/dev_split_scan.py`.
"""
import argparse
import csv
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OLD = {"bre_Latn": "batch1", "ike_Cans": "batch1", "chv_Cyrl": "batch1", "mak_Latn": "batch2", "wsg_Telu": "batch2",
       "xmf_Geor": "batch2"}


def norm(h):
    h = h.lower().split(":")[0]
    for p in ("www.", "m."):
        if h.startswith(p):
            h = h[len(p):]
    return h


def kind(a, b, site):
    """'exact', 'parent' (one host is a subdomain of the other), 'site' (same registrable site) or None."""
    na, nb = norm(a), norm(b)
    if na == nb:
        return "exact"
    if na.endswith("." + nb) or nb.endswith("." + na):
        return "parent"
    if site(a) == site(b):
        return "site"
    return None


def load_samples(root=ROOT):
    dev = {}
    for p in ("data/dev_split/batch1/sample.json", "data/dev_split/batch2/sample.json", "data/dev_split/batch3/sample.json"):
        dev.update(json.load(open(os.path.join(root, p)))["labels"])
    test = json.load(open(os.path.join(root, "data/test_split/sample.json")))["labels"]
    return dev, test


def shared_hosts(dev, test, site):
    """Rows (dev_label, dev_host, test_labels, test_hosts, kind); one row per dev label and dev host."""
    rows = []
    for l in sorted(dev):
        for h in sorted({s["host"] for s in dev[l]["sampled"]}):
            hit = {}
            for t in sorted(test):
                for th in sorted({s["host"] for s in test[t]["sampled"]}):
                    k = kind(h, th, site)
                    if k:
                        hit.setdefault(k, []).append((t, th))
            for k in ("exact", "parent", "site"):
                if k in hit:
                    rows.append((l, h, sorted({t for t, _ in hit[k]}), sorted({th for _, th in hit[k]}), k))
    return rows


def write_shared(rows, path):
    with open(path, "w") as f:
        f.write("dev_label\tdev_host\ttest_labels\ttest_hosts\tkind\n")
        for l, h, ts, ths, k in rows:
            f.write("%s\t%s\t%s\t%s\t%s\n" % (l, h, ",".join(ts), ",".join(ths), k))


def onehop_overlap(dev_nets, test_nets):
    """Dev_nets: {label: [netloc]}, test_nets: {label: [netloc]}. Per dev label: netlocs, netlocs also in a test
    store (after www./m. strip), share, and the number of test labels that share at least one."""
    tn = {}
    for t, ns in test_nets.items():
        for n in ns:
            tn.setdefault(norm(n), set()).add(t)
    out = {}
    for l, ns in sorted(dev_nets.items()):
        mine = {norm(n) for n in ns}
        sh = {n for n in mine if n in tn}
        out[l] = {"netlocs": len(mine), "shared": len(sh), "share": round(len(sh) / len(mine), 4) if mine else 0.0,
                  "test_labels": len(set().union(*[tn[n] for n in sh])) if sh else 0}
    allsh = set().union(*[{norm(n) for n in ns} for ns in dev_nets.values()]) & set(tn) if dev_nets else set()
    alldev = set().union(*[{norm(n) for n in ns} for ns in dev_nets.values()]) if dev_nets else set()
    return out, {"dev_netlocs": len(alldev), "shared": len(allsh),
                 "share": round(len(allsh) / len(alldev), 4) if alldev else 0.0}


def hours(a, b):
    from datetime import datetime
    if not a or not b:
        return None
    f = "%Y-%m-%dT%H:%M:%SZ"
    return round((datetime.strptime(b, f) - datetime.strptime(a, f)).total_seconds() / 3600, 2)


def label_row(l, v, scan, old_exp=None):
    st = v["store"]
    jobs = (scan or {}).get("jobs", {})
    row = {"label": l}
    if v.get("host"):  # the run host; the public release has none
        row["host"] = v["host"]
    row.update({
        "source": old_exp if old_exp else "batch3",
        "sampled_hosts": v["sampled_sites"], "seeds": v["seeds"], "glotcc_hosts": v["glotcc_hosts"],
        "site_pages": st["site"]["rows"], "onehop_pages": st["onehop"]["rows"], "stored_pages": v["stored_pages"],
        "N_L": v["N_L"], "B_L": math.ceil(0.1 * v["N_L"]), "V_B": v["V_B"], "digest": v["B"]["digest"],
        "store_gb": round(st["file_bytes"] / 1e9, 3),
        "site_h": round(v["site_phase"]["seconds"] / 3600, 2) if v["site_phase"].get("seconds") else None,
        "label_min": round(sum(x["seconds"] for x in v["label_phase"] or []) / 60, 1) if v.get("label_phase") else None,
        "replay_min": round(v["B"]["seconds"] / 60, 1) if v["B"].get("seconds") else None,
        "wall_h": hours(jobs.get("site_start"), jobs.get("replay_end")),
        "onehop_selected": (scan or {}).get("onehop_selected"), "onehop_missing": (scan or {}).get("onehop_missing"),
        "onehop_lost": (scan or {}).get("onehop_lost"), "onehop_lost_netlocs": (scan or {}).get("onehop_lost_netlocs"),
        "onehop_error_lines": (scan or {}).get("onehop_error_lines"),
    })
    return row


def md(res, shared_rows):
    L = res["labels"]
    hosts = any(r.get("host") for r in L.values())  # column Host only if the rows name a run host
    out = ["# dev-snapshots: test-bed stores of the 20 dev labels (GlotCrawl-60 dev split)", "",
           "Card D35 A. The 14 new stores use the test bed build code and settings: sample seed 34, up to 8 hosts per bin,"
           " 3 seeds per host; site cap 2,000, raise 10,000; one-hop 25 per netloc; one GlotLID label pass;"
           " chmod a-w; arm B replay (share 0.1, closed graph, tag r1). Six stores exist from dev batch 1 (bre, ike, chv) and"
           " dev batch 2 (mak, wsg, xmf). They have the same settings and stay unchanged (lead decision 3a).", "",
           "N_L = site pages with status 2xx. B_L = ceil(0.1 N_L). V = V of plain (arm B) at share 0.1.", "",
           "| Label | Source |%s Sampled hosts | Site pages | One-hop pages | N_L | B_L | V plain | Store GB |"
           " Site h | Wall h |" % (" Host |" if hosts else ""), "|---|---|" + "---|" * (10 + bool(hosts))]
    f = lambda x, p="%s": (p % x) if x is not None else "n/a"  # noqa
    for l, r in L.items():
        out.append("| %s | %s |%s %d | %d | %d | %d | %d | %s | %.2f | %s | %s |" % (
            l, r["source"], (" %s |" % r.get("host")) if hosts else "", r["sampled_hosts"], r["site_pages"],
            r["onehop_pages"], r["N_L"], r["B_L"], f(r["V_B"]), r["store_gb"], f(r["site_h"]), f(r["wall_h"])))
    t = res["totals"]
    out += ["", "Totals (20 labels): N_L %d, stored pages %d, store size %.1f GB. New (14 labels): %.1f GB,"
            " wall time of the build %s h." % (t["N_L"], t["stored_pages"], t["store_gb"], t["new_store_gb"],
                                               f(t.get("new_wall_h"))), ""]
    out += ["## One-hop losses of the old stores", "",
            "dev batch 1 and dev batch 2 ran before the fd fix (4a27a11) and had no repair pass. Some selected one-hop URLs are not"
            " in the store. N_L does not change (it counts site rows only). The stores stay as they are.", "",
            "Lost = selected one-hop URLs without a row on a netloc with an \"onehop error\" log line. Without a row"
            " (all) also counts URLs that robots.txt blocks (no row by design).", "",
            "| Label | Source | One-hop pages | URLs selected | Without a row (all) | Lost | Lost netlocs |"
            " Error log lines |", "|---|---|---|---|---|---|---|---|"]
    for l, r in L.items():
        if r["source"] != "batch3":
            out.append("| %s | %s | %d | %s | %s | %s | %s | %s |" % (
                l, r["source"], r["onehop_pages"], f(r["onehop_selected"]), f(r["onehop_missing"]),
                f(r["onehop_lost"]), f(r["onehop_lost_netlocs"]), f(r["onehop_error_lines"])))
    for e, n in sorted(res.get("old_error_lines_total", {}).items()):
        out.append("")
        out.append("%s one-hop log: %d error lines in total (one line per netloc that failed)." % (e.upper(), n))
    new_miss = {l: r["onehop_lost"] for l, r in L.items() if r["source"] == "batch3" and r["onehop_lost"]}
    out += ["", "New stores: " + ("lost one-hop URLs after the build: " + ", ".join(
        "%s %d" % kv for kv in new_miss.items()) if new_miss else "no lost one-hop URLs") + ".", ""]
    no_hop = [l for l, r in L.items() if not r["onehop_selected"] and r["source"] == "batch3"]
    if no_hop:
        out += ["New stores with no one-hop candidates (no link from a site page to a host outside the sample): %s." % (
            ", ".join(no_hop)), ""]
    kinds = {}
    for row in shared_rows:
        kinds[row[4]] = kinds.get(row[4], 0) + 1
    by_label = {}
    for row in shared_rows:
        by_label.setdefault(row[0], []).append(row)
    out += ["## Shared hosts between dev and test (lead decision 2A)", "",
            "The dev sample uses the test bed rule without change. So some sampled dev hosts are also sampled hosts of"
            " test stores. Full list: `results/dev_split_shared_hosts.tsv` (%d rows: %s)." % (
                len(shared_rows), ", ".join("%s %d" % kv for kv in sorted(kinds.items()))), "",
            "| Dev label | Shared hosts (kind: test labels) |", "|---|---|"]
    for l, rows in sorted(by_label.items()):
        out.append("| %s | %s |" % (l, "; ".join("%s (%s: %s)" % (h, k, ", ".join(ts)) for _, h, ts, _, k in rows)))
    ov, tot = res["onehop_overlap"], res["onehop_overlap_total"]
    out += ["", "One-hop netlocs: %d distinct netlocs in the 20 dev stores; %d (%.1f%%) are also one-hop netlocs of"
            " a test store." % (tot["dev_netlocs"], tot["shared"], 100 * tot["share"]), "",
            "| Dev label | One-hop netlocs | Also in a test store | Share | Test labels |", "|---|---|---|---|---|"]
    for l, v in ov.items():
        out.append("| %s | %d | %d | %.3f | %d |" % (l, v["netlocs"], v["shared"], v["share"], v["test_labels"]))
    out += ["", "The dev stores are not training data of the released model. Training used the first crawler runs live links with the"
            " the final zero-shot model host rule (rows with a test seed host are dropped). The dev stores are for tuning and checks only.",
            "", "Sources: `results/dev_split_runs/` (host files of `the store summary script (not shipped) host` and"
            " `scripts/dev_split_scan.py`)."]
    return "\n".join(out) + "\n"


def old_host_file(src, sample, host=None):
    """Convert a committed dev batch 1 or dev batch 2 result file to the host-file format of the store summary script (not shipped).
    dev batch 1 keeps the replay result in a 'runs' list (rows of dev batch 1 store and of the older the budget pilot store; only the
    dev batch 1 store rows count); dev batch 2 keeps it per label."""
    runs = {r["lang"]: r for r in src.get("runs", []) if r.get("arm") == "B" and r.get("share") == 0.1
            and r.get("store", "e44store") == "e44store" and r["run"].startswith("B_seed_cg_s0.1_w1_r1/")}
    out = {"host": host, "labels": {}} if host else {"labels": {}}
    for l, v in src["labels"].items():
        st = v["store"]
        if l in runs:
            r = runs[l]
            n_l, v_b = r["N_L"], r["V_at_share"]["0.1"]
            b = {k: r.get(k) for k in ("fetches", "boundary_rate", "V_final", "seconds", "digest")}
        else:
            n_l, v_b, b = v["N_L"], v["V_B"], v["B"]
        s = sample[l]
        out["labels"][l] = dict({"host": host} if host else {}, **{
            "sampled_sites": len(s["sampled"]), "glotcc_hosts": s["hosts"], "seeds": s["n_seeds"],
            "site_phase": {"seconds": v["site_phase"].get("seconds")}, "onehop_phase": v.get("onehop_phase"),
            "label_phase": src.get("label_phase", {}).get(l), "store": st,
            "stored_pages": st["site"]["rows"] + st["onehop"]["rows"], "N_L": n_l,
            "budget": math.ceil(0.1 * n_l), "B": b, "V_B": v_b})
    return out


def report(summaries, scans_dev, scans_test, old_scans):
    labels = {}
    for p in summaries:
        labels.update(json.load(open(p))["labels"])
    scan = {}
    for p in scans_dev + old_scans:
        scan.update(json.load(open(p))["labels"])
    test_nets = {}
    for p in scans_test:
        for t, v in json.load(open(p))["labels"].items():
            test_nets[t] = v["onehop_netlocs"]
    old_tot = {}
    for p in old_scans:
        d = json.load(open(p))
        e = OLD[next(iter(d["labels"]))]
        old_tot[e] = d["error_lines_total"]
    rows = {l: label_row(l, labels[l], scan.get(l), OLD.get(l)) for l in sorted(labels)}
    ov, tot = onehop_overlap({l: scan[l]["onehop_netlocs"] for l in rows if l in scan}, test_nets)
    new = [r for r in rows.values() if r["source"] == "batch3"]
    starts = [scan[r["label"]].get("jobs", {}).get("site_start") for r in new if r["label"] in scan]
    ends = [scan[r["label"]].get("jobs", {}).get("replay_end") for r in new if r["label"] in scan]
    totals = {"labels": len(rows), "N_L": sum(r["N_L"] for r in rows.values()),
              "stored_pages": sum(r["stored_pages"] for r in rows.values()),
              "store_gb": round(sum(r["store_gb"] for r in rows.values()), 2),
              "new_store_gb": round(sum(r["store_gb"] for r in new), 2),
              "new_wall_h": hours(min(starts), max(ends)) if new and all(starts) and all(ends) else None}
    return {"labels": rows, "totals": totals, "onehop_overlap": ov, "onehop_overlap_total": tot,
            "old_error_lines_total": old_tot}


def main(argv=None):
    from src.host_split import site
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("shared")
    s.add_argument("--out", required=True)
    o = sp.add_parser("old", help="host file of an old store set from its committed result file")
    o.add_argument("--src", required=True)
    o.add_argument("--sample", required=True)
    o.add_argument("--host", default=None, help="run host name to record (optional)")
    o.add_argument("--out", required=True)
    r = sp.add_parser("report")
    r.add_argument("--summary", action="append", required=True)
    r.add_argument("--scan-dev", nargs="+", required=True)
    r.add_argument("--scan-test", nargs="+", required=True)
    r.add_argument("--old-scan", action="append", required=True)
    r.add_argument("--shared", default=os.path.join(ROOT, "results", "dev_split_shared_hosts.tsv"))
    r.add_argument("--out", required=True, help="path without suffix; writes .json and .md")
    a = ap.parse_args(argv)
    if a.cmd == "old":
        res = old_host_file(json.load(open(a.src)), json.load(open(a.sample))["labels"], a.host)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        for l, v in res["labels"].items():
            print(l, v["N_L"], v["budget"], v["V_B"], v["store"]["file_bytes"])
        return
    dev, test = load_samples()
    rows = shared_hosts(dev, test, site)
    if a.cmd == "shared":
        write_shared(rows, a.out)
        print(len(rows), "rows")
        return
    res = report(a.summary, a.scan_dev, a.scan_test, a.old_scan)
    res["shared_hosts"] = [{"dev_label": l, "dev_host": h, "test_labels": ts, "test_hosts": ths, "kind": k}
                           for l, h, ts, ths, k in rows]
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(a.out + ".md", "w") as f:
        f.write(md(res, rows))
    print(md(res, rows))


if __name__ == "__main__":
    main()
