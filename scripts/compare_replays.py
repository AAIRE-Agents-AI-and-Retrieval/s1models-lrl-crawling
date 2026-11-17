"""Compare text-free replay runs with the main runs store replay runs (digest of fetches.jsonl, V_final).

python scripts/compare_replays.py --ref ~/lrl-crawl-data/e39/runs --new ~/lrl-crawl-data/e69/runs [--out table.json]
For a digest mismatch it names the first fetch record that differs and the fields that differ.
"""
import argparse
import json
import os


def first_diff(a_path, b_path):
    with open(a_path) as fa, open(b_path) as fb:
        for la, lb in zip(fa, fb):
            ra, rb = json.loads(la), json.loads(lb)
            ra.pop("ts", None)
            rb.pop("ts", None)
            if ra != rb:
                keys = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
                return {"fetch_idx": ra.get("fetch_idx"), "url": ra.get("url"), "fields": keys,
                        "ref": {k: ra.get(k) for k in keys}, "new": {k: rb.get(k) for k in keys}}
    return {"length_differs": True}


def compare(ref, new):
    rows = []
    for arm_dir in sorted(os.listdir(new)):
        d = os.path.join(new, arm_dir)
        if not os.path.isdir(d):
            continue
        for lang in sorted(os.listdir(d)):
            sn = os.path.join(d, lang, "summary.json")
            sr = os.path.join(ref, arm_dir, lang, "summary.json")
            if not os.path.exists(sn):
                continue
            n = json.load(open(sn))
            r = json.load(open(sr)) if os.path.exists(sr) else None
            row = {"label": lang, "arm": n["arm"], "budget": n["budget"], "fetches": n["fetches"],
                   "V_new": n["V_final"], "V_ref": r and r["V_final"], "digest_new": n["digest"],
                   "digest_ref": r and r["digest"], "seconds": n["seconds"]}
            row["digest_equal"] = bool(r) and n["digest"] == r["digest"]
            row["V_equal"] = bool(r) and n["V_final"] == r["V_final"]
            if r and not row["digest_equal"]:
                row["first_diff"] = first_diff(os.path.join(ref, arm_dir, lang, "fetches.jsonl"),
                                               os.path.join(d, lang, "fetches.jsonl"))
            rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rows = compare(a.ref, a.new)
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("digest_")}))
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
    print("digest equal %d/%d, V equal %d/%d" % (sum(r["digest_equal"] for r in rows), len(rows),
                                                 sum(r["V_equal"] for r in rows), len(rows)))


if __name__ == "__main__":
    main()
