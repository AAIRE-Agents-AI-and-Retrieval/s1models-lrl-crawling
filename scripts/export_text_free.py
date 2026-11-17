"""Write and check the text-free release (option (a+), docs/release_plan.md).

python scripts/export_text_free.py export --lang maz_Latn --store-dir ~/lrl-crawl-data/test_split/store \
    --seeds-dir data/test_split/seeds --out ~/lrl-crawl-data/e69/release [--runs-dir ~/lrl-crawl-data/e39/runs]
python scripts/export_text_free.py check --root ~/lrl-crawl-data/e69/release [--json report.json]
python scripts/export_text_free.py sizes --root ~/lrl-crawl-data/e69/release

export reads the store read-only and loads the GlotLID model (anchor and context numbers of the ZS features).
check fails (exit 1) if a file has a forbidden column, a long free-text string or an HTML tag (src.release).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import release as R  # noqa


def cmd_export(a):
    from src import lid as lidmod
    from src.loop_crawler import load_config
    cfg = load_config()
    model = lidmod.load_model(cfg["glotlid_model_path"])
    for lang in a.lang:
        out = os.path.join(a.out, lang)
        sf = os.path.join(a.seeds_dir, lang + ".txt") if a.seeds_dir else None
        meta = R.export_label(os.path.join(a.store_dir, lang + ".sqlite"), out, lang, model, seeds_file=sf,
                              max_pages=a.max_pages)
        if a.runs_dir:
            meta["run_dirs"] = R.export_runs(a.runs_dir, lang, out)
        rep = R.check_release(out)
        meta["check_ok"] = rep["ok"]
        meta["bytes"] = R.dir_size(out)
        json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
        print(json.dumps(meta), flush=True)
        if not rep["ok"]:
            print(json.dumps({k: rep[k] for k in ("forbidden", "long", "html_tag", "bad_files")}))
            sys.exit(1)


def cmd_check(a):
    rep = R.check_release(a.root)
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("ok", "files", "forbidden", "long", "html_tag", "bad_files")}))
    width = max(len(k) for k in rep["columns"]) if rep["columns"] else 0
    for k, v in sorted(rep["columns"].items()):
        print("%-*s max_len %7d  n %d" % (width, k, v["max_len"], v["n"]))
    sys.exit(0 if rep["ok"] else 1)


def cmd_sizes(a):
    tot = {}
    for lang in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, lang)
        if not os.path.isdir(d):
            continue
        row = {"label": lang, "total": R.dir_size(d)}
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            row[f] = R.dir_size(p) if os.path.isdir(p) else os.path.getsize(p)
        for k, v in row.items():
            if k != "label":
                tot[k] = tot.get(k, 0) + v
        print(json.dumps(row))
    print(json.dumps(dict(label="ALL", **tot)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--lang", action="append", required=True)
    e.add_argument("--store-dir", required=True)
    e.add_argument("--seeds-dir")
    e.add_argument("--runs-dir")
    e.add_argument("--out", required=True)
    e.add_argument("--max-pages", type=int, default=None, help="test only: stop after N store rows")
    c = sub.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--json")
    s = sub.add_parser("sizes")
    s.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    {"export": cmd_export, "check": cmd_check, "sizes": cmd_sizes}[a.cmd](a)


if __name__ == "__main__":
    main()
