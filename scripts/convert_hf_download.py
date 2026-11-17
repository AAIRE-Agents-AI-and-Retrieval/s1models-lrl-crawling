#!/usr/bin/env python3
"""Convert one language of GlotCrawl-60 (Hugging Face layout) to the layout of the replay code.

Input:  <hf-root>/{pages,links,robots,onehop,seeds,label_info}/<split>/<lang>.parquet
Output: <out>/<lang>/{pages,links,robots,onehop}.parquet, seeds.txt, site_info.json, meta.json
Then run: python scripts/replay.py --release-dir <out> --lang <lang> ...

Needs only pyarrow. Licence: MIT (LICENSE).
"""
import argparse
import os
import sys


def convert(hf_root, split, lang, out):
    import pyarrow.parquet as pq
    d = os.path.join(out, lang)
    os.makedirs(d, exist_ok=True)

    def src(part):
        return os.path.join(hf_root, part, split, lang + ".parquet")

    for part in ("pages", "links", "robots", "onehop"):
        if os.path.exists(src(part)):
            t = pq.read_table(src(part))
            t = t.drop_columns(["label"]) if "label" in t.column_names else t
            # The replay reads pages in row-id order and links sorted by (rid, pos).
            t = t.sort_by("rid") if part == "pages" else t.sort_by([("rid", "ascending"), ("pos", "ascending")]) \
                if part == "links" else t
            pq.write_table(t, os.path.join(d, part + ".parquet"), compression="zstd")
        elif part in ("pages", "links", "robots"):
            raise SystemExit("missing %s" % src(part))
    if os.path.exists(src("seeds")):
        t = pq.read_table(src("seeds")).sort_by("pos")
        with open(os.path.join(d, "seeds.txt"), "w", encoding="utf-8") as f:
            f.write("".join(u + "\n" for u in t.column("url").to_pylist()))
    if os.path.exists(src("label_info")):
        r = pq.read_table(src("label_info")).to_pylist()[0]
        for col, fn in (("site_info", "site_info.json"), ("export_meta", "meta.json")):
            if r.get(col):
                with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
                    f.write(r[col])
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-root", required=True, help="local folder with the downloaded dataset files")
    ap.add_argument("--split", required=True, choices=("dev", "test"))
    ap.add_argument("--lang", required=True, action="append", help="label, e.g. lld_Latn (repeat for more)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for lang in a.lang:
        print(convert(a.hf_root, a.split, lang, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
