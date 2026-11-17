"""The budget pilot step 3: label each stored page (design 5.4).

python scripts/build_needs_live_web/label_pages.py --lang bre_Latn [--lang ...] --store-dir .../e34/store [--procs 4]

For each row with a body and status < 400: decode as the crawler does, trafilatura.extract,
GlotLID (src.lid.predict), text_len and text_sha1 as in LoopCrawler._analyze.
For every row: pf_blocklist (design 5.4 step 1, substring rule) and pf_ccbot (step 2, from the
stored robots.txt of scheme://netloc; non-2xx or no robots.txt = not blocked).
"""
import argparse
import gzip
import json
import os
import sqlite3
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, next(p for p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
     if os.path.isdir(os.path.join(p, "src"))))  # repo root; the release: also from scripts/<subdir>/
from src import lid as lidmod  # noqa
from src.loop_crawler import load_config  # noqa
from src.postfilter import DEFAULT_BLOCKLIST, ccbot_blocked_from_text, load_blocklist  # noqa
from src.store import decode_body, sha1_text, site_key, store_path  # noqa


def extract(item):
    url, headers, blob = item
    import trafilatura
    try:
        html = decode_body(gzip.decompress(blob), json.loads(headers or "[]"))
        return url, trafilatura.extract(html)
    except Exception:
        return url, None


def label_store(path, model, pool, domains):
    con = sqlite3.connect(path)
    t0 = time.time()
    robots = {r[0]: (r[1], r[2]) for r in con.execute("SELECT site, status, text FROM robots")}

    def ccbot(url):
        hit = robots.get(site_key(url))
        if hit and hit[0] is not None and 200 <= hit[0] < 300:
            return int(ccbot_blocked_from_text(hit[1] or ""))
        return 0

    urls = [r[0] for r in con.execute("SELECT url FROM pages")]
    con.executemany("UPDATE pages SET pf_blocklist = ?, pf_ccbot = ? WHERE url = ?",
                    [(int(any(d in u for d in domains)), ccbot(u), u) for u in urls])
    con.commit()
    q = "FROM pages WHERE body IS NOT NULL AND status < 400 AND labeled = 0"
    total = con.execute("SELECT count(*) " + q).fetchone()[0]
    n = 0
    while True:  # batches keep the bodies of at most 2000 rows in memory
        todo = con.execute("SELECT url, headers, body " + q + " ORDER BY rowid LIMIT 2000").fetchall()
        if not todo:
            break
        for url, text in pool.imap_unordered(extract, todo, chunksize=8):
            if text:
                lab, conf = lidmod.predict(model, text)
                con.execute("UPDATE pages SET text_len=?, text_sha1=?, lid_label=?, lid_conf=?, labeled=1"
                            " WHERE url=?", (len(text), sha1_text(text), lab, conf, url))
            else:
                con.execute("UPDATE pages SET labeled=1 WHERE url=?", (url,))
            n += 1
        con.commit()
        print(path, n, "of", total, round(time.time() - t0), "s", flush=True)
    con.close()
    return {"rows": len(urls), "labeled_now": n, "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", action="append", required=True)
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    cfg = load_config()
    domains = load_blocklist(DEFAULT_BLOCKLIST)
    # Fork the workers before the 1.7 GB model is loaded (they only run trafilatura).
    pool = Pool(a.procs)
    model = lidmod.load_model(cfg["glotlid_model_path"])
    out = {}
    for l in a.lang:
        out[l] = label_store(store_path(a.store_dir, l), model, pool, domains)
        print(l, out[l], flush=True)
    pool.close()
    pool.join()
    p = os.path.join(a.store_dir, "label_info.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    for l, v in out.items():  # keep earlier passes (a label can be labeled in more than one pass)
        prev = old.get(l, [])
        old[l] = (prev if isinstance(prev, list) else [prev]) + [v]
    with open(p, "w") as f:
        json.dump(old, f, indent=1)


if __name__ == "__main__":
    main()
