"""Train the per-language fastText scorer of one label (arm 6 PL, design 7.3, 8.2, 8.3).

python scripts/train_per_language_scorer.py --label ceb_Latn --pairs-root <DATA>/cc/e43 --store-dir <store dir> \
    --out <model dir> [--split-dir data/host_split] [--thread 1] [--min-pos 1]

Input: the CC link pairs of L, <pairs-root>/<L>/*.pairs.jsonl (test labels with data: cc/e43, already the
training hosts of the host split split; dev labels bre, chv, ike: cc/e13).
Host rule (design 8.3, src/pl_train.py select_pairs): drop each pair whose source or target site is in the
store of L (sampled or one-hop) or in the test-bed half of the split; keep only sources on training sites
when the split file <split-dir>/<L>.tsv exists.
Model: fastText supervised, feature set F2, hyper parameters of design 7.3 (src.ablation.HYPER), seed 0.
Classes: L (target label L, conf >= 0.7), else the target label (conf >= 0.7), else `other` (src/pl_train.py).
Output: <out>/pl_<L>_F2.bin and <out>/pl_<L>_F2.bin.json (counts, sha1, hyper parameters).
Stops with an error if fewer than --min-pos positives stay (the model would have no class L).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.ablation import HYPER  # noqa
from src.host_split import read_split  # noqa
from src.pl_train import FSET, model_path, select_pairs, store_sites, train_lines  # noqa
from src.scorer_data import iter_pairs  # noqa
from src.store import store_path  # noqa


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def train(a):
    import fasttext
    L = a.label
    files = sorted(glob.glob(os.path.join(a.pairs_root, L, "*.pairs.jsonl")))
    if not files:
        raise SystemExit("PL train: no pair files in %s/%s" % (a.pairs_root, L))
    store = store_sites(store_path(a.store_dir, L))
    sp = os.path.join(a.split_dir, L + ".tsv") if a.split_dir else None
    test, tr = read_split(sp) if sp and os.path.exists(sp) else (set(), None)
    kept, st = select_pairs(iter_pairs(files), L, store, test, tr)
    if st["positives_kept"] < a.min_pos:
        raise SystemExit("PL train %s: %d positives after the host rule (< %d): %s"
                         % (L, st["positives_kept"], a.min_pos, json.dumps(st)))
    lines = train_lines(kept, L)
    del kept
    os.makedirs(a.out, exist_ok=True)
    mp = model_path(a.out, L)
    txt = mp + ".train.txt"
    with open(txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    classes = {}
    for x in lines:
        k = x.split(" ", 1)[0]
        classes[k] = classes.get(k, 0) + 1
    t0 = time.time()
    h = dict(HYPER)
    m = fasttext.train_supervised(input=txt, thread=a.thread, seed=0, verbose=0, **h)
    m.save_model(mp)
    train_sha1 = sha1(txt)
    os.remove(txt)
    meta = dict(label=L, pairs_root=a.pairs_root, pair_files=len(files), store=store_path(a.store_dir, L),
                store_sites=len(store), split_file=sp if sp and os.path.exists(sp) else None,
                split_test_sites=len(test), split_train_sites=len(tr) if tr else None, host_rule=st,
                n_lines=len(lines), classes=dict(sorted(classes.items(), key=lambda kv: -kv[1])),
                fset=FSET, hyper=h, thread=a.thread, train_sha1=train_sha1, sha1=sha1(mp),
                size_bytes=os.path.getsize(mp), train_s=round(time.time() - t0, 1))
    json.dump(meta, open(mp + ".json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("label", "store_sites", "host_rule", "n_lines", "sha1", "train_s")}),
          flush=True)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--pairs-root", required=True)
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-dir", default=os.path.join(ROOT, "data", "host_split"))
    ap.add_argument("--thread", type=int, default=1, help="1 thread: fastText training is deterministic only with 1")
    ap.add_argument("--min-pos", type=int, default=1)
    return train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
