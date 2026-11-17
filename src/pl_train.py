"""Training data of the per-language fastText scorer (arm 6 PL, design 6.4, 7.3, 8.2, 8.3).

Pure helpers (tested in tests/test_pl_arm.py):
  - store_sites: the sites of all hosts in a test-bed store (sampled owners and one-hop pages).
  - pl_class: class of one CC pair. L if the target has GlotLID label L with conf >= 0.7, else the target
    label (conf >= 0.7) or `other`. The model is multiclass; the score is P(__label__L) (design 7.3).
  - select_pairs: host rule of design 8.3. Keep a pair only if
      1. no source or target site is a site of the store of L (test host: sampled or one-hop), and
      2. no source or target site is a test-bed site of the host split of L (data/host_split/<L>.tsv), and
      3. if the split has training sites: the source site is a training site.
    A site is the host without `www.`/`m.` (src.host_split.site).
  - train_lines: fastText lines (feature set F2, src.features), seeded shuffle (seed 0).
"""
import json
import os
import random
import sqlite3
from urllib.parse import urlsplit

from src.features import build_features
from src.host_split import site

FSET = 2
CONF_MIN = 0.7


def host_of(url):
    try:
        return (urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return ""


def store_sites(sqlite_path):
    """Sites of the URLs (requested and final) of all stored rows (kind site and onehop)."""
    con = sqlite3.connect("file:%s?mode=ro" % sqlite_path, uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(pages)")]
    sel = ", ".join(c for c in ("url", "final_url") if c in cols)
    out = set()
    for row in con.execute("SELECT %s FROM pages" % sel):
        for u in row:
            s = site(host_of(u))
            if s:
                out.add(s)
    con.close()
    return out


def pl_class(rec, lang, conf_min=CONF_MIN):
    lab, conf = rec.get("label"), rec.get("lid_conf") or 0
    if lab == lang and conf >= conf_min:
        return lang
    if lab and lab != lang and conf >= conf_min:
        return lab
    return "other"


def select_pairs(recs, lang, store, test_sites=frozenset(), train_sites=None):
    """Recs: iterable of CC pair dicts. Returns (kept list, stats dict)."""
    st = dict(pairs=0, kept=0, positives_kept=0, drop_store=0, drop_test_split=0, drop_not_train=0)
    kept = []
    for r in recs:
        st["pairs"] += 1
        s, d = site(host_of(r.get("src_url"))), site(host_of(r.get("dst_url") or r.get("url")))
        if s in store or d in store:
            st["drop_store"] += 1
            continue
        if s in test_sites or d in test_sites:
            st["drop_test_split"] += 1
            continue
        if train_sites and s not in train_sites:
            st["drop_not_train"] += 1
            continue
        kept.append(r)
        st["kept"] += 1
        st["positives_kept"] += pl_class(r, lang) == lang
    st["sites_with_positives"] = len({site(host_of(r.get("src_url"))) for r in kept if pl_class(r, lang) == lang})
    return kept, st


def train_lines(recs, lang, seed=0):
    lines = ["__label__%s %s" % (pl_class(r, lang), build_features(r, FSET).replace("\n", " ")) for r in recs]
    random.Random(seed).shuffle(lines)
    return lines


def model_path(model_dir, lang):
    return os.path.join(model_dir, "pl_%s_F2.bin" % lang)


def read_meta(model_dir, lang):
    p = model_path(model_dir, lang) + ".json"
    return json.load(open(p)) if os.path.exists(p) else None
