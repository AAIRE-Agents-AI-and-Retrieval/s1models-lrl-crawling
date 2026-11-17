"""Language-blind link features that are relative to the crawl language L (D13 option B).

No token or language identity is a feature. Every feature answers a question about L.
"""
import json
import math
import os
from urllib.parse import urlsplit

from src.siteap import _TAG, lang_codes

ISO3_FILE = "/usr/share/iso-codes/json/iso_639-3.json"
_SLD = {"co", "com", "org", "net", "gov", "edu", "ac", "or", "ne", "go"}
_alias_cache = None

FEATURES = [
    "a_pL", "a_logrank", "a_top1_is_L", "a_top1_p", "a_empty",
    "c_pL", "c_logrank", "c_top1_is_L", "c_top1_p", "c_empty",
    "src_is_L", "src_conf_L", "src_known", "src_conf_any",
    "u_tag_is_L", "u_tag_other2", "u_tag_other3", "u_tag_same_as_src", "u_src_tag_is_L", "u_hreflang_is_L",
    "same_host", "same_regdom", "anchor_len", "anchor_words", "src_n_links",
]
# Feature sets. "v1" is the set of the first zero-shot runs: its last feature `src_n_links` counts the set-B records of the
# Source page (a record exists only if the crawl later fetched and labeled the target: not known at link time).
# "v2" (default) replaces it with `src_n_extracted`: log1p of the `n_links` of the fetch record of the source page
# (the number of distinct in-scope links that the crawler extracted from the page; known at link time).
FEATURES_V1 = list(FEATURES)
FEATURES_V2 = FEATURES_V1[:-1] + ["src_n_extracted"]
FEATURE_SETS = {"v1": FEATURES_V1, "v2": FEATURES_V2}
DEFAULT_VERSION = "v2"
FEATURES = FEATURES_V2


def l_codes(label, iso3_file=ISO3_FILE):
    """Codes of the language of a GlotLID label: ISO 639-3 (first 3 letters) and ISO 639-1 if one exists."""
    global _alias_cache
    c3 = label[:3].lower()
    if _alias_cache is None:
        _alias_cache = {}
        if os.path.exists(iso3_file):
            for e in json.load(open(iso3_file))["639-3"]:
                if "alpha_2" in e:
                    _alias_cache[e["alpha_3"]] = e["alpha_2"]
    out = {c3}
    if c3 in _alias_cache:
        out.add(_alias_cache[c3])
    return out


def _tag_base(seg):
    m = _TAG.match(seg or "")
    if not m or m.group(1).lower() not in lang_codes():
        return None
    return m.group(1).lower()


def url_tags(url):
    """Language tags (base codes) of a URL: first two path segments and the first subdomain label."""
    sp = urlsplit(url)
    host = (sp.hostname or "").lower()
    labels = host.split(".")
    tags = []
    if len(labels) > 2 and labels[0] != "www":
        t = _tag_base(labels[0])
        if t:
            tags.append(t)
    for seg in [p for p in sp.path.split("/") if p][:2]:
        t = _tag_base(seg)
        if t:
            tags.append(t)
    return tags


def registered_domain(host):
    parts = (host or "").lower().split(".")
    if len(parts) <= 2:
        return ".".join(parts)
    return ".".join(parts[-3:] if parts[-2] in _SLD and len(parts[-1]) == 2 else parts[-2:])


def _host(url):
    h = (urlsplit(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def url_feats(dst_url, src_url, codes, attrs=None):
    dt, st = url_tags(dst_url), url_tags(src_url)
    other = [t for t in dt if t not in codes]
    hl = ((attrs or {}).get("hreflang") or "").lower().replace("_", "-").split("-")[0]
    return dict(
        u_tag_is_L=int(any(t in codes for t in dt)),
        u_tag_other2=int(any(len(t) == 2 for t in other)),
        u_tag_other3=int(any(len(t) == 3 for t in other)),
        u_tag_same_as_src=int(bool(dt) and dt == st),
        u_src_tag_is_L=int(any(t in codes for t in st)),
        u_hreflang_is_L=int(hl in codes),
    )


def lid_feats(prefix, labels, probs, lab):
    """From a GlotLID top-k list (sorted, labels without prefix): P(L), log rank of L, top-1 flags.
    A text without prediction gives <prefix>_empty = 1. L outside the list gets P = 0 and rank k + 1."""
    if not len(labels):
        return {prefix + "_pL": 0.0, prefix + "_logrank": math.log(2), prefix + "_top1_is_L": 0,
                prefix + "_top1_p": 0.0, prefix + "_empty": 1}
    try:
        i = list(labels).index(lab)
        p, rank = float(probs[i]), i + 1
    except ValueError:
        p, rank = 0.0, len(labels) + 1
    return {prefix + "_pL": p, prefix + "_logrank": math.log(rank), prefix + "_top1_is_L": int(rank == 1),
            prefix + "_top1_p": float(probs[0]), prefix + "_empty": 0}


def src_feats(src_label, src_conf, lab, thr=0.7):
    known = src_label is not None
    is_l = known and src_label == lab and (src_conf or 0) >= thr
    return dict(src_is_L=int(is_l), src_conf_L=float(src_conf or 0) if known and src_label == lab else 0.0,
                src_known=int(known), src_conf_any=float(src_conf or 0) if known else 0.0)


def other_feats(rec, n_src_links=None, version=DEFAULT_VERSION):
    """Host, anchor-size and source-size features.
    v2 (default): `src_n_extracted` = log1p(rec["src_n_extracted"]), the `n_links` of the source fetch record.
    It uses link-time data only. v1 (the first zero-shot runs): `src_n_links` = log1p(n_src_links), the number of set-B records of
    the source page (needs the later fetches; kept to reproduce the first zero-shot runs)."""
    a = rec.get("anchor") or ""
    sh, dh = _host(rec["src_url"]), _host(rec["dst_url"])
    d = dict(same_host=int(sh == dh), same_regdom=int(registered_domain(sh) == registered_domain(dh)),
             anchor_len=math.log1p(len(a)), anchor_words=math.log1p(len(a.split())))
    if version == "v1":
        d["src_n_links"] = math.log1p(n_src_links)
    elif version == "v2":
        d["src_n_extracted"] = math.log1p(rec["src_n_extracted"])
    else:
        raise ValueError("unknown feature set: %r" % version)
    return d


def site_ap_multi(recs, scores_by_name, min_links=5):
    """Site-AP (design v1 11.6) of several score vectors on the same records. Groups the sites once.
    Gives the same numbers as src.siteap.site_ap_lang for each score vector."""
    import numpy as np
    from src import siteap as S
    from src.ablation import average_precision
    y = np.array([r["y"] for r in recs], dtype=int)
    groups = S.group_by_site(recs)
    out = {k: [] for k in scores_by_name}
    rands, n_el_links = [], 0
    for idx in groups.values():
        yy = y[idx]
        npos = int(yy.sum())
        if len(idx) < min_links or npos < S.MIN_POS or len(idx) - npos < S.MIN_NEG:
            continue
        rands.append(npos / len(idx))
        n_el_links += len(idx)
        for k, s in scores_by_name.items():
            out[k].append(average_precision(np.asarray(s)[idx], yy))
    base = dict(n_links=len(y), n_sites=len(groups), n_elig_sites=len(rands), n_elig_links=n_el_links,
                site_random=float(np.mean(rands)) if rands else float("nan"))
    return {k: dict(base, site_ap=float(np.mean(v)) if v else float("nan")) for k, v in out.items()}
