"""Site key and site-average precision (design 11.6).

Site-AP ranks links only against other links of the same website. The site share of positives
cancels out. Each site has equal weight.
"""
import os
import re
from urllib.parse import urlsplit

import numpy as np

from src.ablation import average_precision, bootstrap_ci

CODES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "iso639_codes.txt")
_TAG = re.compile(r"^([a-z]{2,3})(?:[-_]([a-z]{2}|[0-9]{3}|[a-z]{4}))?$", re.I)  # region or script part
_codes = None

MIN_LINKS, MIN_POS, MIN_NEG, MIN_SITES = 5, 1, 1, 3


def lang_codes():
    """Set of ISO 639-1 and ISO 639-3 (also 639-2 B) codes from config/iso639_codes.txt."""
    global _codes
    if _codes is None:
        with open(CODES_FILE, encoding="utf-8") as f:
            _codes = {x.strip() for x in f if x.strip() and not x.startswith("#")}
    return _codes


def lang_tag(segment):
    """Normalized language tag (lower case, "-") of a path segment, or None."""
    m = _TAG.match(segment or "")
    if not m or m.group(1).lower() not in lang_codes():
        return None
    return m.group(1).lower() + ("-" + m.group(2).lower() if m.group(2) else "")


def _host_parts(url):
    sp = urlsplit(url)
    h = (sp.hostname or "").lower()
    h = h[4:] if h.startswith("www.") else h
    parts = [p for p in sp.path.split("/") if p]
    return h, (lang_tag(parts[0]) if parts else None)


def multi_tag_hosts(urls):
    """Hosts with >= 2 distinct language tags in the first path segment of the given URLs."""
    tags = {}
    for u in urls:
        h, t = _host_parts(u)
        if t:
            tags.setdefault(h, set()).add(t)
    return {h for h, t in tags.items() if len(t) >= 2}


def site_key(url, multi_hosts=frozenset()):
    """Host (lower case, no leading www.) plus a language tag in the first path segment.
    A 2-letter code always counts. A 3-letter code counts only on a host in multi_hosts,
    because many path words (api, tag, job, ads) are also ISO 639-3 codes."""
    h, tag = _host_parts(url)
    if tag and len(tag.split("-")[0]) == 3 and h not in multi_hosts:
        tag = None
    return h + "/" + tag if tag else h


def group_by_site(recs):
    """{site key of the source page: [record indices]}. The language-switch hosts come from
    the source and target URLs of the same records."""
    multi = multi_tag_hosts([u for r in recs for u in (r.get("src_url"), r.get("dst_url") or r.get("url")) if u])
    g = {}
    for i, r in enumerate(recs):
        g.setdefault(site_key(r["src_url"], multi), []).append(i)
    return g


def site_ap_lang(scores, recs, min_links=MIN_LINKS):
    """Site-AP of one language. Returns a dict with the eligible-site counts and the means."""
    s = np.asarray(scores, dtype=float) if scores is not None else None
    y = np.array([r["y"] for r in recs], dtype=int)
    aps, rands, n_el_links, n_sites = [], [], 0, 0
    for idx in group_by_site(recs).values():
        n_sites += 1
        yy = y[idx]
        npos = int(yy.sum())
        if len(idx) < min_links or npos < MIN_POS or len(idx) - npos < MIN_NEG:
            continue
        aps.append(average_precision(s[idx], yy) if s is not None else float("nan"))
        rands.append(npos / len(idx))
        n_el_links += len(idx)
    return dict(n_links=len(y), n_sites=n_sites, n_elig_sites=len(aps), n_elig_links=n_el_links,
                site_ap=float(np.mean(aps)) if aps else float("nan"),
                site_random=float(np.mean(rands)) if rands else float("nan"))


def macro_site_ap(per_lang, min_sites=MIN_SITES):
    """Macro site-AP, macro random and 95% CI over the languages with >= min_sites eligible sites."""
    v = [m for m in per_lang.values() if m["n_elig_sites"] >= min_sites]
    mean, lo, hi = bootstrap_ci([m["site_ap"] for m in v])
    return dict(k_valid=len(v), k_total=len(per_lang), site_ap=mean, ci_lo=lo, ci_hi=hi,
                site_random=float(np.mean([m["site_random"] for m in v])) if v else float("nan"))
