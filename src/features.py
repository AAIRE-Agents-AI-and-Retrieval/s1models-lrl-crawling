"""Feature strings F1-F4 (design 11.2). Single source for training and crawler C.

A link record is a dict with: dst_url (or url), anchor, ctx_left, ctx_right, attrs,
src_lid_label, src_lid_conf (design 9.3 fields).
"""
import re
from urllib.parse import urlsplit

LID_THRESHOLD = 0.7
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_WS = re.compile(r"\s+")


def url_tokens(url):
    p = urlsplit(url.lower())
    labels = (p.hostname or "").split(".")
    tld = None
    if len(labels) > 1:
        tld = labels[-1]
        labels = labels[:-1]
    toks = []
    for part in labels + [p.path]:
        toks += [t for t in _NON_ALNUM.split(part) if t]
    if tld:
        toks.append("tld_" + tld)
    return toks


def _text(s):
    return _WS.sub(" ", (s or "").lower()).strip()


def _attr_tokens(attrs):
    toks = []
    for k in ("hreflang", "lang", "rel", "title"):
        v = (attrs or {}).get(k)
        if not v:
            continue
        if isinstance(v, (list, tuple)):
            v = " ".join(v)
        if k == "title":
            toks += ["title_" + t for t in _NON_ALNUM.split(v.lower()) if t]
        else:
            toks += ["%s_%s" % (k, t) for t in v.lower().split()]
    return toks


def build_features(rec, fset):
    """Fset in 1..4."""
    url = rec.get("dst_url", rec.get("url"))
    parts = ["__url__ " + " ".join(url_tokens(url))]
    if fset >= 2:
        parts.append("__anchor__ " + _text(rec.get("anchor")))
    if fset >= 3:
        parts.append("__ctx__ " + _text((rec.get("ctx_left") or "") + " " + (rec.get("ctx_right") or "")))
    if fset >= 4:
        lab, conf = rec.get("src_lid_label"), rec.get("src_lid_conf")
        src = "src_" + lab if lab and conf is not None and conf >= LID_THRESHOLD else "src_unk"
        parts.append("__srclang__ " + src)
        parts.append("__attr__ " + " ".join(_attr_tokens(rec.get("attrs"))))
    return " ".join(p.rstrip() for p in parts)
