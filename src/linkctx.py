"""Link extraction with anchor/context/attrs (design 10.3). Used by crawler and CC code."""
import re
from bisect import bisect_right
from urllib.parse import urljoin
from bs4 import BeautifulSoup, Comment

BLOCKS = ["p", "li", "td", "div", "section", "article", "nav", "header", "footer"]
CTX_CHARS = 200
ATTR_KEYS = ("hreflang", "lang", "rel", "title")
_WS = re.compile(r"\s+")
_SKIP = {"script", "style", "noscript", "template"}


def _clean(s):
    return _WS.sub(" ", s).strip()


def _visible(node):
    return not isinstance(node, Comment) and not any(p.name in _SKIP for p in node.parents)


def _canon(tag, table):
    """Integer id of the structure of a tag: equal ids <=> bs4 Tag.__eq__ is true."""
    kids = tuple(("s", str(c)) if isinstance(c, str) else _canon(c, table) for c in tag.contents)
    attrs = frozenset((k, ("l", tuple(v)) if isinstance(v, list) else v) for k, v in tag.attrs.items())
    return table.setdefault((tag.name, attrs, kids), len(table))


def _block_index(block):
    """One pass over a block (cached per block by the caller).
    Returns: the visible strings in document order; for each <a> its slot
    (start, end, class id) in that list; for each class the sorted slot bounds.
    The old code dropped every string inside any <a> that is == to the anchor
    (Tag.__eq__ is structural), so the slots of equal anchors are skipped too."""
    strs, pos = [], {}
    for node in block.descendants:
        if isinstance(node, str):
            if _visible(node):
                strs.append(str(node))
        elif node.name == "a":
            pos[id(node)] = len(strs)
    table, classes, slot = {}, {}, {}
    for t in block.find_all("a"):
        start = pos[id(t)]
        end = start + sum(1 for n in t.descendants if isinstance(n, str) and _visible(n))
        key = _canon(t, table)
        slot[id(t)] = (start, end, key)
        classes.setdefault(key, []).append((start, end))
    skip = {}
    for key, rng in classes.items():
        rng.sort()
        skip[key] = ([r[0] for r in rng], [r[1] for r in rng])
    return strs, slot, skip


def _walk(strs, skip, i, step):
    """Yield strings from index i in direction step (+1 or -1), jumping over skipped slots."""
    starts, ends = skip
    n = len(strs)
    while 0 <= i < n:
        k = bisect_right(starts, i) - 1
        if k >= 0 and ends[k] > i:
            i = starts[k] - 1 if step < 0 else ends[k]
            continue
        yield strs[i]
        i += step


def _collect(gen, reverse):
    """Take strings from gen until the cleaned text surely has more than CTX_CHARS chars."""
    got, have = [], 0
    for x in gen:
        got.append(x)
        have += len(_clean(x))  # lower bound of the cleaned length of the join
        if have > CTX_CHARS:
            break
    if reverse:
        got.reverse()
    return _clean(" ".join(got))


def anchor_context(a, soup, _cache=None):
    """Per-anchor part of design 10.3: anchor, ctx_left, ctx_right, attrs.
    Pass one dict as _cache for all anchors of one page to get linear run time."""
    block = a.find_parent(BLOCKS)
    if block is None:  # an <a> outside <body> (malformed HTML, e.g. in <head>) is not in soup.body
        body = soup.body
        block = body if body is not None and any(p is body for p in a.parents) else soup
    if _cache is None:
        _cache = {}
    idx = _cache.get(id(block))
    if idx is None:
        idx = _cache[id(block)] = (_block_index(block), block)  # keep block alive: id() stays unique
    (strs, slot, skip), _ = idx
    start, end, key = slot[id(a)]
    sk = skip[key]
    attrs = {}
    for k in ATTR_KEYS:
        v = a.get(k)
        if v:
            attrs[k] = " ".join(v) if isinstance(v, list) else v
    return {
        "anchor": _clean(a.get_text(" ")),
        "ctx_left": _collect(_walk(strs, sk, start - 1, -1), True)[-CTX_CHARS:],
        "ctx_right": _collect(_walk(strs, sk, end, 1), False)[:CTX_CHARS],
        "attrs": attrs,
    }


def extract_links(html, base_url):
    """Return a list of dicts: dst_url, anchor, ctx_left, ctx_right, attrs.
    One entry per <a href>; non-http(s) targets are skipped. Fragments are kept
    (normalize with urlnorm later). Scope filtering is the caller's job."""
    # Same parser order and plain urljoin as GlotWeb get_links (design v1 7.1; design 6.1 step 5); <base> is ignored.
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        soup = BeautifulSoup(html, "lxml")
    out, cache = [], {}
    for a in soup.find_all("a", href=True):
        dst = urljoin(base_url, a["href"].strip())
        if not dst.lower().startswith(("http://", "https://")):
            continue
        out.append({"dst_url": dst, **anchor_context(a, soup, cache)})
    return out
