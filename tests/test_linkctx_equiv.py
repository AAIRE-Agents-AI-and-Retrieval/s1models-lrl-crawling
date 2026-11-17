"""The fast extract_links must give exactly the same output as the old quadratic one."""
import random
import re

from bs4 import BeautifulSoup, Comment
from urllib.parse import urljoin

from src.linkctx import extract_links, BLOCKS, CTX_CHARS, ATTR_KEYS, _clean, _WS

_SKIP = {"script", "style", "noscript", "template"}


# ---- private reference: the old function (before the speed fix), unchanged ----
def _visible(node):
    return not isinstance(node, Comment) and not any(p.name in _SKIP for p in node.parents)


def _old_anchor_context(a, soup):
    """Per-anchor part of design 10.3: anchor, ctx_left, ctx_right, attrs."""
    block = a.find_parent(BLOCKS) or soup.body or soup
    left, right, seen = [], [], False
    for node in block.descendants:
        if node is a:
            seen = True
            continue
        if isinstance(node, str) and a not in node.parents and _visible(node):
            (right if seen else left).append(str(node))
    attrs = {}
    for k in ATTR_KEYS:
        v = a.get(k)
        if v:
            attrs[k] = " ".join(v) if isinstance(v, list) else v
    return {
        "anchor": _clean(a.get_text(" ")),
        "ctx_left": _clean(" ".join(left))[-CTX_CHARS:],
        "ctx_right": _clean(" ".join(right))[:CTX_CHARS],
        "attrs": attrs,
    }


def _old_extract_links(html, base_url):
    """Return a list of dicts: dst_url, anchor, ctx_left, ctx_right, attrs.
    One entry per <a href>; non-http(s) targets are skipped. Fragments are kept
    (normalize with urlnorm later). Scope filtering is the caller's job."""
    # Same parser order and plain urljoin as GlotWeb get_links (design v1 7.1; design 6.1 step 5); <base> is ignored.
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        soup = BeautifulSoup(html, "lxml")
    out = []
    for a in soup.find_all("a", href=True):
        dst = urljoin(base_url, a["href"].strip())
        if not dst.lower().startswith(("http://", "https://")):
            continue
        out.append({"dst_url": dst, **_old_anchor_context(a, soup)})
    return out


def synth_page(n, seed=0, width=3):
    rnd = random.Random(seed)
    parts = ["<html><body>"]
    for i in range(n):
        if i % 50 == 0:
            parts.append("<div>")
        parts.append("text %d " % i + "word " * rnd.randint(0, width)
                     + '<a href="/p/%d" hreflang="de" rel="x y">anchor %d</a> tail %d ' % (i, i, i))
        if i % 50 == 49:
            parts.append("</div>")
    parts.append("</body></html>")
    return "".join(parts)


PAGES = {
    "synthetic_flat": synth_page(300, 1),
    "synthetic_long_ctx": synth_page(200, 2, width=80),
    "nested": '<div><p>a <b>b <a href="/1">x <i>y</i> z</a> c</b> d</p><div>e<a href="/2"><span>s</span></a>f</div></div>',
    "empty_anchor": '<p>left <a href="/1"></a> mid <a href="/2"> </a> right</p>',
    "duplicates": '<p>one <a href="/d">same</a> two <a href="/d">same</a> three <a href="/d">same</a></p>',
    "start_end": '<a href="/s">first</a> mid text <a href="/e">last</a>',
    "start_end_block": '<div><a href="/s">first</a> mid <a href="/e">last</a></div>',
    "non_latin": '<p>\u0645\u0631\u062d\u0628\u0627 \u4f60\u597d <a href="/\u00e9">\u0928\u092e\u0938\u094d\u0924\u0947</a> \u03b3\u03b5\u03b9\u03b1 \u0441\u0432\u0435\u0442</p>',
    "hidden": '<p>a<script>var x=1;</script> <!-- c --> <style>.a{}</style><a href="/h">h</a><noscript>ns</noscript> b <template>t</template></p>',
    "skip_in_anchor": '<p>pre <a href="/k">k<script>zz</script> v</a> post</p>',
    "whitespace": '<p>  \n a \t\n <a href="/w">  w \n x </a>   \n  b  </p>',
    "non_http": '<p>x <a href="mailto:a@b.c">m</a> <a href="javascript:void(0)">j</a> <a href="/ok">ok</a> <a>nohref</a></p>',
    "table": "<table><tr><td>c1 <a href='/t1'>t1</a></td><td>c2 <a href='/t2'>t2</a></td></tr></table>",
    "nested_anchor": '<p>a <a href="/o">o <a href="/i">i</a> o2</a> z</p>',
    "no_block_body": "<html><body>x <a href='/1'>1</a> y <span>s <a href='/2'>2</a></span></body></html>",
    "no_body": "plain <a href='/1'>1</a> text",
    "empty": "",
    "long_edges": "<p>" + "x " * 300 + '<a href="/m">m</a>' + " y" * 300 + "</p>",
    "exact_boundary": "<p>" + "a" * 199 + " " + "b" * 3 + '<a href="/m">m</a>' + "c" * 3 + " " + "d" * 199 + "</p>",
    "many_spaces": "<p>" + " " * 500 + "q" + " " * 500 + '<a href="/m">m</a>' + " " * 400 + "r" + " " * 400 + "</p>",
}


def test_equivalence_fixed_pages():
    for name, html in PAGES.items():
        assert extract_links(html, "https://site.org/d/") == _old_extract_links(html, "https://site.org/d/"), name


def test_equivalence_random_pages():
    rnd = random.Random(7)
    tags = ["p", "div", "li", "td", "span", "b", "section", "script", "a", "i"]
    words = ["alpha", "b\u00e9ta", "\u4f60\u597d", " ", "  \n", "x" * 150, "\u0928\u092e\u0938\u094d\u0924\u0947"]
    for _ in range(60):
        out, stack = [], []
        for _ in range(rnd.randint(1, 60)):
            r = rnd.random()
            if r < 0.3:
                t = rnd.choice(tags)
                out.append('<%s href="/%d" title="t">' % (t, rnd.randint(0, 9)) if t == "a" else "<%s>" % t)
                stack.append(t)
            elif r < 0.5 and stack:
                out.append("</%s>" % stack.pop())
            else:
                out.append(rnd.choice(words))
        html = "".join(out)
        assert extract_links(html, "http://h.org/") == _old_extract_links(html, "http://h.org/"), html
