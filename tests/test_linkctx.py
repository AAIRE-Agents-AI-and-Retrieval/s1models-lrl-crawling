from src.linkctx import extract_links

def test_anchor_outside_body_does_not_raise():
    # Html.parser keeps an <a> in <head> when the page puts it there; it has no block parent.
    html = '<html><head><a href="/x">head link</a></head><body><p>text <a href="/y">body link</a></p></body></html>'
    out = extract_links(html, "http://example.org/")
    assert [r["dst_url"] for r in out] == ["http://example.org/x", "http://example.org/y"]
    assert out[0]["anchor"] == "head link"
