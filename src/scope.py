"""GlotWeb scope rule (design 5.2). No dot boundary on purpose: xbbc.com matches bbc.com.
Open scope (design v1 6.4, D7): any http(s) host; the length limit stays."""
from urllib.parse import urlparse

MAX_URL_LENGTH = 65536


def in_scope(link: str, seeds) -> bool:
    if len(link) > MAX_URL_LENGTH:
        return False
    netloc = urlparse(link).netloc
    return any(netloc.endswith(urlparse(s).netloc) for s in seeds)


def in_scope_open(link: str) -> bool:
    """Open scope (design v1 6.4): http(s) URL with a host and len <= MAX_URL_LENGTH."""
    if len(link) > MAX_URL_LENGTH:
        return False
    p = urlparse(link)
    return p.scheme.lower() in ("http", "https") and bool(p.netloc)
