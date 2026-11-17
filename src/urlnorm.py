"""URL normalization (design 10.1)."""
from urllib.parse import urlsplit, urlunsplit


def normalize_url(url: str) -> str:
    p = urlsplit(url.strip())
    scheme = p.scheme.lower()
    if scheme == "https":
        scheme = "http"
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    netloc = host
    if p.port is not None:
        netloc += ":%d" % p.port
    if p.username is not None:
        cred = p.username + (":" + p.password if p.password is not None else "")
        netloc = cred + "@" + netloc
    path = p.path or "/"
    if path.endswith("/") and path != "/":
        path = path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, p.query, ""))
