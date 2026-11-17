"""Rich-test-labels: test-bed / training host split of one label (design 12.3, D17 C).

- site(host): host without `www.`/`m.`; a wiki mobile host counts as its desktop host (as a panel swap).
- glotcc_sites(label): the distinct sites of the GlotCC v1.0 pages of the label.
- label_seed(label): a stable integer seed from the label (sha256, not Python hash()).
- split_sites(label, sites): sorted sites, seeded shuffle, first ceil(n/2) = test bed, rest = training.
- host_role(host, test, train): role of the Common Crawl host lists host (or CC pair host) by its site.
"""
import glob
import hashlib
import os
import random
from urllib.parse import urlsplit

from src.paths import data_path

GLOTCC = data_path("tmp", "e3", "glotcc", "v1.0")
SALT = "E43-host-split"


def site(host):
    h = (host or "").lower().strip(".")
    for p in ("www.", "m."):
        if h.startswith(p):
            h = h[len(p):]
    return h.replace(".m.wikipedia.org", ".wikipedia.org").replace(".m.wikimedia.org", ".wikimedia.org")


def glotcc_sites(label, root=GLOTCC):
    import pyarrow.parquet as pq
    sites = set()
    for f in sorted(glob.glob(os.path.join(root, label.replace("_", "-"), "*.parquet"))):
        for u in pq.read_table(f, columns=["warc-target-uri"]).column(0).to_pylist():
            s = site(urlsplit(u).hostname or "")
            if s:
                sites.add(s)
    return sites


def label_seed(label):
    return int(hashlib.sha256(f"{SALT}:{label}".encode()).hexdigest()[:16], 16)


def split_sites(label, sites):
    """Returns (test-bed sites, training sites), both sorted. Test bed gets the extra site if n is odd."""
    order = sorted(set(sites))
    random.Random(label_seed(label)).shuffle(order)
    k = (len(order) + 1) // 2
    return sorted(order[:k]), sorted(order[k:])


def host_role(host, test, train):
    """'test', 'train' or None (site in neither half)."""
    s = site(host)
    if s in test:
        return "test"
    if s in train:
        return "train"
    return None


def write_split(path, test, train):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("site\trole\n")
        for s, r in sorted([(s, "test") for s in test] + [(s, "train") for s in train]):
            f.write(f"{s}\t{r}\n")


def read_split(path):
    test, train = set(), set()
    with open(path) as f:
        next(f)
        for line in f:
            s, r = line.rstrip("\n").split("\t")
            (test if r == "test" else train).add(s)
    return test, train
