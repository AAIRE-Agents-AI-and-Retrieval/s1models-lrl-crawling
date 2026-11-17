"""Common Crawl label and link-pair pipeline (design 10).

Subcommands (all stream from https://data.commoncrawl.org/, nothing is stored on disk
except the output tables):
  labels   WET -> parquet (url_norm, lid_label, lid_conf)           design 10.2 steps 1-4
  panel    label table -> panel languages + sampled "other"          design 10.2 steps 5-6
  pairs    WAT -> parquet of link pairs joined with the label table  design 10.3
  context  ranged WARC GETs -> ctx_left, ctx_right, attrs, anchor    design 10.4
  leakage  remove pairs whose source or target host is in a list     design 10.5

Example:
  python -m src.cc_data labels --crawl CC-MAIN-2026-43 --segments SEG1,SEG2 --max-files 4 \
      --model ~/lrl-crawl-data/models/model_v3.bin --out labels.parquet --log labels.jsonl
"""
import argparse
import gzip
import io
import json
import random
import re
import sys
import time
from collections import Counter
from urllib.parse import urlsplit

from src.linkctx import extract_links
from src.scope import in_scope
from src.urlnorm import normalize_url

BASE = "https://data.commoncrawl.org/"
LID_MIN_CONF = 0.7
UA = "lrl-crawl-research/0.1 (Common Crawl pipeline pilot; contact: <your e-mail>)"

LABEL_COLS = ["url_norm", "lid_label", "lid_conf"]
PAIR_COLS = ["src_url", "dst_url", "src_norm", "dst_norm", "anchor_wat",
             "src_label", "src_conf", "dst_label", "dst_conf",
             "warc_path", "warc_offset", "warc_length"]
CTX_COLS = ["src_url", "dst_url", "anchor", "ctx_left", "ctx_right", "attrs", "matched"]


# ---------------------------------------------------------------- helpers
def log_event(path, **ev):
    ev["t"] = round(time.time(), 3)
    line = json.dumps(ev, ensure_ascii=False)
    print(line, file=sys.stderr, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def _http_session():
    import requests
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


class CountingReader(io.RawIOBase):
    """File-like wrapper around a raw stream that counts bytes read."""

    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.raw.read(len(b))
        b[:len(data)] = data
        self.n += len(data)
        return len(data)


def read_paths(kind, crawl, session=None):
    """Kind in wet, wat, warc. Return the list of file paths of the crawl."""
    session = session or _http_session()
    r = session.get("%scrawl-data/%s/%s.paths.gz" % (BASE, crawl, kind), timeout=60)
    r.raise_for_status()
    return gzip.decompress(r.content).decode().split()


def segment_of(path):
    return path.split("/segments/")[1].split("/")[0]


def select_paths(paths, segments, max_files=None):
    """Keep files of the given segment IDs, sorted by name, first max_files per segment."""
    out = []
    for seg in segments:
        files = sorted(p for p in paths if segment_of(p) == seg)
        out += files[:max_files] if max_files else files
    return out


def wet_to_wat(path):
    return path.replace("/wet/", "/wat/").replace(".warc.wet.gz", ".warc.wat.gz")


def host_of(url):
    return (urlsplit(url).hostname or "").lower()


def host_key(host):
    host = host.lower().strip()
    return host[4:] if host.startswith("www.") else host


class ParquetOut:
    """Batched parquet writer with a string/float/int schema given as {col: arrow type name}."""

    def __init__(self, path, schema, batch=50000):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.pa, self.cols = pa, list(schema)
        self.schema = pa.schema([(c, getattr(pa, t)()) for c, t in schema.items()])
        self.w = pq.ParquetWriter(path, self.schema, compression="zstd")
        self.buf, self.batch, self.n = [], batch, 0

    def write(self, row):
        self.buf.append(row)
        if len(self.buf) >= self.batch:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        cols = {c: [r[c] for r in self.buf] for c in self.cols}
        self.w.write_table(self.pa.table(cols, schema=self.schema))
        self.n += len(self.buf)
        self.buf = []

    def close(self):
        self.flush()
        self.w.close()


def read_parquet_rows(path, columns=None, batch=100000):
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=columns):
        cols = b.to_pydict()
        names = list(cols)
        for i in range(b.num_rows):
            yield {c: cols[c][i] for c in names}


# ---------------------------------------------------------------- labels
def iter_wet_docs(stream):
    """Yield (url, text) for each WET conversion record."""
    from warcio.archiveiterator import ArchiveIterator
    for rec in ArchiveIterator(stream):
        if rec.rec_type != "conversion":
            continue
        url = rec.rec_headers.get_header("WARC-Target-URI")
        if not url:
            continue
        text = rec.content_stream().read().decode("utf-8", "replace")
        yield url, text


def label_docs(model, docs, min_conf=LID_MIN_CONF):
    """Yield (n_seen, row or None) per document. Row = (url_norm, label, conf)."""
    from src.lid import predict
    for url, text in docs:
        text = text.strip()
        if not text:
            yield None
            continue
        label, conf = predict(model, text)  # replaces '\n' (design 4)
        if label is None or conf < min_conf:
            yield None
            continue
        try:
            yield {"url_norm": normalize_url(url), "lid_label": label, "lid_conf": conf}
        except ValueError:
            yield None


def cmd_labels(a):
    from src.lid import load_model
    session = _http_session()
    paths = select_paths(read_paths("wet", a.crawl, session), a.segments.split(","), a.max_files)
    log_event(a.log, ev="labels_start", crawl=a.crawl, segments=a.segments, n_files=len(paths))
    model = load_model(a.model)
    out = ParquetOut(a.out, {"url_norm": "string", "lid_label": "string", "lid_conf": "float32"})
    tot = Counter()
    t_all = time.time()
    for p in paths:
        for attempt in range(3):
            rows, seen = [], 0
            t0 = time.time()
            try:
                r = session.get(BASE + p, stream=True, timeout=120)
                r.raise_for_status()
                cr = CountingReader(r.raw)
                docs = iter_wet_docs(io.BufferedReader(cr, 1 << 20))
                for row in label_docs(model, docs, a.min_conf):
                    seen += 1
                    if row:
                        rows.append(row)
                break
            except Exception as e:  # restart this file from scratch
                log_event(a.log, ev="labels_retry", file=p, attempt=attempt, err=repr(e))
                time.sleep(5)
        else:
            log_event(a.log, ev="labels_fail", file=p)
            continue
        for row in rows:
            out.write(row)
        dt = time.time() - t0
        tot.update(docs=seen, kept=len(rows), bytes=cr.n, secs=dt, files=1)
        log_event(a.log, ev="labels_file", file=p, docs=seen, kept=len(rows), bytes=cr.n,
                  secs=round(dt, 2), docs_per_s=round(seen / dt, 1))
    out.close()
    log_event(a.log, ev="labels_done", wall_s=round(time.time() - t_all, 1), **dict(tot))


# ---------------------------------------------------------------- panel / other sampling
def cmd_panel(a):
    panel = {l.strip() for l in open(a.panel) if l.strip() and not l.startswith("#")}
    rows = list(read_parquet_rows(a.labels))
    counts = Counter(r["lid_label"] for r in rows if r["lid_label"] in panel)
    biggest = max(counts.values()) if counts else 0
    other = [i for i, r in enumerate(rows) if r["lid_label"] not in panel]
    n_other = min(len(other), a.other_factor * biggest)
    keep_other = set(random.Random(a.seed).sample(other, n_other))
    out = ParquetOut(a.out, {"url_norm": "string", "lid_label": "string", "lid_conf": "float32"})
    for i, r in enumerate(rows):
        if r["lid_label"] in panel or i in keep_other:
            out.write(r)
    out.close()
    log_event(a.log, ev="panel_done", panel_counts=dict(counts), largest=biggest,
              other_available=len(other), other_kept=n_other)


# ---------------------------------------------------------------- pairs
def parse_wat_record(j):
    """Return dict(src_url, links, warc_filename, offset, length) for a WAT JSON of a
    response record with HTML metadata, else None."""
    env = j.get("Envelope", {})
    hdr = env.get("WARC-Header-Metadata", {})
    if hdr.get("WARC-Type") != "response":
        return None
    src = hdr.get("WARC-Target-URI")
    html = (env.get("Payload-Metadata", {}).get("HTTP-Response-Metadata", {})
            .get("HTML-Metadata"))
    if not src or html is None:
        return None
    cont = j.get("Container", {})
    try:
        offset = int(cont["Offset"])
        length = int(cont["Gzip-Metadata"]["Deflate-Length"])
    except (KeyError, ValueError, TypeError):
        offset = length = None
    return {"src_url": src, "links": html.get("Links") or [],
            "warc_filename": cont.get("Filename"), "offset": offset, "length": length}


def iter_wat_records(stream):
    from warcio.archiveiterator import ArchiveIterator
    for rec in ArchiveIterator(stream):
        if rec.rec_type != "metadata":
            continue
        try:
            yield json.loads(rec.content_stream().read())
        except ValueError:
            continue


def pair_rows(parsed, labels, stats, warc_dir=""):
    """Apply design 10.3 steps 2-6 to one parsed WAT record. labels: url_norm -> (label, conf).
    Yields pair dicts. stats is a Counter."""
    src = parsed["src_url"]
    try:
        src_norm = normalize_url(src)
    except ValueError:
        stats["src_bad_url"] += 1
        return
    sl = labels.get(src_norm)
    if sl:
        stats["src_labeled"] += 1
    seen = set()
    for l in parsed["links"]:
        if l.get("path") != "A@/href":
            continue
        stats["links_a_href"] += 1
        dst = (l.get("url") or "").strip()
        if not dst.lower().startswith(("http://", "https://")):
            continue
        stats["links_absolute"] += 1
        try:
            if not in_scope(dst, [src]):
                continue
            dn = normalize_url(dst)
        except ValueError:  # malformed URL (bad IPv6 host, NFKC netloc, ...)
            stats["links_bad_url"] += 1
            continue
        stats["links_in_scope"] += 1
        if dn == src_norm or dn in seen:
            stats["links_self_or_dup"] += 1
            continue
        seen.add(dn)
        dl = labels.get(dn)
        if not dl:
            continue
        stats["pairs"] += 1
        yield {"src_url": src, "dst_url": dst, "src_norm": src_norm, "dst_norm": dn,
               "anchor_wat": l.get("text") or "",
               "src_label": sl[0] if sl else None, "src_conf": sl[1] if sl else None,
               "dst_label": dl[0], "dst_conf": dl[1],
               "warc_path": warc_dir + parsed["warc_filename"] if parsed["warc_filename"] else None,
               "warc_offset": parsed["offset"], "warc_length": parsed["length"]}


def load_labels(path):
    d = {}
    for r in read_parquet_rows(path):
        d.setdefault(r["url_norm"], (r["lid_label"], r["lid_conf"]))
    return d


def cmd_pairs(a):
    session = _http_session()
    paths = select_paths(read_paths("wat", a.crawl, session), a.segments.split(","), a.max_files)
    labels = load_labels(a.labels)
    log_event(a.log, ev="pairs_start", crawl=a.crawl, n_files=len(paths), n_labels=len(labels))
    out = ParquetOut(a.out, {
        "src_url": "string", "dst_url": "string", "src_norm": "string", "dst_norm": "string",
        "anchor_wat": "string", "src_label": "string", "src_conf": "float32",
        "dst_label": "string", "dst_conf": "float32", "warc_path": "string",
        "warc_offset": "int64", "warc_length": "int64"})
    tot = Counter()
    t_all = time.time()
    for p in paths:
        warc_dir = p.rsplit("/wat/", 1)[0] + "/warc/"
        for attempt in range(3):
            st, rows = Counter(), []
            t0 = time.time()
            try:
                r = session.get(BASE + p, stream=True, timeout=120)
                r.raise_for_status()
                cr = CountingReader(r.raw)
                for j in iter_wat_records(io.BufferedReader(cr, 1 << 20)):
                    st["wat_records"] += 1
                    parsed = parse_wat_record(j)
                    if not parsed:
                        continue
                    st["html_responses"] += 1
                    st["links_total"] += len(parsed["links"])
                    rows += list(pair_rows(parsed, labels, st, warc_dir))
                break
            except Exception as e:
                log_event(a.log, ev="pairs_retry", file=p, attempt=attempt, err=repr(e))
                time.sleep(5)
        else:
            log_event(a.log, ev="pairs_fail", file=p)
            continue
        for row in rows:
            out.write(row)
        dt = time.time() - t0
        st.update(bytes=cr.n, files=1)
        tot.update(st)
        tot["secs"] += dt
        log_event(a.log, ev="pairs_file", file=p, secs=round(dt, 2),
                  wat_per_s=round(st["wat_records"] / dt, 1), **dict(st))
    out.close()
    log_event(a.log, ev="pairs_done", wall_s=round(time.time() - t_all, 1), **dict(tot))


# ---------------------------------------------------------------- context
_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?([A-Za-z0-9_\-]+)""", re.I)


def decode_html(body, content_type=""):
    m = re.search(r"charset\s*=\s*([A-Za-z0-9_\-]+)", content_type or "", re.I)
    cands = [m.group(1)] if m else []
    m2 = _META_CHARSET.search(body[:4096])
    if m2:
        cands.append(m2.group(1).decode("ascii", "ignore"))
    cands.append("utf-8")
    for enc in cands:
        try:
            return body.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", "replace")


def parse_warc_response(data):
    """Data = one gzip member (a WARC record). Return (target_uri, html str) or (None, None)."""
    from warcio.archiveiterator import ArchiveIterator
    for rec in ArchiveIterator(io.BytesIO(data)):
        if rec.rec_type != "response":
            continue
        ct = rec.http_headers.get_header("Content-Type") if rec.http_headers else ""
        body = rec.content_stream().read()
        return rec.rec_headers.get_header("WARC-Target-URI"), decode_html(body, ct)
    return None, None


def match_context(html, src_url, targets):
    """Targets: set of normalized dst URLs. Return {dst_norm: link dict} for the first match."""
    found = {}
    for l in extract_links(html, src_url):
        n = normalize_url(l["dst_url"])
        if n in targets and n not in found:
            found[n] = l
    return found


def fetch_range(session, path, offset, length, retries=3):
    hdr = {"Range": "bytes=%d-%d" % (offset, offset + length - 1)}
    for i in range(retries):
        try:
            r = session.get(BASE + path, headers=hdr, timeout=60)
            if r.status_code == 206 or (r.status_code == 200 and len(r.content) == length):
                return r.content
            r.raise_for_status()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    return None


_CTX = {}


def _ctx_init():
    _CTX["s"] = _http_session()


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout("parse timeout")


def _ctx_work(job):
    """Worker process: ranged GET, WARC parse, extract_links, match. Parsing is pure Python
    and can be slow on huge pages (extract_links scans the block per link), so it runs under
    SIGALRM. Returns (key, found, bytes, get_secs, parse_secs, err)."""
    import signal
    key, targets, timeout = job
    path, off, ln, src = key
    t0 = time.time()
    try:
        data = fetch_range(_CTX["s"], path, off, ln)
    except Exception as e:
        return key, {}, 0, time.time() - t0, 0.0, repr(e)
    t1 = time.time()
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(timeout)
    try:
        uri, html = parse_warc_response(data)
        found = match_context(html, uri or src, set(targets)) if html else {}
        err = None
    except _Timeout as e:
        found, err = {}, "Timeout(%s)" % e
    except Exception as e:
        found, err = {}, repr(e)
    finally:
        signal.alarm(0)
    return key, found, len(data), t1 - t0, time.time() - t1, err


def cmd_context(a):
    # Group pairs by source record
    groups = {}
    for r in read_parquet_rows(a.pairs):
        if r["warc_path"] is None or r["warc_offset"] is None:
            continue
        key = (r["warc_path"], r["warc_offset"], r["warc_length"], r["src_url"])
        groups.setdefault(key, {})[r["dst_norm"]] = r["dst_url"]
    keys = sorted(groups)
    if a.max_sources:
        keys = random.Random(a.seed).sample(keys, min(a.max_sources, len(keys)))
    log_event(a.log, ev="context_start", n_sources=len(keys))
    jobs = [(k, sorted(groups[k]), a.parse_timeout) for k in keys]

    out = ParquetOut(a.out, {"src_url": "string", "dst_url": "string", "anchor": "string",
                             "ctx_left": "string", "ctx_right": "string", "attrs": "string",
                             "matched": "bool_"})
    tot = Counter()
    t_all = time.time()
    import multiprocessing as mp
    with mp.Pool(a.threads, initializer=_ctx_init) as pool:
        for key, found, nbytes, t_get, t_parse, err in pool.imap(_ctx_work, jobs):
            tot["gets"] += 1
            tot["bytes"] += nbytes
            tot["get_secs"] += t_get
            tot["parse_secs"] += t_parse
            if err:
                tot["errors"] += 1
                tot["err_" + err.split("(")[0]] += 1
            for dn, dst in groups[key].items():
                l = found.get(dn)
                tot["pairs"] += 1
                tot["matched"] += bool(l)
                out.write({"src_url": key[3], "dst_url": dst,
                           "anchor": l["anchor"] if l else None,
                           "ctx_left": l["ctx_left"] if l else None,
                           "ctx_right": l["ctx_right"] if l else None,
                           "attrs": json.dumps(l["attrs"], ensure_ascii=False) if l else None,
                           "matched": bool(l)})
            if tot["gets"] % 50 == 0:
                log_event(a.log, ev="context_progress", **dict(tot),
                          wall_s=round(time.time() - t_all, 1),
                          gets_per_s=round(tot["gets"] / (time.time() - t_all), 2))
    out.close()
    wall = time.time() - t_all
    log_event(a.log, ev="context_done", wall_s=round(wall, 1), workers=a.threads,
              gets_per_s=round(tot["gets"] / wall, 2) if wall else None, **dict(tot))


# ---------------------------------------------------------------- leakage
def cmd_leakage(a):
    hosts = {host_key(l) for l in open(a.hosts) if l.strip() and not l.startswith("#")}
    out = None
    kept = removed = 0
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(a.pairs)
    out = pq.ParquetWriter(a.out, pf.schema_arrow, compression="zstd")
    import pyarrow as pa
    for b in pf.iter_batches(batch_size=100000):
        t = pa.Table.from_batches([b])
        src, dst = t.column("src_url").to_pylist(), t.column("dst_url").to_pylist()
        mask = [not (host_key(host_of(s)) in hosts or host_key(host_of(d)) in hosts)
                for s, d in zip(src, dst)]
        removed += mask.count(False)
        kept += mask.count(True)
        out.write_table(t.filter(pa.array(mask)))
    out.close()
    log_event(a.log, ev="leakage_done", hosts=len(hosts), kept=kept, removed=removed)


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(prog="cc_data")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, crawl=True):
        if crawl:
            p.add_argument("--crawl", required=True)
            p.add_argument("--segments", required=True, help="comma-separated segment IDs")
            p.add_argument("--max-files", type=int, default=None, help="files per segment")
        p.add_argument("--log", default=None, help="JSONL log file")

    p = sub.add_parser("labels"); common(p)
    p.add_argument("--model", required=True)
    p.add_argument("--min-conf", type=float, default=LID_MIN_CONF)
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_labels)

    p = sub.add_parser("panel"); common(p, crawl=False)
    p.add_argument("--labels", required=True)
    p.add_argument("--panel", required=True, help="text file, one GlotLID label per line")
    p.add_argument("--other-factor", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_panel)

    p = sub.add_parser("pairs"); common(p)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_pairs)

    p = sub.add_parser("context"); common(p, crawl=False)
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--max-sources", type=int, default=None)
    p.add_argument("--parse-timeout", type=int, default=30, help="seconds per source page")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(f=cmd_context)

    p = sub.add_parser("leakage"); common(p, crawl=False)
    p.add_argument("--pairs", required=True)
    p.add_argument("--hosts", required=True, help="text file, one host per line")
    p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_leakage)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
