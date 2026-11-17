"""Local HTTP server for perplexity-ai/pplx-decider-v1.2 (the OPENDM pplx backend, src/opendm_scorer.py).

Runs on the GPU node, next to the replay (the cluster plan (not shipped) 2.1). It listens on 127.0.0.1 only.

Wire format (the PplxBackend format):
  POST /        {"model": <model id>, "items": [{"question", "true", "false", "state"}, ...]}
           200  {"p_true": [float, ...], "margin": [float or null, ...]}   (one per item, item order)
  GET /health   {"ok", "server_id", "model", "manifest_sha256", "temperature", "load_seconds", "fake"}
  GET /stats    judgments, requests, GPU batches, busy seconds, batch size histogram, peak GPU memory, ...

One item = one model-card request with one Noul question "q":
  {"state": <state v2>, "questions": {"q": {"type": "noul", "instructions": <question>,
                                            "criteria": {"true": <true>, "false": <false>}}}}
p = decide(...)["answers"]["q"]["noul"] (the card: temperature applied once, softmax over the 2 valid options).
margin = raw readout logit(true) - logit(false) before the temperature, from logits(...) (the card does not document
the return structure: parse_margin() reads it defensively and checks it against p). margin None = not known.

Micro-batching: request threads put their items on one queue. One GPU thread takes the items of all requests that
arrive in a short window (--max-wait-ms) and runs them in GPU batches of at most --max-batch items and --max-chars
request characters, in arrival order. One request with all links of one page is the normal case (the replay runs
with --workers 1). On the real GPU, p can differ slightly by batch composition (model card, mean |dp| about 0.002):
the cache of the run is the result; a cache-only rerun is the reproduction.

--fake: a deterministic fake Decider (CPU, no torch, no weights) with the same decide()/logits() interface. Its
answer depends only on the request, never on the batch or the order. Tests and dry runs use it.

No network access except the local socket. No token. Weights are read from --model-dir (downloaded by
slurm/setup.sh, not by this server).
"""
import argparse
import hashlib
import json
import math
import os
import queue
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PPLX_MODEL = "perplexity-ai/pplx-decider-v1.2"
FAKE_TEMPERATURE = 1.382  # the card value; the fake uses it so that the bench check has the same form
HIST_EDGES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


class ServerError(RuntimeError):
    pass


def card_request(it):
    """One backend item -> one model-card request with the Noul question "q"."""
    return {"state": it["state"],
            "questions": {"q": {"type": "noul", "instructions": it["question"],
                                "criteria": {"true": it["true"], "false": it["false"]}}}}


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _num(x):
    """Float(x) for a number, a 0-d tensor or a 1-element list; else None."""
    try:
        if hasattr(x, "item"):
            x = x.item()
        if isinstance(x, (list, tuple)) and len(x) == 1:
            x = x[0]
        if isinstance(x, bool):
            return None
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


TRUE_KEYS = ("true", "True", "TRUE", "yes", "Yes", True, 1)
FALSE_KEYS = ("false", "False", "FALSE", "no", "No", False, 0)


def parse_margin(raw, p, temperature, tol=1e-3):
    """Margin = logit(true) - logit(false) from one element of logits(requests), for the question "q".
    The structure is not documented. Accepted: {"answers": ...} or {"q": ...} or the bare value; a "noul" level;
    then a dict with true/false keys, or a pair [a, b] / 2-element tensor. For a pair the order is not known: the
    order whose sigmoid(margin / T) is within tol of p wins. Returns None if no form fits p."""
    x = raw
    for k in ("answers", "logits"):
        if isinstance(x, dict) and k in x:
            x = x[k]
    if isinstance(x, dict) and "q" in x:
        x = x["q"]
    if isinstance(x, dict) and "noul" in x:
        x = x["noul"]
    cands = []
    if isinstance(x, dict):
        t = next((_num(x[k]) for k in TRUE_KEYS if k in x), None)
        f = next((_num(x[k]) for k in FALSE_KEYS if k in x), None)
        if t is not None and f is not None:
            cands.append(t - f)
    else:
        try:
            seq = x.tolist() if hasattr(x, "tolist") else list(x)
        except TypeError:
            seq = None
        if seq is not None and len(seq) == 1 and isinstance(seq[0], (list, tuple)):
            seq = list(seq[0])
        if seq is not None and len(seq) == 2:
            a, b = _num(seq[0]), _num(seq[1])
            if a is not None and b is not None:
                cands += [a - b, b - a]
        elif _num(x) is not None:  # one number: already the margin
            cands.append(_num(x))
    for m in cands:
        if p is None or abs(sigmoid(m / temperature) - p) <= tol:
            return m
    return None


class FakeDecider:
    """Deterministic fake with the card interface. Logits are a hash of the request, so the answer does not
    depend on batch composition or order. decide() applies the temperature once, as the card says."""
    temperature = FAKE_TEMPERATURE

    def __init__(self, delay_per_item=0.0, delay_per_batch=0.0):
        self.delay_per_item, self.delay_per_batch = delay_per_item, delay_per_batch
        self.calls = []  # batch sizes of decide() calls

    @staticmethod
    def _logits(req):
        h = hashlib.sha1(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).digest()
        t = (int.from_bytes(h[:4], "big") / 2 ** 32 - 0.5) * 12.0
        f = (int.from_bytes(h[4:8], "big") / 2 ** 32 - 0.5) * 4.0
        return t, f

    def _sleep(self, n):
        if self.delay_per_batch or self.delay_per_item:
            time.sleep(self.delay_per_batch + self.delay_per_item * n)

    def decide(self, requests, **kw):
        single = isinstance(requests, dict)
        reqs = [requests] if single else list(requests)
        self.calls.append(len(reqs))
        self._sleep(len(reqs))
        out = []
        for r in reqs:
            ans = {}
            for qid in r["questions"]:
                t, f = self._logits({"state": r["state"], "q": r["questions"][qid]})
                ans[qid] = {"noul": sigmoid((t - f) / self.temperature)}
            out.append({"answers": ans, "usage": {"input_tokens": len(json.dumps(r)) // 4, "output_tokens": 0,
                                                  "sequences": 1}})
        return out[0] if single else out

    def logits(self, requests, **kw):
        reqs = [requests] if isinstance(requests, dict) else list(requests)
        self._sleep(len(reqs))
        out = []
        for r in reqs:
            d = {}
            for qid in r["questions"]:
                t, f = self._logits({"state": r["state"], "q": r["questions"][qid]})
                d[qid] = {"true": t, "false": f}
            out.append(d)
        return out


def find_temperature(model_dir):
    """The fitted temperature from decision_config.json (the card: 1.382). Any key with "temperature" in it."""
    path = os.path.join(model_dir, "decision_config.json")
    if not os.path.exists(path):
        return None

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if "temperature" in str(k).lower() and _num(v) is not None:
                    return _num(v)
            for v in o.values():
                r = walk(v)
                if r is not None:
                    return r
        return None
    return walk(json.load(open(path)))


def load_real(model_dir, fast=False, load_kwargs=None):
    """The card's usage: source/src on sys.path, Decider.from_pretrained(checkpoint, device="cuda")."""
    sys.path.insert(0, os.path.join(model_dir, "source", "src"))
    from pplx_decider import Decider  # noqa  (from the model checkout, not from PyPI)
    kw = dict(load_kwargs or {})
    if fast:
        kw["fast"] = True
    dec = Decider.from_pretrained(model_dir, device="cuda", **kw)
    if fast and hasattr(dec, "warmup"):
        dec.warmup()
    return dec


def peak_gpu_bytes():
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except Exception:  # noqa: BLE001  (no torch in the fake mode)
        pass
    return None


class _Job:
    def __init__(self, items):
        self.items = items
        self.p = [None] * len(items)
        self.m = [None] * len(items)
        self.left = len(items)
        self.error = None
        self.done = threading.Event()


class Engine:
    """Micro-batching around a Decider. score(items) is thread-safe and blocks until all items have an answer."""

    def __init__(self, decider, temperature, max_batch=64, max_chars=120000, max_wait_ms=5.0, margin="logits",
                 call_kwargs=None, log=None):
        self.dec, self.temperature = decider, temperature or getattr(decider, "temperature", None) or 1.0
        self.max_batch, self.max_chars = max(1, int(max_batch)), max(1, int(max_chars))
        self.max_wait = max(0.0, float(max_wait_ms)) / 1000.0
        self.margin, self.call_kwargs, self.log = margin, dict(call_kwargs or {}), log
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.st = {"requests": 0, "judgments": 0, "gpu_batches": 0, "busy_seconds": 0.0, "margin_missing": 0,
                   "errors": 0, "hist": {str(e): 0 for e in HIST_EDGES}, "hist_over": 0, "max_batch_seen": 0}
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def score(self, items):
        job = _Job(items)
        with self.lock:
            self.st["requests"] += 1
        if not items:
            return [], []
        self.q.put(job)
        job.done.wait()
        if job.error:
            raise ServerError(job.error)
        return job.p, job.m

    def _collect(self):
        """First job (blocking), then more jobs until max_wait has passed or max_batch items are waiting."""
        jobs = [self.q.get()]
        n = len(jobs[0].items)
        end = time.time() + self.max_wait
        while n < self.max_batch:
            left = end - time.time()
            if left <= 0:
                break
            try:
                j = self.q.get(timeout=left)
            except queue.Empty:
                break
            jobs.append(j)
            n += len(j.items)
        return jobs

    def _batches(self, flat):
        """GPU batches in arrival order: at most max_batch items and max_chars characters (at least 1 item)."""
        b, chars = [], 0
        for x in flat:
            c = len(json.dumps(x[2], ensure_ascii=False))
            if b and (len(b) >= self.max_batch or chars + c > self.max_chars):
                yield b
                b, chars = [], 0
            b.append(x)
            chars += c
        if b:
            yield b

    def _run(self, batch):
        reqs = [x[2] for x in batch]
        t0 = time.time()
        resp = self.dec.decide(reqs, **self.call_kwargs)
        if len(resp) != len(reqs):
            raise ServerError("decide returned %d answers for %d requests" % (len(resp), len(reqs)))
        ps = []
        for r in resp:
            p = _num(r["answers"]["q"]["noul"])
            if p is None or not 0.0 <= p <= 1.0:
                raise ServerError("decide returned no valid noul probability")
            ps.append(p)
        ms = [None] * len(reqs)
        if self.margin == "logits":
            raw = self.dec.logits(reqs, **self.call_kwargs)
            raw = list(raw) if not isinstance(raw, dict) else [raw]
            if len(raw) == len(reqs):
                ms = [parse_margin(x, p, self.temperature) for x, p in zip(raw, ps)]
        dt_ = time.time() - t0
        n = len(batch)
        with self.lock:
            s = self.st
            s["gpu_batches"] += 1
            s["judgments"] += n
            s["busy_seconds"] += dt_
            s["margin_missing"] += sum(m is None for m in ms) if self.margin == "logits" else 0
            s["max_batch_seen"] = max(s["max_batch_seen"], n)
            e = next((e for e in HIST_EDGES if n <= e), None)
            if e is None:
                s["hist_over"] += 1
            else:
                s["hist"][str(e)] += 1
        if self.log:
            self.log("batch n=%d s=%.3f" % (n, dt_))
        return ps, ms

    def _loop(self):
        while True:
            jobs = self._collect()
            flat = [(j, i, card_request(it)) for j in jobs for i, it in enumerate(j.items)]
            for batch in self._batches(flat):
                try:
                    ps, ms = self._run(batch)
                except Exception as e:  # noqa: BLE001  (reported to every waiting request)
                    if self.log:
                        import traceback
                        self.log("batch error:\n" + traceback.format_exc())
                    with self.lock:
                        self.st["errors"] += 1
                    for j in jobs:
                        j.error = j.error or "%s: %s" % (type(e).__name__, str(e)[:200])
                    continue
                for (j, i, _), p, m in zip(batch, ps, ms):
                    j.p[i], j.m[i] = p, m
                    j.left -= 1
            for j in jobs:
                if j.error or j.left == 0:
                    j.done.set()

    def stats(self):
        with self.lock:
            s = json.loads(json.dumps(self.st))
        s["judgments_per_second_busy"] = round(s["judgments"] / s["busy_seconds"], 2) if s["busy_seconds"] else None
        s["peak_gpu_bytes"] = peak_gpu_bytes()
        s["temperature"] = self.temperature
        s["max_batch"], s["max_chars"], s["max_wait_ms"] = self.max_batch, self.max_chars, self.max_wait * 1000
        s["margin"] = self.margin
        return s


def make_handler(engine, info):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") == "/health":
                return self._send(200, dict(info, ok=True))
            if self.path.rstrip("/") == "/stats":
                return self._send(200, dict(engine.stats(), **info))
            return self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                items = body["items"]
                if body.get("model") != info["model"]:
                    return self._send(400, {"error": "model %r, this server has %r" % (body.get("model"),
                                                                                        info["model"])})
                for it in items:
                    if not all(k in it for k in ("question", "true", "false", "state")):
                        return self._send(400, {"error": "item without question/true/false/state"})
            except (ValueError, KeyError, TypeError):
                return self._send(400, {"error": "bad request body"})
            try:
                ps, ms = engine.score(items)
            except ServerError as e:
                return self._send(500, {"error": str(e)})
            return self._send(200, {"p_true": ps, "margin": ms})

        def log_message(self, fmt, *args):  # no access log (one line per page would be noise)
            pass
    return H


def file_sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_manifest(model_dir):
    """Check the files of the checkpoint against release-manifest.json (the card: file checksums; the format is
    not documented). Reads every (path, sha256) pair that it finds: a dict path -> 64-hex string, or dicts with a
    path/file/name key and a sha256 key. Returns (checked, bad list, missing list); checked 0 = format not known."""
    import re
    man = json.load(open(os.path.join(model_dir, "release-manifest.json")))
    hexre = re.compile(r"^[0-9a-f]{64}$")
    pairs = {}

    def walk(o):
        if isinstance(o, dict):
            path = next((o[k] for k in ("path", "file", "name", "filename") if isinstance(o.get(k), str)), None)
            sha = o.get("sha256") or o.get("sha256sum")
            if path and isinstance(sha, str) and hexre.match(sha.lower()):
                pairs[path] = sha.lower()
            for k, v in o.items():
                if isinstance(v, str) and hexre.match(v.lower()) and ("/" in k or "." in k):
                    pairs[k] = v.lower()
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(man)
    bad, missing = [], []
    for path, sha in sorted(pairs.items()):
        f = os.path.join(model_dir, path)
        if not os.path.exists(f):
            missing.append(path)
        elif file_sha256(f) != sha:
            bad.append(path)
    return len(pairs), bad, missing


def build(args, log=None):
    """(engine, info) from parsed arguments. Loads the model (or the fake)."""
    t0 = time.time()
    if args.fake:
        dec, temp, man = FakeDecider(), FAKE_TEMPERATURE, None
    else:
        if not args.model_dir:
            raise SystemExit("--model-dir is required (or --fake)")
        dec = load_real(args.model_dir, fast=args.fast, load_kwargs=json.loads(args.load_kwargs))
        temp = find_temperature(args.model_dir) or getattr(dec, "temperature", None)
        man = file_sha256(os.path.join(args.model_dir, "release-manifest.json"))
    load_s = time.time() - t0
    eng = Engine(dec, temp, max_batch=args.max_batch, max_chars=args.max_chars, max_wait_ms=args.max_wait_ms,
                 margin=args.margin, call_kwargs=json.loads(args.call_kwargs), log=log)
    info = {"server_id": args.server_id, "model": args.model, "manifest_sha256": man, "temperature": temp,
            "load_seconds": round(load_s, 1), "fake": bool(args.fake), "fast": bool(args.fast),
            "host": socket.gethostname()}
    return eng, info


def serve(engine, info, host="127.0.0.1", port=0):
    """Start the HTTP server in a thread. Returns the server (server.server_address has the real port)."""
    srv = ThreadingHTTPServer((host, port), make_handler(engine, info))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-dir", default=None, help="checkpoint dir (slurm/setup.sh downloads it)")
    ap.add_argument("--model", default=PPLX_MODEL, help="model id; a request with another id gets HTTP 400")
    ap.add_argument("--check-manifest", action="store_true",
                    help="check the --model-dir files against release-manifest.json, then exit (setup.sh)")
    ap.add_argument("--server-id", default="unset", help="fixed id; the replay writes m = <model>@pplx:<server id>")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--port-file", default=None, help="write the real port here when ready (use with --port 0)")
    ap.add_argument("--fake", action="store_true", help="deterministic fake Decider (CPU, no weights)")
    ap.add_argument("--fast", action="store_true", help="card fast path (torch >= 2.10, flash-linear-attention)")
    ap.add_argument("--max-batch", type=int, default=64, help="max items per GPU batch")
    ap.add_argument("--max-chars", type=int, default=120000, help="max request characters per GPU batch")
    ap.add_argument("--max-wait-ms", type=float, default=5.0, help="collect window for concurrent requests")
    ap.add_argument("--margin", choices=("logits", "none"), default="logits",
                    help="logits: one extra logits() call per GPU batch for the margin; none: margin null")
    ap.add_argument("--load-kwargs", default="{}", help="JSON, extra kwargs for Decider.from_pretrained")
    ap.add_argument("--call-kwargs", default="{}", help="JSON, extra kwargs for decide()/logits()")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.check_manifest:
        n, bad, missing = check_manifest(a.model_dir)
        print("manifest: %d files listed, %d bad, %d missing%s" % (n, len(bad), len(missing),
              " (format not known: nothing checked)" if n == 0 else ""))
        for x in bad:
            print("BAD", x)
        for x in missing:
            print("MISSING", x)
        raise SystemExit(1 if (bad or missing) else 0)

    def log(msg):
        print("%s %s" % (time.strftime("%H:%M:%S"), msg), file=sys.stderr, flush=True)
    def term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, term)
    eng, info = build(a, log=log)
    srv = serve(eng, info, a.host, a.port)
    port = srv.server_address[1]
    log("ready %s:%d %s" % (a.host, port, json.dumps(info)))
    if a.port_file:
        tmp = a.port_file + ".tmp"
        open(tmp, "w").write("%d\n" % port)
        os.replace(tmp, a.port_file)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        log("stats %s" % json.dumps(eng.stats()))


if __name__ == "__main__":
    main()
