"""Open decision-model link scorer (arm OPENDM): an open decision model gives P(true) for the JEV question.

Same question and same state as the JEV arm (src.jev_scorer: question(), link_state() v2, cache_key(.., 2)).
OpenDMScorer does the state, cache key, cache and counts. A backend gives the score. One backend interface:

    backend.p_true(items) -> list of float in [0, 1], one per item, in item order
        item = {"question": str, "true": str, "false": str, "state": dict (JEV state v2)}
        On an error it raises OpenDMError (or BudgetExceeded) with .partial = the list of answers so far
        (None where there is no answer). Never a default value.
    backend.record_model   str, the "m" value of the cache lines
    backend.paid           True if the backend costs money (then it uses the costguard Guard)
    backend.n_requests, in_tok, out_tok, usd, latencies   usage and cost

Backends:
  OpenRouterBackend  an open-weights chat model on OpenRouter (paid, Guard). The model answers with one token;
                     P(true) = yes mass / (yes + no mass) in the top 20 logprobs (no calibration fit).
                     One link per request; the links of one page go out in parallel (thread pool).
  PplxBackend        an HTTP server for perplexity-ai/pplx-decider-v1.2 (src/decider_server.py on the GPU node; the
                     URL comes from a flag or OPENDM_PPLX_URL, no default host). Cost 0, no Guard;
                     m = <model>@pplx:<server id>. It also gives the raw margin logit(true) - logit(false):
                     backend.p_true_margin(items) -> (p list, margin list); the cache line gets "margin".
The cache is written in index order, so the cache file does not depend on the thread timing.
An API error stops the run (never a "no"). The HTTP client is injectable (`session`): tests and dry runs use a
fake client, no network.
"""
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import requests

from src.costguard import BudgetExceeded, Guard  # noqa: F401
from src.jev_scorer import CHARS_PER_TOKEN_EST, Cache, cache_key, link_state, question

BudgetExceeded.fatal = True  # a crawler stops the run on a budget stop

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemma-4-26b-a4b-it"
PROVIDER = "NextBit"
KEY_NAME = "OPENROUTER_API_KEY"
PPLX_MODEL = "perplexity-ai/pplx-decider-v1.2"
PPLX_URL_ENV = "OPENDM_PPLX_URL"
BACKENDS = ("openrouter", "pplx")
TOP_LOGPROBS = 20
YES_FORMS = ("yes", "Yes", " yes", " Yes")
NO_FORMS = ("no", "No", " no", " No")

# (model, provider) -> quantization, USD per input token, USD per output token.
# OpenRouter endpoints API, 2026-11-09 (the OpenRouter snapshots (not shipped)). Only for the guard estimate before a
# Call; the ledger uses the cost that OpenRouter reports (usage.cost).
ENDPOINTS = {
    ("google/gemma-4-26b-a4b-it", "NextBit"): ("bf16", 0.09e-6, 0.30e-6),
    ("google/gemma-4-26b-a4b-it", "CoreWeave"): ("bf16", 0.10e-6, 0.30e-6),  # configured alternative, not automatic
}


class OpenDMError(RuntimeError):
    """The call failed or the answer has no usable score. Never treat this as a "no". fatal: stop the run."""
    fatal = True


def load_key(env_path=None):
    """The key comes from the environment or the .env file. It is never printed or logged."""
    if os.environ.get(KEY_NAME):
        return os.environ[KEY_NAME]
    env_path = env_path or os.environ.get("LRL_ENV_FILE")  # no default path
    if not env_path:
        raise OpenDMError("%s is not set and LRL_ENV_FILE does not name a key file" % KEY_NAME)
    for line in open(env_path):
        line = line.strip()
        if line.startswith(KEY_NAME + "="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise OpenDMError("%s not found in the env file" % KEY_NAME)


def model_slug(model):
    return model.replace("/", "_").replace(":", "_")


# ---- All prompt wording is in this block. The question, true and false texts are the JEV texts, word for word.
PROMPT_HEAD = "You judge web links. Answer with one word: yes or no."
PROMPT_STATE = "Link state:"
PROMPT_TAIL = "Answer (yes or no):"


def item(name, script, st):
    """Backend item for one link state: the JEV Noul question, true text, false text and the state v2."""
    q = question(name, script)
    return {"question": q["instructions"].replace("{path}", "link_url"), "true": q["criteria"]["true"],
            "false": q["criteria"]["false"], "state": st}


def prompt_item(it):
    """Chat prompt (OpenRouter backend) for one item."""
    lines = [PROMPT_HEAD,
             "Statement: " + it["question"],
             "Answer yes if: " + it["true"],
             "Answer no if: " + it["false"],
             "",
             PROMPT_STATE]
    lines += ["%s: %s" % (k, v) for k, v in it["state"].items()]
    lines += ["", PROMPT_TAIL]
    return "\n".join(lines)


def prompt(name, script, st):
    """User message for one link state (JEV state v2)."""
    return prompt_item(item(name, script, st))
# ---- end of prompt wording


def p_yes(top):
    """P(yes) from a list of {token, logprob}: yes mass / (yes mass + no mass). Each distinct token counts once.
    Raises OpenDMError when neither a yes form nor a no form is in the list."""
    seen = {}
    for t in top or []:
        tok, lp = t.get("token"), t.get("logprob")
        if isinstance(tok, str) and isinstance(lp, (int, float)) and tok not in seen:
            seen[tok] = float(lp)
    y = sum(math.exp(seen[t]) for t in YES_FORMS if t in seen)
    n = sum(math.exp(seen[t]) for t in NO_FORMS if t in seen)
    if not any(t in seen for t in YES_FORMS + NO_FORMS) or y + n <= 0:
        raise OpenDMError("no yes/no token in the top %d logprobs" % TOP_LOGPROBS)
    return y / (y + n)


def _post_retry(session, url, body, timeout, retries, headers):
    """POST with retry on network errors, 429 and 5xx. Returns (json, seconds). Raises OpenDMError."""
    err = None
    for a in range(retries + 1):
        try:
            t0 = time.time()
            r = session.post(url, json=body, timeout=timeout, headers=headers)
            dt_ = time.time() - t0
        except requests.RequestException as e:
            err = "network: %s" % type(e).__name__
            time.sleep(2 ** a)
            continue
        if r.status_code == 200:
            return r.json(), dt_
        err = "HTTP %d: %s" % (r.status_code, (r.text or "")[:200])
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(30, float(r.headers.get("retry-after", 2 ** a))))
            continue
        break  # other 4xx: no retry
    raise OpenDMError(err or "unknown")


class OpenRouterBackend:
    """Paid backend: one chat completion per item, P(true) from the top-20 logprobs. The Guard checks before each
    call and adds the reported cost after it. Up to `threads` requests at the same time."""
    paid = True

    def __init__(self, guard, key=None, model=MODEL, provider=PROVIDER, session=None, retries=3, timeout=60,
                 threads=16, endpoint=None):
        if endpoint is None:
            if (model, provider) not in ENDPOINTS:
                raise OpenDMError("no price/quantization for %s @ %s (add it to ENDPOINTS)" % (model, provider))
            endpoint = ENDPOINTS[(model, provider)]
        if guard is None:
            raise OpenDMError("the openrouter backend is paid: it needs a costguard Guard")
        self.quant, self.price_in, self.price_out = endpoint
        self.guard, self.model, self.provider = guard, model, provider
        self.record_model = "%s@%s/%s" % (model, provider, self.quant)
        self.retries, self.timeout, self.threads = retries, timeout, threads
        self.key, self.session = key, session or requests
        self.lock = threading.Lock()
        self.latencies = []  # (seconds, n_links) per request
        self.n_requests = self.in_tok = self.out_tok = 0
        self.usd = 0.0

    def body(self, it):
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt_item(it)}],
            "temperature": 0, "seed": 0, "max_tokens": 1,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS,
            "reasoning": {"enabled": False},
            "provider": {"order": [self.provider], "allow_fallbacks": False, "require_parameters": True,
                         "quantizations": [self.quant]},
            "usage": {"include": True},
        }

    def estimate_usd(self, body):
        return math.ceil(len(body["messages"][0]["content"]) / CHARS_PER_TOKEN_EST) * self.price_in + self.price_out

    def _one(self, it, key):
        """One link: guard check, call, guard add, P(yes). Thread-safe."""
        body = self.body(it)
        with self.lock:
            self.guard.check(self.estimate_usd(body))
        resp, dt_ = _post_retry(self.session, API_URL, body, self.timeout, self.retries,
                                {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            u = resp["usage"]
            pt, ct = int(u["prompt_tokens"]), int(u["completion_tokens"])
        except (KeyError, TypeError, ValueError):
            raise OpenDMError("response without usage")
        cost = u.get("cost")
        reported = isinstance(cost, (int, float))
        usd = float(cost) if reported else pt * self.price_in + ct * self.price_out
        with self.lock:
            self.guard.add(pt, ct, usd, reported=reported)
            self.n_requests += 1
            self.in_tok += pt
            self.out_tok += ct
            self.usd += usd
            self.latencies.append((dt_, 1))
        prov = resp.get("provider")
        if prov is not None and prov != self.provider:
            raise OpenDMError("answer from provider %r, not the pinned %r" % (prov, self.provider))
        try:
            lp = resp["choices"][0]["logprobs"]["content"][0]
        except (KeyError, IndexError, TypeError):
            raise OpenDMError("response without logprobs")
        top = list(lp.get("top_logprobs") or [])
        if "token" in lp:
            top.append({"token": lp["token"], "logprob": lp.get("logprob")})
        return p_yes(top)

    def p_true(self, items):
        res = [None] * len(items)
        try:
            key = self.key or load_key()
        except OSError as e:
            raise OpenDMError("cannot read the API key: %s" % type(e).__name__)
        err = None
        if self.threads <= 1 or len(items) == 1:
            for j, it in enumerate(items):
                try:
                    res[j] = self._one(it, key)
                except Exception as e:  # noqa: BLE001  (re-raised below with .partial)
                    err = e
                    break
        else:
            with ThreadPoolExecutor(max_workers=min(self.threads, len(items))) as ex:
                futs = [ex.submit(self._one, it, key) for it in items]
                for j, f in enumerate(futs):
                    try:
                        res[j] = f.result()
                    except Exception as e:  # noqa: BLE001
                        err = err or e
                        for g in futs[j + 1:]:
                            g.cancel()
        if err is not None:
            err.partial = res
            raise err
        return res


class PplxBackend:
    """Free backend: the HTTP server src/decider_server.py for perplexity-ai/pplx-decider-v1.2 (on the GPU node).
    No Guard, cost 0. The URL comes from the caller (flag) or OPENDM_PPLX_URL; there is no default host.

    Wire format (src/decider_server.py):
      request   POST <url>  {"model": <model>, "items": [{"question", "true", "false", "state"}, ...]}
      response  200 {"p_true": [float in [0, 1], ...], "margin": [float or null, ...]}  (one per item, same order;
                "margin" is optional)
    batch_size items per request (default 256: all links of one page in one request, so the server can make one
    GPU batch). If one call has more items, up to `threads` requests go out at the same time; the server collects
    them into GPU batches (micro-batching). The answer for one item does not depend on the chunking in the fake;
    on the GPU it can differ slightly (model card)."""
    paid = False

    def __init__(self, url=None, model=PPLX_MODEL, server_id=None, session=None, retries=3, timeout=600,
                 batch_size=256, threads=4):
        url = url or os.environ.get(PPLX_URL_ENV)
        if not url:
            raise OpenDMError("pplx backend: no server URL (flag or %s); there is no default host" % PPLX_URL_ENV)
        self.url, self.model = url, model
        self.server_id = server_id or urlparse(url).netloc or url
        self.record_model = "%s@pplx:%s" % (model, self.server_id)
        if session is None:
            session = requests.Session()
            if urlparse(url).hostname in ("127.0.0.1", "localhost", "::1"):
                session.trust_env = False  # a local server: never through an HTTP proxy from the environment
        self.session, self.retries, self.timeout = session, retries, timeout
        self.batch_size, self.threads = max(1, int(batch_size)), max(1, int(threads))
        self.lock = threading.Lock()
        self.latencies = []
        self.n_requests = self.in_tok = self.out_tok = 0
        self.usd = 0.0

    def to_request(self, items):
        return {"model": self.model, "items": [{"question": it["question"], "true": it["true"],
                                                 "false": it["false"], "state": it["state"]} for it in items]}

    @staticmethod
    def from_response(resp, n):
        """(p list, margin list) from one response. A missing "margin" gives None margins."""
        try:
            ps = [float(p) for p in resp["p_true"]]
        except (KeyError, TypeError, ValueError):
            raise OpenDMError("pplx response without a p_true list")
        if len(ps) != n or not all(0.0 <= p <= 1.0 for p in ps):  # NaN also fails here
            raise OpenDMError("pplx response: %d values for %d items, or a value outside [0, 1]" % (len(ps), n))
        ms = resp.get("margin") if isinstance(resp, dict) else None
        if ms is None:
            ms = [None] * n
        try:
            ms = [None if m is None else float(m) for m in ms]
        except (TypeError, ValueError):
            raise OpenDMError("pplx response: margin is not a list of numbers")
        if len(ms) != n or not all(m is None or math.isfinite(m) for m in ms):
            raise OpenDMError("pplx response: %d margins for %d items, or a margin that is not finite"
                              % (len(ms), n))
        return ps, ms

    def _chunk(self, part):
        resp, dt_ = _post_retry(self.session, self.url, self.to_request(part), self.timeout, self.retries,
                                {"Content-Type": "application/json"})
        with self.lock:
            self.n_requests += 1
            self.latencies.append((dt_, len(part)))
        return self.from_response(resp, len(part))

    def p_true_margin(self, items):
        """(p list, margin list), item order. On an error: .partial / .partial_margin = the answers so far."""
        res, mar = [None] * len(items), [None] * len(items)
        starts = list(range(0, len(items), self.batch_size))
        err = None
        if self.threads <= 1 or len(starts) <= 1:
            for s in starts:
                try:
                    ps, ms = self._chunk(items[s:s + self.batch_size])
                except Exception as e:  # noqa: BLE001  (re-raised below with .partial)
                    err = e
                    break
                res[s:s + len(ps)], mar[s:s + len(ms)] = ps, ms
        else:
            with ThreadPoolExecutor(max_workers=min(self.threads, len(starts))) as ex:
                futs = [ex.submit(self._chunk, items[s:s + self.batch_size]) for s in starts]
                for s, f in zip(starts, futs):
                    try:
                        ps, ms = f.result()
                    except Exception as e:  # noqa: BLE001
                        err = err or e
                        continue
                    res[s:s + len(ps)], mar[s:s + len(ms)] = ps, ms
        if err is not None:
            err.partial, err.partial_margin = res, mar
            raise err
        return res, mar

    def p_true(self, items):
        return self.p_true_margin(items)[0]


def make_backend(name, guard=None, **kw):
    """Backend by name (no default: the caller must name it). kw go to the backend class."""
    if name == "openrouter":
        return OpenRouterBackend(guard, **kw)
    if name == "pplx":
        return PplxBackend(**kw)
    raise OpenDMError("unknown OPENDM backend %r (one of %s)" % (name, ", ".join(BACKENDS)))


class OpenDMScorer:
    """Same interface as src.jev_scorer.JevScorer: score(recs), score_many(recs), n_links / n_hits / n_judged,
    latencies. The backend gives P(true); without `backend` it is an OpenRouterBackend built from the other
    arguments (guard, key, model, provider, session, retries, timeout, threads, endpoint)."""

    def __init__(self, label, name, script, cache_path, guard=None, key=None, model=MODEL, provider=PROVIDER,
                 session=None, retries=3, timeout=60, names=None, threads=16, endpoint=None, backend=None):
        if backend is None:
            backend = OpenRouterBackend(guard, key=key, model=model, provider=provider, session=session,
                                        retries=retries, timeout=timeout, threads=threads, endpoint=endpoint)
        self.backend = backend
        self.label, self.name, self.script = label, name, script
        self.cache = Cache(cache_path)
        self.record_model = backend.record_model
        self.state_version, self.names = 2, names
        self.n_links = self.n_hits = self.n_judged = 0

    # Usage and cost come from the backend
    latencies = property(lambda self: self.backend.latencies)
    n_requests = property(lambda self: self.backend.n_requests)
    in_tok = property(lambda self: self.backend.in_tok)
    out_tok = property(lambda self: self.backend.out_tok)
    usd = property(lambda self: self.backend.usd)
    session = property(lambda self: getattr(self.backend, "session", None))

    def score(self, recs):
        """Probability per link record. Raises OpenDMError / BudgetExceeded; never returns a default value."""
        states = [link_state(r, 2, self.names) for r in recs]
        keys = [cache_key(self.label, s, 2) for s in states]
        todo, seen = [], set()
        for i, k in enumerate(keys):
            if self.cache.get(k) is None and k not in seen:
                seen.add(k)
                todo.append(i)
        self.n_links += len(keys)
        self.n_judged += len(todo)
        self.n_hits += len(keys) - len(todo)
        if todo:
            items = [item(self.name, self.script, states[i]) for i in todo]
            err, mar = None, None
            try:
                if hasattr(self.backend, "p_true_margin"):
                    res, mar = self.backend.p_true_margin(items)
                else:
                    res = self.backend.p_true(items)
            except Exception as e:  # noqa: BLE001  (re-raised below, after the cache write)
                err, res = e, getattr(e, "partial", None) or [None] * len(todo)
                mar = getattr(e, "partial_margin", None)
            mar = mar or [None] * len(todo)
            # Cache in index order; on an error keep only the answers before the first gap (valid answers)
            out = []
            for j, i in enumerate(todo):
                if res[j] is None:
                    break
                out.append((keys[i], res[j], mar[j]))
            if out:
                self.cache.put_many(out, self.record_model)
            if err is not None:
                raise err
        return [self.cache.get(k) for k in keys]

    def score_many(self, recs):
        """Crawler hook: the loop crawler calls this once per fetched page for all links of that page."""
        return self.score(recs)
