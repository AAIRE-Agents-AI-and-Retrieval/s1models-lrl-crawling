"""The budget pilot steps 5 and 7: run the real loop crawler on the stored copy (design 5).

python scripts/replay.py --lang bre_Latn --arm B --arm CN --arm ORACLE --scope seed \
    --store-dir .../e34/store --runs-dir .../e34/runs --share 0.5 [--workers 1] [--tag r1]

Crawler mode of the scored arms ORACLE, JEV, ZS, ZSL: --mode, default CN (novelty factor, D21 A); --mode C gives the
runs before D21 (the Jev crawl pilot, the zero-shot crawl arms C-vs-CN check). B stays FIFO.
Arms: B (FIFO), CN (scorer map models/scorer_map.json), ORACLE (src.store.OracleScorer), JEV, PL (per-language
fastText scorer <pl-model-dir>/pl_<label>_F2.bin, scripts/train_per_language_scorer.py; design 6.4 arm 6, 7.3), ZS (zero-shot GBM, fixed) and ZSL (zero-shot GBM, refit during the
crawl from the GlotLID labels of fetched pages; --zsl-k, --zsl-weight, --zsl-cap). ZS and ZSL take the model
<zs-model-dir>/loo_<label>.pkl for a dev label (leave-one-language-out, the zero-shot training script (not shipped) train). Budget = ceil(share x N_L), N_L = stored site pages of L with status 2xx.
One run at the largest share gives V at every smaller share: with one worker the fetch order
does not depend on the budget, so the run with a smaller budget is a prefix (tested in
tests/test_store.py and checked here with --check-prefix).
After each run: post-filter (design 5.4; robots CCBot flag from the stored robots.txt) and
V(n) (postfilter.unique_verified_curve). Output: <run dir>/summary.json.
--closed-graph (D18 A): links to URLs outside the store are dropped at link extraction
(src.store.ClosedGraph). summary.json gets `closed_graph` (extracted, removed, removed share,
top hosts); <run dir>/closed_graph.json has the counts for every destination host.
OPENDM: open decision model (src/opendm_scorer.py), JEV question and state v2. --opendm-backend (required):
openrouter (P(yes) from the top-20 logprobs, paid, Guard) or pplx (pplx-decider HTTP server, --opendm-pplx-url or
OPENDM_PPLX_URL, cost 0). --opendm-dry: fake client (counts only, no network); --opendm-cache-only: no API.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import lid as lidmod  # noqa
from src import costguard  # noqa
from src.jev_scorer import MODEL as JEV_MODEL, JevScorer  # noqa
from src.loop_crawler import LoopCrawler, load_config, read_seeds, scorer_from_map  # noqa
from src.postfilter import RobotsCache, load_blocklist, run_postfilter, unique_verified_curve  # noqa
from src.store import ClosedGraph, OracleScorer, ReplaySession, Store, store_path  # noqa
from src import zs_scorer  # noqa
from src.rule_scorer import RULES, RuleScorer  # noqa
from src.paths import data_path  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_NAMES = {"Latn": "Latin", "Cyrl": "Cyrillic", "Cans": "Canadian Aboriginal syllabics", "Beng": "Bengali",
                "Copt": "Coptic", "Syrc": "Syriac", "Mymr": "Myanmar", "Arab": "Arabic", "Deva": "Devanagari",
                "Knda": "Kannada", "Mtei": "Meitei Mayek"}  # Knda, Mtei: the Jev runs on 40 languages (D37)
SHARES = (0.10, 0.25, 0.50)


def n_fetchable(path):
    con = sqlite3.connect("file:%s?mode=ro" % path, uri=True)
    n = con.execute("SELECT count(*) FROM pages WHERE kind='site' AND status BETWEEN 200 AND 299").fetchone()[0]
    con.close()
    return n


def fetch_digest(path):
    """SHA-1 of fetches.jsonl without the ts field (the only field that depends on the clock)."""
    h = hashlib.sha1()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            r.pop("ts", None)
            h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


class DrySession:
    """Dry run: a fake Jev client, no network, no cost. The score is a proxy: 0.1 + 0.8 x the ORACLE
    answer for the link URL, so the crawl order is close to the real one. Usage is the payload length / 2.5
    (the conservative token bound of src.jev_scorer; the real count is about 0.91 of it)."""

    def __init__(self, oracle):
        self.oracle, self.chars = oracle, 0

    class _R:
        status_code, headers, text = 200, {}, ""

        def __init__(self, js):
            self._js = js

        def json(self):
            return self._js

    def post(self, url, json=None, **kw):
        import json as _j
        n = len(_j.dumps(json, ensure_ascii=False))
        self.chars += n
        ans = {q: {"type": "noul", "noul": 0.1 + 0.8 * self.oracle({"dst_url": st["link_url"]})}
               for q, st in json["state"]["links"].items()}
        return self._R({"model": JEV_MODEL, "answers": ans, "usage": {"input_tokens": int(n / 2.5), "output_tokens": 0}})


class CacheOnlySession:
    """JEV from the cache only (D21 check): every API request is a cache miss and stops the run.
    No network, no key, no cost."""
    n_posts = 0

    def post(self, url, json=None, **kw):
        CacheOnlySession.n_posts += 1
        from src.jev_scorer import JevError
        raise JevError("cache miss: this fetch order needs %d new Jev scores (cache-only run)"
                       % len(json["state"]["links"]))


def make_jev(lang, a, guard, session=None, store=None, threshold=0.7):
    """JEV arm (design 12, arm 2): Jev state v2, cache per label (one judgment per label + target link state).
    Labels: dev labels and the 20 JEV test labels of config/jev_labels.tsv (design 6.4; the trained-scorer runs open the test
    labels for the main runs). `session` is a test seam (fake client); None means the real API."""
    rows = {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")}
    if rows[lang]["role"] != "dev" and lang not in jev_labels():
        raise SystemExit("JEV arm: %s is not a dev label and not in config/jev_labels*.tsv" % lang)
    names = {l: r["name"] for l, r in rows.items()}
    if a.jev_dry:
        session = DrySession(OracleScorer(store, lang, threshold))
    elif getattr(a, "jev_cache_only", False):
        session = CacheOnlySession()
    os.makedirs(a.jev_cache_dir, exist_ok=True)
    return JevScorer(lang, rows[lang]["name"], SCRIPT_NAMES[rows[lang]["script"]],
                     os.path.join(a.jev_cache_dir, "%s.jsonl" % lang), guard, key="dry" if (a.jev_dry or getattr(a, "jev_cache_only", False)) else a.jev_key, state_version=2,
                     names=names, batch_size=40, session=session)


class OpenDMDryClient:
    """OPENDM dry run: a fake OpenRouter client, no network, no key, no cost. The answer is the ORACLE proxy
    of DrySession (P(yes) = 0.1 + 0.8 x ORACLE). Counts requests, prompt characters and estimated prompt tokens
    (characters / 2.5, the conservative bound of src.jev_scorer)."""

    def __init__(self, oracle):
        import threading
        self.oracle, self.lock = oracle, threading.Lock()
        self.n_posts = self.chars = self.tokens = 0

    def post(self, url, json=None, **kw):
        import re
        text = json["messages"][0]["content"]
        m = re.search(r"^link_url: (.*)$", text, re.M)
        with self.lock:
            p = 0.1 + 0.8 * self.oracle({"dst_url": m.group(1) if m else ""})
            self.n_posts += 1
            self.chars += len(text)
            tok = int(math.ceil(len(text) / 2.5))
            self.tokens += tok
        top = [{"token": "Yes", "logprob": math.log(p)}, {"token": "No", "logprob": math.log(1 - p)}]
        return DrySession._R({"provider": json["provider"]["order"][0], "usage": {"prompt_tokens": tok, "completion_tokens": 1},
                              "choices": [{"logprobs": {"content": [{"token": "Yes", "logprob": math.log(p), "top_logprobs": top}]}}]})


class OpenDMPplxDryClient:
    """OPENDM dry run with the pplx backend: a fake pplx-decider server (no network, no cost). Same oracle proxy as
    OpenDMDryClient; counts requests and the characters of the request JSON."""

    def __init__(self, oracle):
        import threading
        self.oracle, self.lock = oracle, threading.Lock()
        self.n_posts = self.chars = self.tokens = 0

    def post(self, url, json=None, **kw):
        import json as js
        with self.lock:
            ps = [0.1 + 0.8 * self.oracle({"dst_url": it["state"].get("link_url", "")}) for it in json["items"]]
            self.n_posts += 1
            self.chars += len(js.dumps(json, ensure_ascii=False))
        return DrySession._R({"p_true": ps})


class OpenDMCacheOnlyClient:
    """OPENDM from the cache only: every request is a cache miss and stops the run. No network, no key, no cost."""
    n_posts = 0

    def post(self, url, json=None, **kw):
        OpenDMCacheOnlyClient.n_posts += 1
        from src.opendm_scorer import OpenDMError
        raise OpenDMError("cache miss: this fetch order needs a new OPENDM score (cache-only run)")


def make_opendm(lang, a, guard, store=None, threshold=0.7):
    """OPENDM arm: open decision model, the JEV question and state v2; backend from --opendm-backend.
    Same labels as JEV (dev labels and config/jev_labels.tsv). Cache: <opendm-cache-dir>/<model slug>/<label>.jsonl."""
    from src.opendm_scorer import OpenDMScorer, make_backend, model_slug
    rows = {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")}
    if rows[lang]["role"] != "dev" and lang not in jev_labels():
        raise SystemExit("OPENDM arm: %s is not a dev label and not in config/jev_labels*.tsv" % lang)
    be, model = a.opendm_backend, opendm_model(a)
    session = None
    if a.opendm_dry:
        oracle = OracleScorer(store, lang, threshold)
        session = OpenDMPplxDryClient(oracle) if be == "pplx" else OpenDMDryClient(oracle)
    elif a.opendm_cache_only:
        session = OpenDMCacheOnlyClient()
    if be == "openrouter":
        backend = make_backend(be, guard, key="dry" if (a.opendm_dry or a.opendm_cache_only) else None, model=model,
                               provider=a.opendm_provider, session=session, threads=a.opendm_threads)
    else:
        url = a.opendm_pplx_url or os.environ.get("OPENDM_PPLX_URL")
        if not url and (a.opendm_dry or a.opendm_cache_only):
            url = "http://dry.invalid/"  # fake client only; never contacted
        backend = make_backend(be, url=url, model=model, session=session, batch_size=a.opendm_pplx_batch,
                               threads=a.opendm_threads, server_id=a.opendm_pplx_server_id)
    cdir = os.path.join(a.opendm_cache_dir, model_slug(model))
    os.makedirs(cdir, exist_ok=True)
    return OpenDMScorer(lang, rows[lang]["name"], SCRIPT_NAMES[rows[lang]["script"]],
                        os.path.join(cdir, "%s.jsonl" % lang), names={l: r["name"] for l, r in rows.items()},
                        backend=backend)


def opendm_model(a):
    from src.opendm_scorer import MODEL, PPLX_MODEL
    return a.opendm_model or (PPLX_MODEL if a.opendm_backend == "pplx" else MODEL)


def jev_labels():
    """Test labels that the JEV and OPENDM arms accept: the 20 of the main runs (config/jev_labels.tsv) and the other 20 test
    labels of the Jev runs on 40 languages (config/jev_labels_ext.tsv, D37)."""
    out = set()
    for f in ("jev_labels.tsv", "jev_labels_ext.tsv"):
        p = os.path.join(ROOT, "config", f)
        if os.path.exists(p):
            out |= {r["label"] for r in csv.DictReader(open(p), delimiter="\t")}
    return out


def make_pl(lang, a):
    """PL arm (design 6.4 arm 6, 7.3): multiclass fastText model of the label, score P(__label__L), F2."""
    from src.loop_crawler import FastTextScorer
    from src.pl_train import model_path, read_meta
    path = model_path(a.pl_model_dir, lang)
    if not os.path.exists(path):
        raise SystemExit("PL arm: no model %s (train it with scripts/train_per_language_scorer.py)" % path)
    meta = read_meta(a.pl_model_dir, lang) or {}
    info = dict(model_file=path, model_sha1=zs_scorer.file_sha1(path),
                **{k: meta.get(k) for k in ("host_rule", "n_lines", "classes", "store_sites", "split_file")})
    return FastTextScorer(path, lang, fset=2, label_mode="multiclass"), info


def panel_role(lang):
    rows = {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")}
    return rows[lang]["role"]


def make_zs(lang, arm, a, lid_model, threshold=0.7):
    """ZS / ZSL arm. Dev label: the leave-one-language-out model that excludes the label (D14). Other labels:
    the model on all dev labels (`all_dev`)."""
    name = getattr(a, "zs_model_name", None) or ("loo_%s" % lang if panel_role(lang) == "dev" else "all_dev")
    path = os.path.join(a.zs_model_dir, name + ".pkl")
    model = zs_scorer.load_model(path)
    info = dict(model_file=path, model_sha1=zs_scorer.file_sha1(path))
    if arm == "ZS":
        return zs_scorer.ZeroShotScorer(model, lang, lid_model, threshold), info
    tr = os.path.join(a.zs_model_dir, name + "_train.npz")
    z = np.load(tr)
    info.update(train_file=tr, train_sha1=zs_scorer.file_sha1(tr), train_rows=int(len(z["y"])))
    return zs_scorer.OnlineZeroShotScorer(model, lang, lid_model, z["X"], z["y"], k=a.zsl_k, weight=a.zsl_weight,
                                          cap=a.zsl_cap, thr=threshold, seed=getattr(a, "zsl_seed", 0)), info


def run_one(lang, arm, scope, a, cfg, model, store, budget, out):
    if arm == "JEV":  # paid arm: one ledger row per run, written also after a failure
        os.makedirs(out, exist_ok=True)
        with costguard.Guard(a.experiment, "typesafe", JEV_MODEL, run_cap=a.run_cap,
                             output_path=os.path.relpath(out, ROOT) if out.startswith(ROOT) else out,
                             ledger=a.ledger) as g:
            return _run_one(lang, arm, scope, a, cfg, model, store, budget, out, g)
    if arm == "OPENDM" and a.opendm_backend == "openrouter":  # paid backend; a dry or cache-only run writes
        from src.opendm_scorer import ENDPOINTS                 # its row to a ledger in the run dir
        os.makedirs(out, exist_ok=True)
        m = opendm_model(a)
        q = ENDPOINTS.get((m, a.opendm_provider), ("?",))[0]
        led = os.path.join(out, "opendm_nonpaid_costs.csv") if (a.opendm_dry or a.opendm_cache_only) else a.ledger
        with costguard.Guard(a.experiment, "openrouter", "%s@%s/%s" % (m, a.opendm_provider, q),
                             run_cap=a.run_cap, output_path=os.path.relpath(out, ROOT) if out.startswith(ROOT) else out,
                             ledger=led) as g:
            return _run_one(lang, arm, scope, a, cfg, model, store, budget, out, g)
    return _run_one(lang, arm, scope, a, cfg, model, store, budget, out, None)


def _run_one(lang, arm, scope, a, cfg, model, store, budget, out, guard):
    seeds = read_seeds(os.path.join(a.seeds_dir, lang + ".txt"))
    if arm == "B":
        crawler, scorer = "B", None
    elif arm == "CN":
        crawler, scorer = "CN", scorer_from_map(a.scorer_map, lang)
    elif arm == "ORACLE":
        crawler, scorer = getattr(a, "mode", "CN"), OracleScorer(store, lang, cfg["lid_threshold"])
    elif arm == "JEV":
        crawler, scorer = getattr(a, "mode", "CN"), make_jev(lang, a, guard, store=store, threshold=cfg["lid_threshold"])
    elif arm == "OPENDM":
        crawler, scorer = getattr(a, "mode", "CN"), make_opendm(lang, a, guard, store=store, threshold=cfg["lid_threshold"])
    elif arm in ("ZS", "ZSL"):
        crawler, (scorer, zs_info) = getattr(a, "mode", "CN"), make_zs(lang, arm, a, model, cfg["lid_threshold"])
    elif arm == "PL":
        crawler, (scorer, pl_info) = getattr(a, "mode", "CN"), make_pl(lang, a)
    elif arm in RULES:  # simple-rule arms R1, R2 (src/rule_scorer.py)
        crawler, scorer = getattr(a, "mode", "CN"), RuleScorer(arm, lang, cfg["lid_threshold"])
    else:
        raise ValueError(arm)
    os.makedirs(out, exist_ok=True)
    sess = ReplaySession(store, os.path.join(out, "replay_requests.jsonl"))
    cg = ClosedGraph(store, cfg["user_agent"]) if a.closed_graph else None
    fp0 = store.fingerprint()
    t0 = time.time()
    c = LoopCrawler(crawler, lang, seeds, budget, out, scorer=scorer,
                    lid_predict=lambda t: lidmod.predict(model, t), config=cfg, workers=a.workers,
                    host_interval=0.0, scope=scope, session=sess, link_filter=cg)
    n = c.run()
    secs = time.time() - t0
    sess.close()
    os.remove(os.path.join(out, "crawl.warc.gz"))  # bodies are in the store; do not keep a copy
    fetches = [json.loads(l) for l in open(os.path.join(out, "fetches.jsonl"))]
    cache = RobotsCache(store.ccbot_fetcher(), ttl=None)
    rows, rep = run_postfilter(fetches, load_blocklist(), cache)
    curve = unique_verified_curve(rows, budget)
    n_b = sum(1 for r in fetches if r["error"] == "BoundaryMiss")
    fp1 = store.fingerprint()
    n_store_err = sum(1 for r in fetches if r["error"] == "OperationalError")
    if fp0 != fp1 or fp0[2] or n_store_err:
        raise SystemExit("invalid replay %s: store changed during the run (%s -> %s) or %d store read errors"
                         % (out, fp0, fp1, n_store_err))
    res = {"lang": lang, "arm": arm, "crawler": crawler, "mode": crawler, "scope": scope, "budget": budget, "fetches": n,
           "workers": a.workers, "seconds": round(secs, 1), "boundary": n_b, "store_fingerprint": fp0,
           "boundary_rate": n_b / len(fetches) if fetches else None,
           "replay_page_requests": sess.n_page_requests, "replay_boundary_requests": sess.n_boundary,
           "replay_robots_miss": sess.n_robots_miss, "stats": c.stats, "postfilter": rep,
           "verified_rows": sum(1 for r in fetches if r["verified"]),
           "V_final": curve[-1] if curve else 0, "digest": fetch_digest(os.path.join(out, "fetches.jsonl")),
           "curve_points": {str(k): curve[k - 1] for k in sorted({max(1, int(round(budget * f)))
                                                                  for f in (0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.8, 1.0)})
                            if k <= len(curve)}}
    if cg is not None:
        rep_cg = cg.report()
        json.dump(rep_cg, open(os.path.join(out, "closed_graph.json"), "w"), indent=1)
        top = sorted(rep_cg["per_host"].items(), key=lambda kv: -kv[1]["removed"])[:10]
        res["closed_graph"] = dict({k: v for k, v in rep_cg.items() if k != "per_host"},
                                   hosts=len(rep_cg["per_host"]), top_hosts=dict(top))
    if arm == "JEV":
        lat = scorer.latencies
        res["jev"] = {"links_asked": scorer.n_links, "cache_hits": scorer.n_hits, "judgments": scorer.n_judged,
                      "api_calls": guard.calls, "input_tokens": guard.in_tok, "output_tokens": guard.out_tok,
                      "usd": guard.usd, "usd_per_1000_fetches": 1000 * guard.usd / n if n else None,
                      "api_seconds": round(sum(x[0] for x in lat), 1), "model": JEV_MODEL, "state_version": 2}
    if arm == "OPENDM":
        lat, cl = scorer.latencies, scorer.session
        usd = guard.usd if guard is not None else 0.0  # pplx backend: no Guard, cost 0
        res["opendm"] = {"links_asked": scorer.n_links, "cache_hits": scorer.n_hits, "judgments": scorer.n_judged,
                         "requests": scorer.n_requests, "input_tokens": scorer.in_tok, "output_tokens": scorer.out_tok,
                         "usd": usd, "usd_source": guard.usd_source if guard is not None else "none",
                         "model": scorer.record_model, "backend": a.opendm_backend,
                         "usd_per_1000_fetches": 1000 * usd / n if n else None, "state_version": 2,
                         "api_seconds": round(sum(x[0] for x in lat), 1), "dry": bool(a.opendm_dry),
                         "dry_prompt_chars": getattr(cl, "chars", None)}
    if arm in ("ZS", "ZSL"):
        res["zs"] = dict(zs_info, arm=arm, **scorer.report())
        nx = [r["n_extracted"] for r in fetches if "n_extracted" in r]
        res["zs"]["n_extracted_mean"] = sum(nx) / len(nx) if nx else None
        res["zs"]["n_links_mean"] = (sum(r["n_links"] for r in fetches if "n_extracted" in r) / len(nx)) if nx else None
    if arm == "PL":
        res["pl"] = pl_info
    if arm in RULES:
        res["rule"] = scorer.report()
    json.dump(curve, open(os.path.join(out, "curve.json"), "w"))
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
    return res, curve


SCORED = ("ORACLE", "JEV", "ZS", "ZSL", "PL") + RULES + ("OPENDM",)


def run_dir(runs_dir, arm, mode, scope, closed_graph, share, workers, tag, lang):
    """<runs-dir>/<ARM>[-CN]_<scope>[_cg]_s<share>_w<workers>_<tag>/<lang> (the per-language scorer arm adds PL)."""
    an = arm + "-CN" if (mode == "CN" and arm in SCORED) else arm
    return os.path.join(runs_dir, "%s_%s%s_s%g_w%d_%s" % (an, scope, "_cg" if closed_graph else "", share,
                                                         workers, tag), lang)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", action="append", required=True)
    ap.add_argument("--arm", action="append", required=True, choices=["B", "CN", "ORACLE", "JEV", "ZS", "ZSL", "PL"] + list(RULES) + ["OPENDM"])
    ap.add_argument("--scope", default="seed", choices=["seed", "open"])
    ap.add_argument("--store-dir", default=None, help="store dir (required unless --release-dir)")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--seeds-dir", default=os.path.join(ROOT, "data", "dev_split", "batch1", "seeds"))
    ap.add_argument("--scorer-map", default=os.path.join(ROOT, "models", "scorer_map.json"))
    ap.add_argument("--share", type=float, default=max(SHARES))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--closed-graph", action="store_true", help="D18 A: drop links to URLs outside the store")
    ap.add_argument("--jev-cache-dir", default=os.path.join(ROOT, "cache", "e48"))
    ap.add_argument("--jev-key", default=None, help="API key; default: env TYPESAFE_AI_API_KEY or the key file named by env LRL_ENV_FILE")
    ap.add_argument("--jev-dry", action="store_true", help="JEV arm with a fake client (oracle proxy), no cost")
    ap.add_argument("--experiment", default="jev-in-crawl-pilot")
    ap.add_argument("--run-cap", type=float, default=10.0, help="USD cap of one JEV run (guard)")
    ap.add_argument("--ledger", default=costguard.LEDGER)
    ap.add_argument("--zs-model-dir", default=data_path("models", "e37"),
                    help="ZS/ZSL: dir with loo_<label>.pkl, loo_<label>_train.npz, all_dev.pkl")
    ap.add_argument("--zs-model-name", default=None,
                    help="ZS/ZSL: file stem in --zs-model-dir for all labels (zs_final); default: loo_<label> for dev, all_dev")
    ap.add_argument("--mode", choices=["C", "CN"], default="CN",
                    help="crawler mode of the scored arms ORACLE, JEV, ZS, ZSL. Default CN (novelty factor, design 6.3, "
                         "D21 A; run dir <ARM>-CN_...). C: no novelty factor (runs before D21, C-vs-CN check)")
    ap.add_argument("--jev-cache-only", action="store_true",
                    help="JEV: scores from the cache only; a cache miss stops the run (no API, no key)")
    ap.add_argument("--pl-model-dir", default=os.path.join(ROOT, "models", "per_language"),
                    help="PL: dir with pl_<label>_F2.bin (scripts/train_per_language_scorer.py)")
    ap.add_argument("--zsl-k", type=int, default=500, help="ZSL: refit after every K fetches")
    ap.add_argument("--zsl-weight", type=float, default=5.0, help="ZSL: weight of one crawl pair (dev rows: 1)")
    ap.add_argument("--zsl-cap", type=int, default=50000, help="ZSL: max. crawl pairs per refit (seeded sample)")
    ap.add_argument("--zsl-seed", type=int, default=0, help="ZSL: seed of the refits (0)")
    ap.add_argument("--release-dir", default=None,
                    help="the text-free export: text-free replay from the release files <dir>/<label>/ (src.release); arms B, ORACLE, "
                         "ZS, ZSL, R1, R2. --store-dir is not read in this mode")
    ap.add_argument("--score-table", default=None,
                    help="the release extension point, text-free mode only: per-link score table (TSV: norm, score; "
                         "optional label, src_norm) for the arms JEV and PL (src.release_replay.ScoreTableScorer). "
                         "Not shipped")
    ap.add_argument("--opendm-backend", choices=("openrouter", "pplx"), default=None,
                    help="OPENDM: scoring backend; no default, required with --arm OPENDM")
    ap.add_argument("--opendm-pplx-url", default=None,
                    help="OPENDM pplx backend: pplx-decider server URL (else OPENDM_PPLX_URL); no default host")
    ap.add_argument("--opendm-pplx-batch", type=int, default=256,
                    help="OPENDM pplx backend: max links per request (default 256: all links of one page in one "
                         "request; the server makes the GPU batches)")
    ap.add_argument("--opendm-pplx-server-id", default=None,
                    help="OPENDM pplx backend: fixed server id for the cache field m = <model>@pplx:<id> "
                         "(default: host:port of the URL)")
    ap.add_argument("--opendm-model", default=None,
                    help="OPENDM: model id (default: google/gemma-4-26b-a4b-it for openrouter, "
                         "perplexity-ai/pplx-decider-v1.2 for pplx)")
    ap.add_argument("--opendm-provider", default="NextBit", help="OPENDM: pinned provider (no fallback)")
    ap.add_argument("--opendm-cache-dir", default=os.path.join(ROOT, "cache", "opendm"),
                    help="OPENDM: cache root; the cache is <dir>/<model slug>/<label>.jsonl")
    ap.add_argument("--opendm-threads", type=int, default=16,
                    help="OPENDM: parallel requests for the links of one page (pplx: parallel chunks of "
                         "--opendm-pplx-batch links)")
    ap.add_argument("--opendm-dry", action="store_true",
                    help="OPENDM with a fake client (oracle proxy): counts requests and tokens, no network, no cost")
    ap.add_argument("--opendm-cache-only", action="store_true",
                    help="OPENDM: scores from the cache only; a cache miss stops the run (no API, no key)")
    a = ap.parse_args(argv)
    if not a.release_dir and not a.store_dir:
        ap.error("--store-dir is required (or --release-dir for the text-free mode)")
    if "OPENDM" in a.arm and not a.opendm_backend:
        ap.error("--arm OPENDM needs --opendm-backend (openrouter or pplx)")
    if a.score_table and not a.release_dir:
        ap.error("--score-table needs --release-dir (text-free mode)")
    if a.release_dir:  # text-free mode (no store, no GlotLID model)
        from src.release_replay import main_release
        return main_release(a, run_dir, make_zs)
    cfg = load_config()
    model = lidmod.load_model(cfg["glotlid_model_path"])
    for lang in a.lang:
        sp = store_path(a.store_dir, lang)
        store = Store(sp)
        nl = n_fetchable(sp)
        budget = int(math.ceil(a.share * nl))
        for arm in a.arm:
            out = run_dir(a.runs_dir, arm, a.mode, a.scope, a.closed_graph, a.share, a.workers, a.tag, lang)
            res, curve = run_one(lang, arm, a.scope, a, cfg, model, store, budget, out)
            vs = {("%g" % f): curve[int(math.ceil(f * nl)) - 1] for f in SHARES if f <= a.share + 1e-9}
            res.update(N_L=nl, share=a.share, V_at_share=vs)
            json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1)
            print(json.dumps(dict({k: res[k] for k in ("lang", "arm", "scope", "budget", "fetches", "boundary_rate",
                                                       "V_at_share", "seconds", "digest")},
                                  removed_share=res.get("closed_graph", {}).get("removed_share"))), flush=True)


if __name__ == "__main__":
    main()
