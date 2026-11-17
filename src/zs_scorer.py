"""Zero-shot GBM link scorer in the crawler (design 6.4 arms 3 and 4, 7.1).

ZeroShotScorer (arm 3, ZS): fixed HistGradientBoostingClassifier on the 25 features of feature set v2
(src.zeroshot.FEATURES_V2). The crawler calls `score_many` once per fetched page, after it has extracted all links
of the page, so `src_n_extracted` is known before the first link of the page gets a score (`link_count = True`).

Link-time sources of the features (one link record `lr` of src.loop_crawler._analyze):
  a_*   GlotLID top 100 on lr["anchor"]                              (anchor text)
  c_*   GlotLID top 100 on lr["ctx_left"] + " " + lr["ctx_right"]    (context, <= 200 characters per side)
  src_* lr["src_lid_label"], lr["src_lid_conf"]                      (GlotLID label of the source page, step 4)
  u_*   lr["dst_url"], lr["src_url"], lr["attrs"]["hreflang"]        (URLs, link attributes)
  same_host, same_regdom                                             (both URLs)
  anchor_len, anchor_words                                           (anchor text)
  src_n_extracted  lr["src_n_extracted"], set by the crawler = distinct in-scope links of the source page, counted
                   before the closed-graph filter (on the live web there is no filter: same value as `n_links`)

OnlineZeroShotScorer (arm 4, ZSL): same features. It keeps the feature row of every scored link, keyed by the
normalized target URL. The crawler calls `observe(norm, fetch_record)` after each fetch. If the fetch has a GlotLID
label, the rows of links to that URL become training pairs (y = label is L with conf >= 0.7). After every K fetches
the scorer refits the GBM on the dev rows (weight 1) plus the crawl pairs (weight w). Only pairs whose target was
fetched before the refit exist at that time: no look-ahead. One worker gives a fixed order, so a replay is
deterministic.
"""
import hashlib
import pickle
import threading
import time

import numpy as np

from src import zeroshot as Z

TOPK = 100
CACHE_MAX = 200000


class ZSError(RuntimeError):
    """A scorer failure. fatal = True: the crawler stops the run, it never scores 0 (as Jev)."""
    fatal = True


def gbm(random_state=0):
    """Model of design 7.1 (same parameters as the first zero-shot runs). random_state: ZSL seed (the main runs used 0)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.1, random_state=random_state)


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _norm_text(t):
    return " ".join((t or "").split())


class ZeroShotScorer:
    link_count = True  # the crawler must set lr["src_n_extracted"] before score_many

    def __init__(self, model, lang, lid_model, thr=0.7):
        self.model, self.lang, self.lid, self.thr = model, lang, lid_model, thr
        self.codes = Z.l_codes(lang)
        self.cache = {}
        self.lock = threading.Lock()
        self.n_links = 0
        self.n_lid_calls = 0
        self.feat_seconds = 0.0
        self.pred_seconds = 0.0

    # ---- features ----
    def _lid_rows(self, texts):
        """GlotLID numbers about L for each text: (P(L), log rank, top1 is L, top1 p, empty). Cached by text."""
        out, todo = [None] * len(texts), {}
        for i, t in enumerate(texts):
            if not t:
                out[i] = (0.0, float(np.log(2)), 0, 0.0, 1)
                continue
            r = self.cache.get(t)
            if r is None:
                todo.setdefault(t, []).append(i)
            else:
                out[i] = r
        if todo:
            keys = list(todo)
            labels, probs = self.lid.predict(keys, k=TOPK)
            self.n_lid_calls += len(keys)
            for t, ls, ps in zip(keys, labels, probs):
                d = Z.lid_feats("x", [x[9:] for x in ls], ps, self.lang)
                r = (d["x_pL"], d["x_logrank"], d["x_top1_is_L"], d["x_top1_p"], d["x_empty"])
                if len(self.cache) < CACHE_MAX:
                    self.cache[t] = r
                for i in todo[t]:
                    out[i] = r
        return out

    def features(self, recs):
        """Feature matrix (n x 25, order FEATURES_V2) of link records. Needs rec["src_n_extracted"]."""
        t0 = time.time()
        a = self._lid_rows([_norm_text(r.get("anchor")) for r in recs])
        c = self._lid_rows([_norm_text((r.get("ctx_left") or "") + " " + (r.get("ctx_right") or "")) for r in recs])
        X = np.zeros((len(recs), len(Z.FEATURES_V2)), dtype=np.float32)
        for i, r in enumerate(recs):
            if r.get("src_n_extracted") is None:
                raise ZSError("link record without src_n_extracted: the crawler did not count the links first")
            d = dict(zip(("a_pL", "a_logrank", "a_top1_is_L", "a_top1_p", "a_empty"), a[i]))
            d.update(zip(("c_pL", "c_logrank", "c_top1_is_L", "c_top1_p", "c_empty"), c[i]))
            d.update(Z.src_feats(r.get("src_lid_label"), r.get("src_lid_conf"), self.lang, self.thr))
            d.update(Z.url_feats(r["dst_url"], r["src_url"], self.codes, r.get("attrs")))
            d.update(Z.other_feats(r, version="v2"))
            X[i] = [d[k] for k in Z.FEATURES_V2]
        self.feat_seconds += time.time() - t0
        return X

    def _predict(self, X):
        t0 = time.time()
        p = self.model.predict_proba(X)[:, 1]
        self.pred_seconds += time.time() - t0
        return p

    # ---- crawler interface ----
    def score_many(self, recs):
        if not recs:
            return []
        with self.lock:
            X = self.features(recs)
            self.n_links += len(recs)
            self._keep(recs, X)
            return [float(s) for s in self._predict(X)]

    def __call__(self, rec):
        return self.score_many([rec])[0]

    def _keep(self, recs, X):
        pass

    def report(self):
        return dict(links_scored=self.n_links, lid_texts=self.n_lid_calls, feature_seconds=round(self.feat_seconds, 1),
                    predict_seconds=round(self.pred_seconds, 1))


class OnlineZeroShotScorer(ZeroShotScorer):
    """Arm 4 (ZSL). base_X, base_y: the dev training rows of the start model (weight 1 each).
    k: refit after every k fetches. weight: weight of one crawl pair. cap: max. crawl pairs in one refit
    (a seeded uniform sample if there are more; sample seed = seed x 1,000,000 + refit number). make_model: a new
    unfitted model; None: gbm(random_state=seed). seed: 0 gives the main runs; the start model is the same
    for all seeds, so a seed changes only the refits (sample and the early-stopping split of the GBM)."""

    def __init__(self, model, lang, lid_model, base_X, base_y, k=500, weight=5.0, cap=50000, thr=0.7,
                 make_model=None, seed=0):
        super().__init__(model, lang, lid_model, thr)
        if k < 1 or weight <= 0 or cap < 1:
            raise ValueError("bad ZSL parameters k=%r weight=%r cap=%r" % (k, weight, cap))
        self.base_X, self.base_y = np.asarray(base_X, dtype=np.float32), np.asarray(base_y, dtype=np.int8)
        self.seed = int(seed)
        self.k, self.weight, self.cap = k, float(weight), int(cap)
        self.make_model = make_model or (lambda: gbm(random_state=self.seed))
        self.pending = {}   # normalized target URL -> list of feature rows (label not known yet)
        self.pairs_X, self.pairs_y, self.pairs_at = [], [], []  # pairs_at: fetch number when the label became known
        self.n_fetches = 0
        self.updates = []

    def _keep(self, recs, X):
        from src.urlnorm import normalize_url
        for r, x in zip(recs, X):
            try:
                n = r.get("dst_norm") or normalize_url(r["dst_url"])
            except ValueError:
                continue
            self.pending.setdefault(n, []).append(x)

    def observe(self, norm, rec):
        """Call once per fetch, after the links of the page got their scores. norm = normalized requested URL
        (the key of `visited`). The label of the target is known only now."""
        with self.lock:
            self.n_fetches += 1
            rows = self.pending.pop(norm, None)
            lab = rec.get("lid_label")
            if rows and lab is not None:
                y = int(lab == self.lang and (rec.get("lid_conf") or 0) >= self.thr)
                self.pairs_X.extend(rows)
                self.pairs_y.extend([y] * len(rows))
                self.pairs_at.extend([self.n_fetches] * len(rows))
            if self.n_fetches % self.k == 0:
                self._refit()

    def _refit(self):
        t0 = time.time()
        n = len(self.pairs_y)
        idx = np.arange(n)
        if n > self.cap:
            idx = np.sort(np.random.default_rng(self.seed * 1000000 + len(self.updates)).choice(n, size=self.cap, replace=False))
        if len(idx):
            Xc = np.stack([self.pairs_X[i] for i in idx]).astype(np.float32)
            yc = np.asarray([self.pairs_y[i] for i in idx], dtype=np.int8)
            X = np.concatenate([self.base_X, Xc])
            y = np.concatenate([self.base_y, yc])
            w = np.concatenate([np.ones(len(self.base_y)), np.full(len(yc), self.weight)])
        else:
            X, y, w, yc = self.base_X, self.base_y, np.ones(len(self.base_y)), np.zeros(0)
        try:
            m = self.make_model().fit(X, y, sample_weight=w)
        except Exception as e:
            raise ZSError("ZSL refit failed at fetch %d: %r" % (self.n_fetches, e))
        self.model = m
        self.updates.append(dict(at_fetch=self.n_fetches, pairs_all=n, pairs_used=int(len(idx)),
                                 pos_used=int(yc.sum()), max_label_fetch=int(max(self.pairs_at)) if n else 0,
                                 n_iter=int(getattr(m, "n_iter_", -1)), seconds=round(time.time() - t0, 2)))

    def report(self):
        d = super().report()
        d.update(k=self.k, weight=self.weight, cap=self.cap, seed=self.seed, fetches_observed=self.n_fetches,
                 pairs=len(self.pairs_y), pairs_pos=int(sum(self.pairs_y)), pending_targets=len(self.pending),
                 refits=len(self.updates), refit_seconds=round(sum(u["seconds"] for u in self.updates), 1),
                 updates=self.updates)
        return d


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)
