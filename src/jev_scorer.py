"""Decision-model link scorer (design 6.4 arm 2, 7.2; D15): TypeSafe Jev Noul = P(link leads to a page in L).

One Noul question per link. State: link URL, anchor text, short context, source page URL. No target page text.
Many links per request (one question per link, each refers to its own state field). Each judgment is cached on disk
(key = label + URL + anchor + context hash), so it is made once. A failed API call is an error, never a "no".
"""
import hashlib
import json
import math
import os
import time

import requests

from src.costguard import BudgetExceeded, Guard  # noqa: F401

BudgetExceeded.fatal = True  # a crawler stops the run on a budget stop

API_URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.14.0"  # pinned version, not the alias (an alias moves)
PRICE_PER_TOKEN = 42e-9  # $42 per billion input tokens; output is free (docs.typesafe.ai/go/models.md, 2026-11-01)
KEY_NAME = "TYPESAFE_AI_API_KEY"
CTX_CHARS, ANCHOR_CHARS, URL_CHARS = 100, 100, 250
CHARS_PER_TOKEN_EST = 2.5  # conservative: more tokens than real text (dry-run bound; the pilot calibrates it)


class JevError(RuntimeError):
    """The API call failed. Never treat this as a "no". fatal = True: a crawler must stop the run."""
    fatal = True


def load_key(env_path=None):
    if os.environ.get(KEY_NAME):
        return os.environ[KEY_NAME]
    env_path = env_path or os.environ.get("LRL_ENV_FILE")  # no default path
    if not env_path:
        raise JevError("%s is not set and LRL_ENV_FILE does not name a key file" % KEY_NAME)
    for line in open(env_path):
        line = line.strip()
        if line.startswith(KEY_NAME + "="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise JevError("%s not found in %s" % (KEY_NAME, env_path))


def _clip(s, n):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n]


# ISO 639-3 code -> English name, for GlotLID labels of source pages. Panel names (config/panel60.tsv) come first.
LANG_NAMES = {
    "eng": "English", "fra": "French", "rus": "Russian", "nob": "Norwegian Bokmal", "ben": "Bengali", "tam": "Tamil",
    "arb": "Arabic", "fin": "Finnish", "uzn": "Northern Uzbek", "mlt": "Maltese", "swe": "Swedish", "sme": "Northern Sami",
    "arz": "Egyptian Arabic", "dsb": "Lower Sorbian", "kum": "Kumyk", "ces": "Czech", "spa": "Spanish", "azj": "North Azerbaijani",
    "lin": "Lingala", "por": "Portuguese", "tur": "Turkish", "deu": "German", "epo": "Esperanto", "heb": "Hebrew",
    "kal": "Kalaallisut", "kaz": "Kazakh", "mya": "Burmese", "vie": "Vietnamese", "ron": "Romanian", "tel": "Telugu",
    "swh": "Swahili", "sms": "Skolt Sami", "sna": "Shona", "ibo": "Igbo", "ary": "Moroccan Arabic", "cmn": "Mandarin Chinese",
    "zul": "Zulu", "ckb": "Central Kurdish", "bul": "Bulgarian", "glg": "Galician", "eus": "Basque", "kin": "Kinyarwanda",
    "ita": "Italian", "nld": "Dutch", "pol": "Polish", "ukr": "Ukrainian", "bel": "Belarusian", "hin": "Hindi",
    "jpn": "Japanese", "kor": "Korean", "fas": "Persian", "urd": "Urdu", "tha": "Thai", "ell": "Greek", "hun": "Hungarian",
    "dan": "Danish", "hrv": "Croatian", "srp": "Serbian", "slk": "Slovak", "slv": "Slovenian", "lit": "Lithuanian",
    "lvs": "Latvian", "ekk": "Estonian", "cat": "Catalan", "isl": "Icelandic", "gle": "Irish", "cym": "Welsh",
    "kat": "Georgian", "hye": "Armenian", "mal": "Malayalam", "kan": "Kannada", "mar": "Marathi", "tat": "Tatar",
    "kir": "Kyrgyz", "khk": "Khalkha Mongolian", "tgk": "Tajik", "uig": "Uyghur", "bak": "Bashkir", "che": "Chechen",
    "oss": "Ossetian", "sah": "Yakut", "krl": "Karelian", "udm": "Udmurt", "inh": "Ingush", "ady": "Adyghe",
    "crh": "Crimean Tatar", "lat": "Latin", "ind": "Indonesian", "zsm": "Standard Malay", "fil": "Filipino",
    "hau": "Hausa", "yor": "Yoruba", "som": "Somali", "amh": "Amharic", "ceb": "Cebuano", "war": "Waray",
    "anp": "Angika", "abk": "Abkhazian", "und": "unknown language",
}


def source_language(label, names=None):
    """Readable source-page language from a GlotLID label, e.g. 'bre_Latn' -> 'Breton (Latin script)'.
    Unknown code: the label itself, never a guess. No label: 'unknown'."""
    if not label:
        return "unknown"
    code, _, script = label.partition("_")
    name = (names or {}).get(label) or LANG_NAMES.get(code)
    scr = SCRIPT_NAMES.get(script)
    if not name:
        return "language code %s" % label
    return "%s (%s script)" % (name, scr) if scr else name


SCRIPT_NAMES = {"Latn": "Latin", "Cyrl": "Cyrillic", "Cans": "Canadian Aboriginal syllabics", "Beng": "Bengali",
                "Copt": "Coptic", "Syrc": "Syriac", "Mymr": "Myanmar", "Arab": "Arabic", "Deva": "Devanagari",
                "Taml": "Tamil", "Hebr": "Hebrew", "Hani": "Han", "Telu": "Telugu", "Grek": "Greek", "Geor": "Georgian"}
STATE_VERSION = 1  # v1 = the Jev pilot state. v2 = v1 + source page language.


def link_state(r, version=1, names=None):
    """State fields of one link record (set B record).
    v1: link URL, anchor, context, source URL. v2 adds `source_page_language` from the GlotLID label of the source
    page (known at link time: the crawler has fetched and classified the source). The source page title is not in
    the link logs, so no version has it. Target page facts are never used."""
    st = _link_state_v1(r)
    if version == 1:
        return st
    if version == 2:
        st["source_page_language"] = source_language(r.get("src_lid_label"), names)
        return st
    raise ValueError("unknown state version %r" % (version,))


def _link_state_v1(r):
    return {
        "link_url": _clip(r["dst_url"], URL_CHARS),
        "anchor_text": _clip(r.get("anchor"), ANCHOR_CHARS),
        "text_before_anchor": _clip((r.get("ctx_left") or "")[-CTX_CHARS:], CTX_CHARS),
        "text_after_anchor": _clip((r.get("ctx_right") or "")[:CTX_CHARS], CTX_CHARS),
        "source_page_url": _clip(r["src_url"], URL_CHARS),
    }


def question(name, script):
    """The Noul for one link. The wording is kept here, in one place. {path} is the state path of the link URL."""
    return {
        "type": "noul",
        "instructions": "The web page behind the link `{path}` is written in %s (%s script)." % (name, script),
        "criteria": {
            "true": "The page behind the link is mainly written in %s, in %s script." % (name, script),
            "false": "The page behind the link is mainly written in a different language, for example English "
                     "or the main language of the country, or it is not a page with running text.",
        },
    }


def cache_key(label, st, version=1):
    """Key = label + URL + anchor + context hash. v1 keys keep the Jev pilot form. v2 keys add the version and every
    state field that v2 adds (the source language), so a v1 judgment is never read as a v2 judgment."""
    h = hashlib.sha1(json.dumps([st["text_before_anchor"], st["text_after_anchor"]], ensure_ascii=False)
                     .encode()).hexdigest()[:12]
    base = "%s\x00%s\x00%s\x00%s" % (label, st["link_url"], st["anchor_text"], h)
    if version != 1:
        base += "\x00v%d\x00%s" % (version, st.get("source_page_language", ""))
    return hashlib.sha1(base.encode()).hexdigest()


class Cache:
    """Append-only JSONL file per label: {"k": key, "p": probability, "m": model}."""

    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for line in open(path):
                try:
                    o = json.loads(line)
                except ValueError:
                    continue  # a torn last line
                self.d[o["k"]] = o["p"]

    def get(self, k):
        return self.d.get(k)

    def put_many(self, items, model):
        """Items: (key, p) or (key, p, margin). The Decider runs: a margin that is not None goes into the line as "margin"
        (the reader keeps only k and p)."""
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a") as f:
            for it in items:
                k, p = it[0], it[1]
                o = {"k": k, "p": p, "m": model}
                if len(it) > 2 and it[2] is not None:
                    o["margin"] = it[2]
                f.write(json.dumps(o) + "\n")
                self.d[k] = p


class JevScorer:
    def __init__(self, label, name, script, cache_path, guard, key=None, model=MODEL, batch_size=40,
                 session=None, retries=3, timeout=120, state_version=1, names=None):
        self.label, self.name, self.script = label, name, script
        self.cache, self.guard, self.model = Cache(cache_path), guard, model
        self.batch_size, self.retries, self.timeout = batch_size, retries, timeout
        self.key, self.session = key, session or requests
        self.q = question(name, script)
        self.state_version, self.names = state_version, names
        self.latencies = []  # (seconds, n_links) per request
        self.n_links = self.n_hits = self.n_judged = 0  # links asked / answered from cache / sent to the API

    def payload(self, states):
        """Request body for a list of link states."""
        ids = ["l%d" % i for i in range(len(states))]
        qs = {}
        for i in ids:
            q = json.loads(json.dumps(self.q))
            q["instructions"] = q["instructions"].replace("{path}", "links.%s.link_url" % i)
            qs[i] = q
        return {"model": self.model, "state": {"links": dict(zip(ids, states))}, "questions": qs}

    def estimate_tokens(self, body):
        return math.ceil(len(json.dumps(body, ensure_ascii=False)) / CHARS_PER_TOKEN_EST)

    def _post(self, body):
        try:
            key = self.key or load_key()
        except OSError as e:
            raise JevError("cannot read the API key: %s" % type(e).__name__)
        err = None
        for a in range(self.retries + 1):
            try:
                t0 = time.time()
                r = self.session.post(API_URL, json=body, timeout=self.timeout,
                                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
                dt_ = time.time() - t0
            except requests.RequestException as e:
                err = "network: %s" % type(e).__name__
                time.sleep(2 ** a)
                continue
            if r.status_code == 200:
                return r.json(), dt_
            err = "HTTP %d: %s" % (r.status_code, r.text[:200])
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(30, float(r.headers.get("retry-after", 2 ** a))))
                continue
            break  # other 4xx: no retry
        raise JevError(err or "unknown")

    def score(self, recs):
        """Probability per link record. Raises JevError / BudgetExceeded; never returns a default value."""
        states = [link_state(r, self.state_version, self.names) for r in recs]
        keys = [cache_key(self.label, s, self.state_version) for s in states]
        todo, seen = [], set()
        for i, k in enumerate(keys):
            if self.cache.get(k) is None and k not in seen:
                seen.add(k)
                todo.append(i)
        self.n_links += len(keys)
        self.n_judged += len(todo)
        self.n_hits += len(keys) - len(todo)
        for b in range(0, len(todo), self.batch_size):
            idx = todo[b:b + self.batch_size]
            body = self.payload([states[i] for i in idx])
            self.guard.check(self.estimate_tokens(body) * PRICE_PER_TOKEN)
            resp, dt_ = self._post(body)
            try:
                u = resp["usage"]
                self.guard.add(u["input_tokens"], u["output_tokens"], u["input_tokens"] * PRICE_PER_TOKEN)
            except (KeyError, TypeError):
                raise JevError("response without usage")
            ans = resp.get("answers") or {}
            out = []
            for j, i in enumerate(idx):
                a = ans.get("l%d" % j)
                if not a or a.get("type") != "noul" or not isinstance(a.get("noul"), (int, float)):
                    raise JevError("missing or malformed answer for l%d" % j)
                out.append((keys[i], float(a["noul"])))
            self.latencies.append((dt_, len(idx)))
            self.cache.put_many(out, resp.get("model", self.model))
        return [self.cache.get(k) for k in keys]

    def score_many(self, recs):
        """Crawler hook: the loop crawler calls this once per fetched page for all links of that page."""
        return self.score(recs)
