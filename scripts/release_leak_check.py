"""Leak check of an exported repository (run by release/make_release.sh before the commit).

python scripts/release_leak_check.py <repo dir>

Fails (exit 1) on: a .env file, a key-like string, a .sqlite or WARC file, an absolute path under the home root,
a string over 300 characters or an HTML tag in a .json, .jsonl or .tsv file,
a name of a study machine in a file name or a text file (as a word; a name inside a web domain or inside a
longer word is web data and is only counted),
an experiment number of the study repository (capital E and 1 to 3 digits as a word, or a small e, two digits and
an underscore) in a file name or a text file, except the entries of NUM_ALLOW.
Lists the files over 5 MB. Runs the text-free release check (src.release.check_release) on a shipped release
data directory, if there is one. It never prints the content of a .env file or a key: only the file and line.
"""
import json
import os
import re
import sys

BIN = (".pdf", ".png", ".jpg", ".parquet", ".gz", ".bin", ".pkl", ".npz", ".pyc")
# The patterns are built from parts so that this file does not match itself.
PATTERNS = {
    # sk- key: not inside a URL slug (for example ".../7328-sk-adnostne")
    "key (s k -)": re.compile(r"(?<![\w\-/.])s" + r"k-[A-Za-z0-9_\-]{20,}"),
    "API key assignment": re.compile("API" + "_KEY" + r"\s*="),
    "HF token name": re.compile("HF" + "_TOKEN"),
    # home path: not inside a URL path (for example "https://example.com/es/home/..." in a seed file)
    "home path": re.compile(r"(?<![\w.\-])/ho" + "me/"),
}
# Names of the study machines, built from parts. A hit is the name as a word (summary_NAME.json is a hit).
# Not a hit: a name inside a web domain (sub.NAME.org, NAME.fr, x-NAME.org) or inside a longer word (web data).
HOSTS = ["lor" + "beer", "ap" + "fel", "abe" + "lie", "as" + "pe", "mis" + "pel", "aka" + "zie", "ara" + "lie",
         "info" + "sun", "fre" + "ia", "fri" + "gga", "ku" + "at"]
HOST_ANY = re.compile(r"(?i)" + "|".join(HOSTS))
HOST_WORD = re.compile(r"(?i)(?<![A-Za-z0-9])(" + "|".join(HOSTS) + r")(?![A-Za-z0-9])")
FILE_EXT = re.compile(r"\.(json|jsonl|tsv|md|txt|log|sh|py|csv|yaml|yml|parquet|gz|out|err|pdf|png)\b", re.I)
# Hits that are web data on purpose: (file, line). Keep this list short; give a reason for each entry.
HOST_ALLOW = set()
# Experiment numbers of the study repository, built from parts so that this file does not match itself.
NUM = re.compile(r"\b" + "E" + r"[0-9]{1,3}\b|\b" + "e" + r"[0-9]{2}_")
# Real data values that look like an experiment number. Each entry: (name, test(rel path, text before, match)).
NUM_ALLOW = [
    ("percent-encoded byte in a web address (non-Latin text in a seed URL)",
     lambda rel, before, m: before.endswith("%")),
    ("salt of the host split hash in src/host_split.py (changing it changes the split)",
     lambda rel, before, m: rel == "src/host_split.py" and before.endswith('SALT = "')),
]
HTML = re.compile(r"<\s*/?\s*(a|p|div|span|html|head|body|script|style|br|img|table|li|ul|meta|link|iframe)\b[^>]*>",
                  re.I)
LONG = 300
BIG = 5 * 1024 * 1024


def host_hits(s):
    """Machine names as words in s, without the names inside a web domain."""
    out = []
    for m in HOST_WORD.finditer(s):
        a, b = m.span()
        prev, nxt = (s[a - 1] if a else ""), s[b:b + 1]
        if prev == "." or prev == "-" or nxt == "-":
            continue  # sub.NAME.tld, x-NAME, NAME-x: part of a domain
        if nxt == "." and re.match(r"\.[A-Za-z]", s[b:b + 2]) and not FILE_EXT.match(s, b):
            continue  # NAME.tld
        out.append(m)
    return out


def walk(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in (".git", "__pycache__", ".pytest_cache", "venv", ".venv")]
        for f in files:
            yield os.path.join(d, f)


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(k)
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


def table_strings(path):
    if path.endswith(".tsv"):
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                for cell in line.rstrip("\n").split("\t"):
                    yield i, cell
    elif path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    for s in strings(json.loads(line)):
                        yield i, s
    else:
        with open(path, encoding="utf-8") as f:
            for s in strings(json.load(f)):
                yield 0, s


def main(root):
    root = os.path.abspath(root)
    fails, big, rel = [], [], lambda p: os.path.relpath(p, root)
    data_dirs, web_host_sub = [], 0
    allowed = {n: 0 for n, _ in NUM_ALLOW}
    for p in walk(root):
        name = os.path.basename(p)
        if NUM.search(rel(p)):
            fails.append("experiment number in a file name: %s" % rel(p))
        if host_hits(rel(p)):
            fails.append("machine name in a file name: %s" % rel(p))
        if name == ".env" or name.endswith(".env"):
            fails.append("env file: %s" % rel(p))
        if ".sqlite" in name or ".warc" in name:
            fails.append("store or WARC file: %s" % rel(p))
        if name == "meta.json" and os.path.exists(os.path.join(os.path.dirname(p), "pages.parquet")):
            data_dirs.append(os.path.dirname(os.path.dirname(p)))
        if os.path.getsize(p) > BIG:
            big.append("%s %.1f MB" % (rel(p), os.path.getsize(p) / 1e6))
        if name.endswith(BIN):
            continue
        try:
            txt = open(p, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        for what, rx in PATTERNS.items():
            for m in rx.finditer(txt):
                line = txt.count("\n", 0, m.start()) + 1
                fails.append("%s: %s line %d" % (what, rel(p), line))  # location only, never the match
        n_word = 0
        for m in host_hits(txt):
            line = txt.count("\n", 0, m.start()) + 1
            if (rel(p), line) in HOST_ALLOW:
                continue
            n_word += 1
            if n_word <= 5:
                fails.append("machine name: %s line %d" % (rel(p), line))
        if n_word > 5:
            fails.append("machine name: %s (%d more lines)" % (rel(p), n_word - 5))
        web_host_sub += len(HOST_ANY.findall(txt)) - n_word
        n_num = 0
        for m in NUM.finditer(txt):
            before = txt[max(0, m.start() - 20):m.start()]
            ok = [n for n, test in NUM_ALLOW if test(rel(p), before, m)]
            if ok:
                allowed[ok[0]] += 1
                continue
            n_num += 1
            if n_num <= 5:
                fails.append("experiment number: %s line %d" % (rel(p), txt.count("\n", 0, m.start()) + 1))
        if n_num > 5:
            fails.append("experiment number: %s (%d more)" % (rel(p), n_num - 5))
        if name.endswith((".json", ".jsonl", ".tsv")):
            n_long = n_html = 0
            for line, s in table_strings(p):
                if len(s) > LONG:
                    n_long += 1
                    if n_long <= 3:
                        fails.append("string over %d chars: %s line %d (len %d)" % (LONG, rel(p), line, len(s)))
                if HTML.search(s):
                    n_html += 1
                    if n_html <= 3:
                        fails.append("HTML tag: %s line %d" % (rel(p), line))
    print("files over 5 MB: %s" % (", ".join(big) if big else "none"))
    print("machine names inside web domains or longer words (web data, allowed): %d" % web_host_sub)
    for n, k in allowed.items():
        print("experiment-number allowlist: %d hits: %s" % (k, n))
    if data_dirs:
        sys.path.insert(0, root)
        from src.release import check_release
        for d in sorted(set(data_dirs)):
            rep = check_release(d)
            print("release data check %s: %s" % (rel(d), json.dumps(rep)[:500]))
            if not rep.get("ok", False):
                fails.append("release data check failed: %s" % rel(d))
    else:
        print("release data check: no release data directory (pages.parquet) is shipped; nothing to check")
    for f in fails:
        print("FAIL " + f)
    print("leak check: %s (%d findings)" % ("FAIL" if fails else "OK", len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "."))
