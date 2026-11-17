"""Build, label and replay (arm B) the test-bed stores of the 40 test labels on two run hosts.

Runs on a control machine. It starts jobs on the hosts over ssh (setsid nohup, each job under scripts/watchdog.py) and
reads their state from files on the hosts. All state is on the hosts, so the controller can stop and start
again at any time (resume = start it again).

    python scripts/build_needs_live_web/build_controller.py plan            # write data/test_split/plan.tsv (label, host, order)
    python scripts/build_needs_live_web/build_controller.py status          # one poll, print the state per label
    setsid nohup python scripts/build_needs_live_web/build_controller.py run > ../lrl-crawl-data/test_split/controller.log 2>&1 < /dev/null &

Per label (design 5.3-5.7, dev batch 1 settings): site (cap 2,000, raise 10,000) -> one-hop (per-host 25) -> label
(GlotLID, one pass) -> chmod a-w -> replay B (share 0.1, closed graph, 1 worker, tag r1).

Rules of the scheduler:
- Site jobs: at most MAX_SITE per host. Two labels that share a sampled host never run their site phase at
  the same time (each process has its own 1 s host limiter). Start a site job only if free disk >
  MIN_FREE_GB + START_RESERVE_GB + PER_JOB_GB x (running site jobs).
- One-hop: one process at a time over both hosts (one-hop hosts overlap between labels). A one-hop job takes
  all labels of one host that wait for it.
- One-hop vs site: a one-hop job drops each label whose candidate netlocs (file <lang>.onehop.jsonl) overlap a
  sampled host of a label whose site job runs (any host); a site job does not start while a running one-hop
  job fetches one of its sampled hosts (see overlap()). Reason: the host limiter is per process.
- Label and replay: one of each at a time per host (GlotLID 1.7 GB per process).
- Host A: while the Jev CN pilot processes run, at most HOST_A_E55_MAX of our jobs in total (brief).
The plan file is read again in each loop: edit it to move a label that has not started.

dev batch 3 (--exp e74): the same pipeline and rules for the 14 dev labels without a store (card D35 A). Other dirs
(data/dev_split/batch3, ~/lrl-crawl-data/dev_split/batch3, ~/lrl-crawl-e74), a min-free limit per host, a memory backstop per host
(host B: systemd-run scope MemoryMax; host A: ulimit -v, no linger) and at most 4 site jobs on host A.
Without --exp, the behaviour is the test bed (unchanged).
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = next(p for p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
     if os.path.isdir(os.path.join(p, "src")))  # repo root; the release: also from scripts/<subdir>/
PLAN = os.path.join(ROOT, "data", "test_split", "plan.tsv")
SAMPLE = os.path.join(ROOT, "data", "test_split", "sample.json")
SEEDS = "data/test_split/seeds"
EXP = "test"
# Home dir on the control machine and the hosts (same user): env LRL_HOST_HOME, else ~
HOME = os.environ.get("LRL_HOST_HOME") or os.path.expanduser("~")
# Dir of build_store.py and label_pages.py, relative to the repo root (scripts/ or scripts/build_needs_live_web/)
BUILD = os.path.relpath(os.path.dirname(os.path.abspath(__file__)), ROOT)
CODE = HOME + "/lrl-crawl-e38"
D = HOME + "/lrl-crawl-data/test_split"
MODEL = HOME + "/lrl-crawl-data/models/model_v3.bin"
# Ssh names of the two run hosts (no machine names in the code): env LRL_HOST_A, LRL_HOST_B
HOST_A = os.environ.get("LRL_HOST_A") or "hostA"
HOST_B = os.environ.get("LRL_HOST_B") or "hostB"
HOSTS = {HOST_A: {"py": HOME + "/lrl-crawl-e44/venv/bin/python", "max_site": 5},
         HOST_B: {"py": HOME + "/lrl-crawl-data/venv/bin/python", "max_site": 5}}
HOST_A_E55_MAX = 2
MIN_FREE_GB = 40
START_RESERVE_GB = 5
PER_JOB_GB = 3
MIN_MEM_GB = 5
CAP, CAP_RAISE, PER_HOST = 2000, 10000, 25

# Labels that must stay on one host (they share sampled hosts; see conflicts()). They go to host B.
HOST_B_LABELS = ["maz_Latn", "crk_Latn", "moh_Latn", "xal_Cyrl", "mni_Mtei", "otw_Latn", "mnw_Mymr", "ady_Cyrl",
          "zyb_Latn", "aii_Syrc", "mns_Cyrl", "ikt_Latn", "cak_Latn", "fon_Latn", "efi_Latn", "gor_Latn",
          "doi_Deva", "hnj_Latn", "rmn_Latn", "lez_Cyrl", "ewe_Latn", "uzs_Arab", "lld_Latn", "tcy_Knda",
          "pfl_Latn", "shn_Mymr", "yua_Latn"]


# Dev labels without a store (bre ike chv; dev batch 2: mak wsg xmf have one).
E74_OLD = ["bre_Latn", "ike_Cans", "chv_Cyrl", "mak_Latn", "wsg_Telu", "xmf_Geor"]
E74_HOST_B_LABELS = ["atj_Latn", "kaa_Cyrl", "fij_Latn", "rmc_Latn", "ksw_Mymr", "ium_Latn", "qxl_Latn"]
E74_HOSTS = {HOST_A: {"max_site": 4, "min_free": 25,
                       "wrap": {"site": "ulimit -v 8000000 && ", "other": "ulimit -v 16000000 && "}},
             HOST_B: {"max_site": 5, "min_free": 20,
                        "wrap": {"site": "systemd-run --user --scope -q -p MemoryMax=3G -- ",
                                 "other": "systemd-run --user --scope -q -p MemoryMax=5G -- "}}}


def configure(exp):
    """Set the module constants for one experiment ("test" = default, "dev")."""
    global EXP, PLAN, SAMPLE, SEEDS, CODE, D, HOSTS, HOST_B_LABELS, NETS, POLL
    if exp == "test":
        return
    if exp != "dev":
        raise ValueError(exp)
    EXP = exp
    PLAN = os.path.join(ROOT, "data", "dev_split", "batch3", "plan.tsv")
    SAMPLE = os.path.join(ROOT, "data", "dev_split", "batch3", "sample.json")
    SEEDS = "data/dev_split/batch3/seeds"
    CODE = HOME + "/lrl-crawl-e74"
    D = HOME + "/lrl-crawl-data/dev_split/batch3"
    HOSTS = {h: dict(HOSTS[h], **E74_HOSTS[h]) for h in HOSTS}
    HOST_B_LABELS = list(E74_HOST_B_LABELS)
    NETS = NETS_T % D
    POLL = POLL_T % D


def min_free(host):
    return HOSTS[host].get("min_free", MIN_FREE_GB)


def wrap(host, name):
    w = HOSTS[host].get("wrap") or {}
    return w.get("site" if name.startswith("site_") else "other", "")


def docs_count():
    return {r["label"]: int(r["docs"]) for r in csv.DictReader(open(os.path.join(ROOT, "docs", "panel_all_labels.tsv")),
                                                               delimiter="\t")}


def test_labels():
    if EXP == "dev":
        return [r["label"] for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")),
                                                   delimiter="\t") if r["role"] == "dev" and r["label"] not in E74_OLD]
    return [r["label"] for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")
            if r["role"] == "test"]


def write_plan(path=None):
    path = path or PLAN
    docs = docs_count()
    labels = sorted(test_labels(), key=lambda l: (docs[l], l))
    with open(path, "w") as f:
        f.write("label\thost\torder\tdocs\n")
        for i, l in enumerate(labels):
            f.write("%s\t%s\t%d\t%d\n" % (l, HOST_B if l in HOST_B_LABELS else HOST_A, i + 1, docs[l]))


def read_plan(path=None):
    path = path or PLAN
    return [dict(r, order=int(r["order"])) for r in csv.DictReader(open(path), delimiter="\t")]


def conflicts(sample):
    """{label: set of labels that share a sampled host}."""
    by_host = {}
    for l, v in sample.items():
        for s in v["sampled"]:
            by_host.setdefault(s["host"], set()).add(l)
    out = {l: set() for l in sample}
    for ls in by_host.values():
        for l in ls:
            out[l] |= ls - {l}
    return out


def norm_net(n):
    n = n.lower().split(":")[0]
    return n[4:] if n.startswith("www.") else n


def overlap(nets, hosts):
    """True if a netloc of nets is a host of hosts, in its scope (subdomain), or the parent of one."""
    nets = {norm_net(n) for n in nets}
    for h in {norm_net(x) for x in hosts}:
        for n in nets:
            if n == h or n.endswith("." + h) or h.endswith("." + n):
                return True
    return False


def sampled_hosts(sample):
    return {l: {s["host"] for s in v["sampled"]} for l, v in sample.items()}


# ------------------------------------------------------------------ remote
NETS_T = r'''
import gzip, json, os, sys
from urllib.parse import urlsplit
p = %r + "/store/" + sys.argv[1] + ".onehop.jsonl"
f = gzip.open(p + ".gz", "rt") if (not os.path.exists(p) and os.path.exists(p + ".gz")) else open(p)
print(json.dumps(sorted({urlsplit(json.loads(l)["url"]).netloc.lower() for l in f})))
'''
NETS = NETS_T % D


def remote_netlocs(host, label):
    return set(json.loads(ssh(host, "python3 - %s" % shlex.quote(label), NETS, timeout=300)))


POLL_T = r'''
import glob, json, os
D = %r
out = {"jobs": {}, "batches": {}}
st = os.statvfs(D)
out["free_gb"] = st.f_bavail * st.f_frsize / 2**30
m = dict(l.split(":", 1) for l in open("/proc/meminfo"))
out["mem_avail_gb"] = int(m["MemAvailable"].split()[0]) / 2**20
for f in glob.glob(D + "/jobs/*.sh"):
    n = os.path.basename(f)[:-3]
    j = {"rc": None, "alive": False, "starting": not os.path.exists(D + "/jobs/%%s.pid" %% n)}
    try:
        pid = int(open(D + "/jobs/%%s.pid" %% n).read().split()[0])
        j["pid"] = pid
        try:
            j["alive"] = (n + ".sh") in open("/proc/%%d/cmdline" %% pid).read()
        except OSError:
            pass
    except (OSError, ValueError, IndexError):
        pass
    if os.path.exists(D + "/jobs/%%s.rc" %% n):
        j["rc"] = int(open(D + "/jobs/%%s.rc" %% n).read().strip() or 1)
    out["jobs"][n] = j
for f in glob.glob(D + "/jobs/onehop_*.labels"):
    out["batches"][os.path.basename(f)[:-7]] = open(f).read().split()
e55 = False
for p in glob.glob("/proc/[0-9]*/cmdline"):
    try:
        if b"lrl-crawl-e55" in open(p, "rb").read():
            e55 = True
            break
    except OSError:
        pass
out["e55"] = e55
print(json.dumps(out))
'''
POLL = POLL_T % D


def ssh(host, cmd, inp=None, timeout=120):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host, cmd], input=inp,
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError("ssh %s failed rc=%d: %s" % (host, r.returncode, r.stderr[-500:]))
    return r.stdout


def poll(host):
    return json.loads(ssh(host, "mkdir -p %s/jobs %s/logs %s/store %s/runs && python3 -" % (D, D, D, D), POLL))


def job_script(host, name, cmd):
    return """#!/bin/bash
echo $$ > {D}/jobs/{name}.pid
cd {CODE}
export LRL_GLOTLID_MODEL={MODEL}
echo "$(date -u +%FT%TZ) start {name} host={host}"
{cmd}
rc=$?
echo "$(date -u +%FT%TZ) end {name} rc=$rc"
echo $rc > {D}/jobs/{name}.rc
""".format(D=D, name=name, CODE=CODE, MODEL=MODEL, host=host, cmd=cmd)


def start(host, name, cmd, extra_files=None):
    ssh(host, "cat > %s/jobs/%s.sh" % (D, name), job_script(host, name, cmd))
    for path, text in (extra_files or {}).items():
        ssh(host, "cat > %s" % shlex.quote(path), text)
    # No "cd x && ..." here: "a && b &" backgrounds a subshell that keeps the ssh channel open
    ssh(host, "setsid nohup bash %s/jobs/%s.sh > %s/logs/%s.log 2>&1 < /dev/null &" % (D, name, D, name))


def wd(host, name, rss, disk_path, max_disk):
    return ("%s%s scripts/watchdog.py --max-rss-gb %g --max-disk-gb %g --min-free-gb %d --disk-path %s --interval 60"
            " --log %s/logs/wd_%s.log --" % (wrap(host, name), HOSTS[host]["py"], rss, max_disk, min_free(host),
                                             disk_path, D, name))


def cmd_site(host, l):
    return ("%s nice -n 10 %s {B}/build_store.py site --lang %s --seeds %s/%s.txt --store-dir %s/store"
            " --cap %d --cap-raise %d" % (wd(host, "site_" + l, 2, D + "/store", 50), HOSTS[host]["py"], l, SEEDS, l, D,
                                          CAP, CAP_RAISE)).replace("{B}", BUILD)


def cmd_onehop(host, name, labels):
    args = " ".join("--lang " + l for l in labels)
    gz = " && ".join("gzip -f %s/store/%s.onehop.jsonl" % (D, l) for l in labels)
    return ("%s nice -n 10 %s {B}/build_store.py onehop %s --store-dir %s/store --per-host %d"
            " && cp %s/store/onehop_info.json %s/store/%s_info.json && %s"
            % (wd(host, name, 4, D + "/store", 50), HOSTS[host]["py"], args, D, PER_HOST, D, D, name, gz)).replace("{B}", BUILD)


def cmd_label(host, l):
    return ("%s nice -n 10 %s {B}/label_pages.py --lang %s --store-dir %s/store && chmod a-w %s/store/%s.sqlite"
            % (wd(host, "label_" + l, 4, D + "/store", 50), HOSTS[host]["py"], l, D, D, l)).replace("{B}", BUILD)


def cmd_replay(host, l):
    return ("%s nice -n 10 %s scripts/replay.py --lang %s --arm B --seeds-dir %s --store-dir %s/store"
            " --runs-dir %s/runs --share 0.1 --closed-graph --tag r1"
            % (wd(host, "replay_" + l, 4, D + "/runs", 5), HOSTS[host]["py"], l, SEEDS, D, D))


# ------------------------------------------------------------------ state
def job_state(jobs, name):
    j = jobs.get(name)
    if j is None:
        return None
    if j["rc"] is not None:
        return "ok" if j["rc"] == 0 else "failed"
    return "run" if (j["alive"] or j.get("starting")) else "lost"


def label_state(st, l):
    """St = poll() of the label's host. Returns (stage, state): stage in site/onehop/label/replay/done."""
    jobs = st["jobs"]
    for stage in ("site", "onehop", "label", "replay"):
        if stage == "onehop":
            names = [b for b, ls in st["batches"].items() if l in ls]
            s = job_state(jobs, names[-1]) if names else None
        else:
            s = job_state(jobs, "%s_%s" % (stage, l))
        if s != "ok":
            return stage, s  # s None = not started
    return "done", "ok"


def states(plan, polls):
    return {r["label"]: label_state(polls[r["host"]], r["label"]) for r in plan if r["host"] in polls}


def step(plan, polls, conf, log=print, dry=False, shosts=None, netlocs=None):
    """One scheduler step. Returns the list of (host, job name) started."""
    started = []
    shosts = shosts or {}
    host_of = {r["label"]: r["host"] for r in plan}
    cache = netlocs if netlocs is not None else remote_netlocs
    st = states(plan, polls)
    run_site = {l for l, s in st.items() if s == ("site", "run")}
    run_oh = {l for l, s in st.items() if s == ("onehop", "run")}

    def oh_blocked(l):
        """Reason why a one-hop job for l must wait (a site job runs on a host l fetches), else None."""
        busy = set().union(*[shosts.get(x, set()) for x in run_site]) if run_site else set()
        if not busy:
            return None
        try:
            return "a running site job covers a netloc of its candidates" if overlap(cache(host_of[l], l), busy) else None
        except Exception as e:
            return "netlocs unknown (%r)" % (e,)

    def site_blocked(l):
        """Label of a running one-hop job that fetches a sampled host of l, else None."""
        for x in run_oh:
            try:
                if overlap(cache(host_of[x], x), shosts.get(l, set())):
                    return x
            except Exception:
                return x
        return None
    by_order = sorted(plan, key=lambda r: r["order"])
    running = {h: sum(1 for j in p["jobs"].values() if job_state({"x": j}, "x") == "run") for h, p in polls.items()}

    def can(host):
        if host == HOST_A and polls[host]["e55"]:
            return running[host] < HOST_A_E55_MAX
        return True

    def go(host, name, cmd, extra=None):
        log("start %s %s" % (host, name))
        if not dry:
            start(host, name, cmd, extra)
        running[host] += 1
        started.append((host, name))

    for host, p in polls.items():
        mine = [r["label"] for r in by_order if r["host"] == host]
        # Replay, then label: finish the pipeline first
        for stage, mk in (("replay", cmd_replay), ("label", cmd_label)):
            if any(st[l] == (stage, "run") for l in mine):
                continue
            todo = [l for l in mine if st[l] == (stage, None)]
            if todo and can(host) and p["mem_avail_gb"] > MIN_MEM_GB:
                go(host, "%s_%s" % (stage, todo[0]), mk(host, todo[0]))
    # One-hop: one process over both hosts
    if not any(s == ("onehop", "run") for s in st.values()):
        ready = [r for r in by_order if st[r["label"]] == ("onehop", None) and r["host"] in polls]
        # Take the first host (by label order) that has a waiting label that is not blocked
        free = {}
        for r in ready:
            why = oh_blocked(r["label"])
            if why:
                log("defer onehop %s: %s" % (r["label"], why))
            elif can(r["host"]):
                free.setdefault(r["host"], []).append(r["label"])
        if free:
            host = next(r["host"] for r in ready if r["host"] in free)
            labels = free[host]
            if labels:
                n = 1 + max([int(b.split("_")[1]) for p in polls.values() for b in p["batches"]] + [0])
                name = "onehop_%d" % n
                go(host, name, cmd_onehop(host, name, labels),
                   {"%s/jobs/%s.labels" % (D, name): " ".join(labels) + "\n"})
                run_oh |= set(labels)
    # Site
    for host, p in polls.items():
        for r in by_order:
            l = r["label"]
            if r["host"] != host or st[l] != ("site", None):
                continue
            n_site = sum(1 for x in run_site if x in {q["label"] for q in plan if q["host"] == host})
            if n_site >= HOSTS[host]["max_site"] or not can(host):
                break
            if p["free_gb"] <= min_free(host) + START_RESERVE_GB + PER_JOB_GB * n_site:
                log("%s: free disk %.1f GB too low to start %s" % (host, p["free_gb"], l))
                break
            if conf.get(l, set()) & run_site:
                continue  # a shared sampled host is in a running site job
            x = site_blocked(l)
            if x:
                log("defer site %s: running onehop of %s fetches a sampled host" % (l, x))
                continue
            go(host, "site_" + l, cmd_site(host, l))
            run_site.add(l)
    return started


def summary_line(plan, polls):
    st = states(plan, polls)
    c = {}
    for s in st.values():
        k = "%s:%s" % s
        c[k] = c.get(k, 0) + 1
    hs = " ".join("%s free=%.1fGB mem=%.1fGB e55=%s" % (h, p["free_gb"], p["mem_avail_gb"], p["e55"])
                  for h, p in polls.items())
    return "%s | %s" % (hs, " ".join("%s=%d" % kv for kv in sorted(c.items())))


def write_status(plan, polls, path):
    st = states(plan, polls)
    with open(path, "w") as f:
        f.write("label\thost\torder\tstage\tstate\n")
        for r in sorted(plan, key=lambda r: r["order"]):
            s = st.get(r["label"], ("?", "?"))
            f.write("%s\t%s\t%d\t%s\t%s\n" % (r["label"], r["host"], r["order"], s[0], s[1]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "status", "run"])
    ap.add_argument("--interval", type=float, default=120)
    ap.add_argument("--status-out")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--exp", choices=["test", "dev"], default="test")
    a = ap.parse_args(argv)
    configure(a.exp)
    a.status_out = a.status_out or HOME + "/lrl-crawl-data/%s/status.tsv" % a.exp
    if a.cmd == "plan":
        write_plan()
        return
    sample = json.load(open(SAMPLE))["labels"]
    conf = conflicts(sample)
    shosts = sampled_hosts(sample)
    nets_cache = {}

    def netlocs(h, l):
        if l not in nets_cache:
            nets_cache[l] = remote_netlocs(h, l)
        return nets_cache[l]

    os.makedirs(os.path.dirname(a.status_out), exist_ok=True)
    while True:
        plan = read_plan()
        polls = {}
        for h in HOSTS:
            try:
                polls[h] = poll(h)
            except Exception as e:  # a host that does not answer: skip it in this loop
                print(time.strftime("%FT%TZ", time.gmtime()), "poll", h, "error", repr(e)[:300], flush=True)
        if a.cmd == "status":
            for r in sorted(plan, key=lambda r: r["order"]):
                if r["host"] in polls:
                    print(r["label"], r["host"], *label_state(polls[r["host"]], r["label"]))
            print(summary_line(plan, polls))
            return
        if len(polls) == len(HOSTS):
            ts = time.strftime("%FT%TZ", time.gmtime())
            step(plan, polls, conf, log=lambda m: print(ts, m, flush=True), dry=a.dry, shosts=shosts, netlocs=netlocs)
            write_status(plan, polls, a.status_out)
            print(ts, summary_line(plan, polls), flush=True)
            st = states(plan, polls)
            if all(s[0] == "done" or s[1] in ("failed", "lost") for s in st.values()):
                print(ts, "all labels done or failed; stop", flush=True)
                return
            if a.dry:
                return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
