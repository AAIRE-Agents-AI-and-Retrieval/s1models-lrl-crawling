"""Main runs: job list, runner and summary (design 6.4, 9; built and tested in the per-language scorer runs).

Job list (design 6.4): for each label of --labels (default: the 40 test labels of config/panel60.tsv)
  B, ORACLE, ZS (ours fixed), ZSL (ours learning)       all labels
  JEV                                                   labels in config/jev_labels.tsv
  PL                                                    labels with data_group = with (config/panel60.tsv)
A dev label that --labels names explicitly gets all six arms (dev test).
--arms R1 R2 adds the simple-rule arms (src/rule_scorer.py) to each label; --zsl-seed S sets the ZSL seed.
--arms OPENDM adds the open decision-model arm (src/opendm_scorer.py) to the JEV labels only. It is a paid
arm like JEV (one paid job at a time, same ledger); --opendm-mode dry (default) | cache-only | paid;
--opendm-backend openrouter | pplx (required; pplx: --opendm-pplx-url or OPENDM_PPLX_URL, cost 0).
Fixed settings of each job: --share 0.1 --closed-graph --workers 1 --tag r1, mode CN for the scored arms
(D21 A), scope seed. Each job runs under scripts/watchdog.py (RSS limit, min. free disk) with
`nice -n 10` and OMP_NUM_THREADS=2.

  python scripts/run_many.py run --store-dir S --runs-dir R --seeds-dir D [--parallel 2] [--dry]
        [--labels L ..] [--arms A ..] [--jev-mode paid|cache-only|dry] [--jev-seed-cache DIR] ...
  python scripts/run_many.py summary --runs-dir R [--labels ..] [--arms ..] --out PREFIX

Resume: a job is done when <run dir>/summary.json has N_L (the last write of scripts/replay.py). A done
job is skipped. A job that did not finish starts again from zero (its run dir is cleared, but the Jev cache
in <run dir>/jev_cache/ stays, so paid judgments are not asked again). A PL job first trains its model
(scripts/train_per_language_scorer.py) if <pl-model-dir>/pl_<L>_F2.bin.json does not exist.
Paid arm JEV: at most one JEV job runs at a time (so the UTC day cap of src/costguard.py `Guard` holds for
all runs of this runner). The replay opens a `Guard` per run (run cap --jev-run-cap, max. $20; day cap $30)
and writes one ledger row per run, also for a failed run. A JEV job does not start when the ledger day total
is at the day cap. After a failed JEV job the runner starts no more JEV jobs. The Jev cache of each label
stays in its run dir (design 7.2). Use one ledger for all JEV jobs: run all JEV jobs on one host.
State log: <runs-dir>/run_state.jsonl (start, done, failed events). Logs: <runs-dir>/logs/.
"""
import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import costguard  # noqa

ARMS = ("B", "ORACLE", "ZS", "ZSL", "PL", "JEV")
EXTRA_ARMS = ("R1", "R2", "OPENDM")  # rule arms and OPENDM: only when --arms names them (not in the main job list)
PAID = ("JEV", "OPENDM")  # one paid job at a time on this runner
SCORED = ("ORACLE", "JEV", "ZS", "ZSL", "PL") + EXTRA_ARMS
SHARE, TAG, WORKERS, SCOPE, MODE = 0.1, "r1", 1, "seed", "CN"
from src.paths import DATA  # noqa  (env LRL_DATA)


def panel():
    return {r["label"]: r for r in csv.DictReader(open(os.path.join(ROOT, "config", "panel60.tsv")), delimiter="\t")}


def jev_labels(ext=False):
    """The 20 JEV labels of the main runs; ext=True adds the other 20 test labels (config/jev_labels_ext.tsv, D37)."""
    files = ["jev_labels.tsv"] + (["jev_labels_ext.tsv"] if ext else [])
    return [r["label"] for f in files
            for r in csv.DictReader(open(os.path.join(ROOT, "config", f)), delimiter="\t")]


def arms_for(label, rows, jev, explicit=False):
    """Arms of design 6.4 for one label. A dev label named explicitly gets all arms (dev test)."""
    r = rows[label]
    if r["role"] == "dev":
        return list(ARMS) if explicit else []
    out = ["B", "ORACLE", "ZS", "ZSL"]
    if r.get("data_group") == "with":
        out.append("PL")
    if label in jev:
        out.append("JEV")
    return out


def run_dir(runs_dir, arm, label, share=SHARE, tag=TAG):
    """Same naming as scripts/replay.py run_dir (closed graph, 1 worker, scope seed)."""
    an = arm + "-CN" if (MODE == "CN" and arm in SCORED) else arm
    return os.path.join(runs_dir, "%s_%s_cg_s%g_w%d_%s" % (an, SCOPE, share, WORKERS, tag), label)


def read_summary(out):
    p = os.path.join(out, "summary.json")
    if not os.path.exists(p):
        return None
    try:
        s = json.load(open(p))
    except ValueError:
        return None
    return s if "N_L" in s and "V_final" in s else None


def store_size(store_dir, label):
    p = os.path.join(store_dir or "", label + ".sqlite")
    return os.path.getsize(p) if store_dir and os.path.exists(p) else 0


def build_jobs(a, rows=None, jev=None):
    rows = rows or panel()
    jev = set(jev if jev is not None else jev_labels(getattr(a, "jev_ext", False)))
    explicit = bool(a.labels)
    labels = a.labels or [l for l, r in rows.items() if r["role"] == "test"]
    bad = [l for l in labels if l not in rows]
    if bad:
        raise SystemExit("unknown labels: %s" % " ".join(bad))
    order = sorted(labels, key=lambda l: (-store_size(a.store_dir, l), l)) if a.order == "size" else list(labels)
    jobs = []
    for l in order:
        extra = [x for x in EXTRA_ARMS if a.arms and x in a.arms
                 and (x != "OPENDM" or l in jev or (explicit and rows[l]["role"] == "dev"))]
        for arm in arms_for(l, rows, jev, explicit) + extra:
            if a.arms and arm not in a.arms:
                continue
            jobs.append(make_job(a, l, arm))
    return jobs


def _wd(a, log):
    return [a.python, os.path.join(ROOT, "scripts", "watchdog.py"), "--log", log, "--max-rss-gb", str(a.max_rss_gb),
            "--max-disk-gb", str(a.max_disk_gb), "--min-free-gb", str(a.min_free_gb), "--disk-path", a.runs_dir,
            "--interval", str(a.interval), "--", "nice", "-n", "10"]


def make_job(a, label, arm):
    out = run_dir(a.runs_dir, arm, label, a.share, a.tag)
    logs = os.path.join(a.runs_dir, "logs")
    rep = [a.python, os.path.join(ROOT, "scripts", "replay.py"), "--lang", label, "--arm", arm,
           "--mode", MODE, "--scope", SCOPE, "--share", "%g" % a.share, "--workers", str(WORKERS), "--tag", a.tag,
           "--closed-graph", "--store-dir", a.store_dir or "STORE", "--runs-dir", a.runs_dir,
           "--seeds-dir", a.seeds_dir or "SEEDS"]
    steps = []
    if arm in ("ZS", "ZSL"):
        rep += ["--zs-model-dir", a.zs_model_dir]
        if a.zs_model_name != "auto":
            rep += ["--zs-model-name", a.zs_model_name]
        if arm == "ZSL" and getattr(a, "zsl_seed", 0):
            rep += ["--zsl-seed", str(a.zsl_seed)]
    if arm == "PL":
        rep += ["--pl-model-dir", a.pl_model_dir]
        meta = os.path.join(a.pl_model_dir, "pl_%s_F2.bin.json" % label)
        if not os.path.exists(meta):
            steps.append(("train", [a.python, os.path.join(ROOT, "scripts", "train_per_language_scorer.py"), "--label", label,
                                    "--pairs-root", a.pl_pairs_root, "--store-dir", a.store_dir or "STORE",
                                    "--out", a.pl_model_dir, "--split-dir", a.split_dir]))
    if arm == "JEV":
        rep += ["--jev-cache-dir", os.path.join(out, "jev_cache"), "--experiment", a.experiment,
                "--run-cap", "%g" % a.jev_run_cap, "--ledger", a.ledger]
        if a.jev_mode == "cache-only":
            rep.append("--jev-cache-only")
        elif a.jev_mode == "dry":
            rep.append("--jev-dry")
    if arm == "OPENDM":
        rep += ["--opendm-backend", a.opendm_backend, "--opendm-cache-dir", os.path.join(out, "opendm_cache"),
                "--opendm-provider", a.opendm_provider, "--experiment", a.experiment,
                "--run-cap", "%g" % a.jev_run_cap, "--ledger", a.ledger]
        if a.opendm_model:
            rep += ["--opendm-model", a.opendm_model]
        if a.opendm_pplx_url:
            rep += ["--opendm-pplx-url", a.opendm_pplx_url]
        if a.opendm_mode == "cache-only":
            rep.append("--opendm-cache-only")
        elif a.opendm_mode == "dry":
            rep.append("--opendm-dry")
    steps.append(("replay", rep))
    return dict(label=label, arm=arm, out=out,
                steps=[(name, _wd(a, os.path.join(logs, "wd_%s_%s_%s.log" % (arm, label, name))) + cmd,
                        os.path.join(logs, "%s_%s_%s.log" % (arm, label, name))) for name, cmd in steps])


def log_event(a, **kw):
    kw["ts"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(a.runs_dir, "run_state.jsonl"), "a") as f:
        f.write(json.dumps(kw) + "\n")


def clear_partial(out):
    """Remove the files of an unfinished run; keep the Jev cache (judgments already paid for)."""
    if not os.path.isdir(out):
        return
    for n in os.listdir(out):
        if n in ("jev_cache", "opendm_cache"):
            continue
        p = os.path.join(out, n)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)


def prepare(a, job):
    clear_partial(job["out"])
    os.makedirs(job["out"], exist_ok=True)
    if job["arm"] == "JEV" and a.jev_seed_cache:
        src = os.path.join(a.jev_seed_cache, job["label"] + ".jsonl")
        dst = os.path.join(job["out"], "jev_cache", job["label"] + ".jsonl")
        if os.path.exists(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)


def env():
    e = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    return e


class Running:
    def __init__(self, job):
        self.job, self.i, self.proc, self.t0 = job, 0, None, time.time()

    def start_step(self):
        name, cmd, log = self.job["steps"][self.i]
        self.f = open(log, "a")
        self.proc = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT, cwd=ROOT, env=env())
        return name


def cmd_run(a):
    jobs = build_jobs(a)
    todo = [j for j in jobs if read_summary(j["out"]) is None]
    counts = {}
    for j in jobs:
        counts[j["arm"]] = counts.get(j["arm"], 0) + 1
    if a.dry:
        for j in jobs:
            st = "done" if read_summary(j["out"]) else "todo"
            print("%-9s %-6s %-4s %s" % (j["label"], j["arm"], st, j["out"]))
            if a.verbose:
                for name, cmd, _ in j["steps"]:
                    print("    %s: %s" % (name, " ".join(cmd)))
        print(json.dumps(dict(jobs=len(jobs), todo=len(todo), per_arm=counts,
                              labels=len({j["label"] for j in jobs}))))
        return jobs
    if not a.store_dir:
        raise SystemExit("--store-dir is needed for a run")
    miss = [p for l in sorted({j["label"] for j in todo})
            for p in (os.path.join(a.store_dir, l + ".sqlite"), os.path.join(a.seeds_dir, l + ".txt"))
            if not os.path.exists(p)]
    if miss:
        raise SystemExit("missing store or seed files: %s" % " ".join(miss))
    if any(j["arm"] == "JEV" for j in todo) and a.jev_mode == "paid" and a.ledger != costguard.LEDGER:
        print("note: paid JEV runs write to the ledger %s" % a.ledger, flush=True)
    os.makedirs(os.path.join(a.runs_dir, "logs"), exist_ok=True)
    pending, running, failed, jev_blocked = list(todo), [], [], False
    print("jobs %d, done %d, to run %d, parallel %d" % (len(jobs), len(jobs) - len(todo), len(todo), a.parallel),
          flush=True)
    while pending or running:
        for r in list(running):  # 1. reap
            rc = r.proc.poll()
            if rc is None:
                continue
            r.f.close()
            j = r.job
            name = j["steps"][r.i][0]
            if rc == 0 and r.i + 1 < len(j["steps"]):
                r.i += 1
                log_event(a, label=j["label"], arm=j["arm"], event="step", step=r.job["steps"][r.i][0])
                r.start_step()
                continue
            running.remove(r)
            wall = round(time.time() - r.t0, 1)
            if rc == 0 and read_summary(j["out"]) is not None:
                log_event(a, label=j["label"], arm=j["arm"], event="done", wall_s=wall)
                print("done   %s %s %.0f s" % (j["label"], j["arm"], wall), flush=True)
            else:
                failed.append(j)
                log_event(a, label=j["label"], arm=j["arm"], event="failed", step=name, rc=rc, wall_s=wall)
                print("FAILED %s %s step %s rc %s (log %s)" % (j["label"], j["arm"], name, rc, j["steps"][r.i][2]),
                      flush=True)
                if j["arm"] in PAID:
                    jev_blocked = True
        for j in list(pending):  # 2. start
            if len(running) >= a.parallel:
                break
            if j["arm"] in PAID:
                if jev_blocked or any(r.job["arm"] in PAID for r in running):
                    continue
                if (a.jev_mode if j["arm"] == "JEV" else a.opendm_mode) == "paid":
                    day = costguard.day_total(path=a.ledger)
                    if day >= min(a.jev_day_cap, costguard.DAY_CAP_USD):
                        print("JEV %s waits: UTC day total $%.4f at the day cap" % (j["label"], day), flush=True)
                        jev_blocked = True
                        continue
            pending.remove(j)
            prepare(a, j)
            r = Running(j)
            running.append(r)
            step = r.start_step()
            log_event(a, label=j["label"], arm=j["arm"], event="start", step=step)
            print("start  %s %s (%s)" % (j["label"], j["arm"], step), flush=True)
        if jev_blocked and pending and all(j["arm"] in PAID for j in pending) and not running:
            break
        time.sleep(a.poll)
    left = [j for j in jobs if read_summary(j["out"]) is None]
    print(json.dumps(dict(done=len(jobs) - len(left), failed=[(j["label"], j["arm"]) for j in failed],
                          not_done=[(j["label"], j["arm"]) for j in left])), flush=True)
    return 1 if left else 0


def peak_rss_mb(log):
    """Peak RSS of the last run in a watchdog log (line `# end rc=.. peak_rss_mb=..`)."""
    if not os.path.exists(log):
        return None
    peak = None
    for line in open(log):
        if line.startswith("# start"):
            peak = None
        elif line.startswith("# end"):
            for t in line.split():
                if t.startswith("peak_rss_mb="):
                    peak = int(t.split("=")[1])
    return peak


def last_events(runs_dir):
    p = os.path.join(runs_dir, "run_state.jsonl")
    ev = {}
    if os.path.exists(p):
        for line in open(p):
            e = json.loads(line)
            if e["event"] in ("done", "failed"):
                ev[(e["label"], e["arm"])] = e
    return ev


FIELDS = ["label", "role", "data_group", "script", "site_group", "jev_label", "arm", "status", "mode", "N_L",
          "budget", "small", "fetches", "V_final", "seconds", "wall_s", "peak_rss_mb", "pl_train_peak_rss_mb",
          "removed_share", "usd", "jev_judgments", "jev_cache_hits", "pl_positives", "digest", "run_dir"]


def cmd_summary(a):
    rows, jev = panel(), set(jev_labels(getattr(a, "jev_ext", False)))
    a.store_dir = a.store_dir or None
    jobs = build_jobs(a, rows, jev)
    ev = last_events(a.runs_dir)
    out_rows = []
    for j in jobs:
        l, arm = j["label"], j["arm"]
        p = rows[l]
        s = read_summary(j["out"])
        e = ev.get((l, arm), {})
        logs = os.path.join(a.runs_dir, "logs")
        r = dict(label=l, role=p["role"], data_group=p.get("data_group") or "", script=p["script"],
                 site_group=p["site_group"], jev_label=l in jev, arm=arm, status="done" if s else
                 ("failed" if e.get("event") == "failed" else "missing"), run_dir=j["out"],
                 wall_s=e.get("wall_s") if s else None,
                 peak_rss_mb=peak_rss_mb(os.path.join(logs, "wd_%s_%s_replay.log" % (arm, l))),
                 pl_train_peak_rss_mb=peak_rss_mb(os.path.join(logs, "wd_%s_%s_train.log" % (arm, l)))
                 if arm == "PL" else None)
        if s:
            r.update(mode=s.get("mode"), N_L=s["N_L"], budget=s["budget"], small=s["budget"] < 100,
                     fetches=s["fetches"], V_final=s["V_final"], seconds=s["seconds"], digest=s["digest"],
                     removed_share=(s.get("closed_graph") or {}).get("removed_share"))
            if arm == "JEV":
                r.update(usd=s["jev"]["usd"], jev_judgments=s["jev"]["judgments"],
                         jev_cache_hits=s["jev"]["cache_hits"])
            if arm == "OPENDM":  # same columns as JEV (decision-model judgments)
                r.update(usd=s["opendm"]["usd"], jev_judgments=s["opendm"]["judgments"],
                         jev_cache_hits=s["opendm"]["cache_hits"])
            if arm == "PL":
                r["pl_positives"] = ((s.get("pl") or {}).get("host_rule") or {}).get("positives_kept")
        out_rows.append(r)
    wide = {}
    for r in out_rows:
        wide.setdefault(r["label"], {})[r["arm"]] = r.get("V_final")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + ".tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
    meta = dict(runs_dir=a.runs_dir, share=a.share, tag=a.tag, mode_scored=MODE, closed_graph=True, workers=WORKERS,
                jobs=len(out_rows), done=sum(r["status"] == "done" for r in out_rows),
                note="V_final = V_X,L(B_L) after the post-filters (design 9.1); small = budget < 100 (design 9.2)")
    json.dump(dict(meta=meta, rows=out_rows, v_wide=wide), open(a.out + ".json", "w"), indent=1)
    print(json.dumps(meta))
    return out_rows


def add_common(ap):
    ap.add_argument("--labels", nargs="*", default=None, help="default: the 40 test labels (config/panel60.tsv)")
    ap.add_argument("--arms", nargs="*", default=None, choices=ARMS + EXTRA_ARMS)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--store-dir", default=None)
    ap.add_argument("--share", type=float, default=SHARE)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--zsl-seed", type=int, default=0, help="ZSL refit seed (0). Use a new --tag with it")
    ap.add_argument("--order", choices=("size", "panel"), default="size",
                    help="size: largest store first (shorter tail); panel: --labels order")
    ap.add_argument("--seeds-dir", default=os.path.join(ROOT, "data", "test_split", "seeds"),
                    help="the seeds the store was built from (data/test_split/seeds; dev batch 1 dev store: data/dev_split/batch1/seeds)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--zs-model-dir", default=os.path.join(DATA, "models", "e54"))
    ap.add_argument("--zs-model-name", default="zs_final",
                    help="ZS/ZSL model stem (zs_final); auto: the replay default (loo_<label> for dev labels)")
    ap.add_argument("--pl-model-dir", default=None, help="default: <runs-dir>/pl_models")
    ap.add_argument("--pl-pairs-root", default=os.path.join(DATA, "cc", "e43"))
    ap.add_argument("--split-dir", default=os.path.join(ROOT, "data", "host_split"))
    ap.add_argument("--jev-mode", choices=("paid", "cache-only", "dry"), default="paid")
    ap.add_argument("--jev-ext", action="store_true",
                    help="JEV and OPENDM also for the 20 test labels of config/jev_labels_ext.tsv (D37)")
    ap.add_argument("--jev-seed-cache", default=None,
                    help="dir with <label>.jsonl: copied into the run's jev_cache/ before the first start")
    ap.add_argument("--jev-run-cap", type=float, default=costguard.RUN_CAP_USD)
    ap.add_argument("--jev-day-cap", type=float, default=costguard.DAY_CAP_USD)
    ap.add_argument("--opendm-mode", choices=("paid", "cache-only", "dry"), default="dry",
                    help="OPENDM: dry (default, fake client, no cost), cache-only, or paid")
    ap.add_argument("--opendm-backend", choices=("openrouter", "pplx"), default=None,
                    help="OPENDM: scoring backend; no default, required with --arms OPENDM")
    ap.add_argument("--opendm-pplx-url", default=None, help="OPENDM pplx backend: server URL (else OPENDM_PPLX_URL)")
    ap.add_argument("--opendm-model", default=None, help="OPENDM: model id (default: the backend default)")
    ap.add_argument("--opendm-provider", default="NextBit")
    ap.add_argument("--ledger", default=None, help="default: docs/costs.csv (paid); <runs-dir>/nonpaid_costs.csv")
    ap.add_argument("--experiment", default="main-runs")
    ap.add_argument("--max-rss-gb", type=float, default=3.0)
    ap.add_argument("--max-disk-gb", type=float, default=20.0, help="watchdog: max. growth of --runs-dir per job")
    ap.add_argument("--min-free-gb", type=float, default=40.0)
    ap.add_argument("--interval", type=float, default=30.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    add_common(r)
    r.add_argument("--parallel", type=int, default=2, help="jobs at the same time on this host")
    r.add_argument("--dry", action="store_true", help="print the job list, start nothing")
    r.add_argument("--verbose", action="store_true", help="with --dry: print the commands")
    r.add_argument("--poll", type=float, default=10.0)
    s = sub.add_parser("summary")
    add_common(s)
    s.add_argument("--out", required=True, help="output prefix: PREFIX.tsv and PREFIX.json")
    a = ap.parse_args(argv)
    a.runs_dir = os.path.abspath(os.path.expanduser(a.runs_dir))
    a.pl_model_dir = a.pl_model_dir or os.path.join(a.runs_dir, "pl_models")
    if a.cmd == "run" and a.arms and "OPENDM" in a.arms and not a.opendm_backend:
        ap.error("--arms OPENDM needs --opendm-backend (openrouter or pplx)")
    if a.ledger is None:
        a.ledger = costguard.LEDGER if "paid" in (a.jev_mode, a.opendm_mode) else os.path.join(a.runs_dir, "nonpaid_costs.csv")
    if a.cmd == "run":
        return cmd_run(a)
    return cmd_summary(a)


if __name__ == "__main__":
    rc = main()
    sys.exit(rc if isinstance(rc, int) else 0)
