"""Run a command under limits. Log RSS (process tree) and disk each INTERVAL seconds.

Usage: python scripts/watchdog.py --log wd.log --max-rss-gb 6 --max-disk-gb 15 \
           --disk-path ~/lrl-crawl-data --min-free-gb 3 -- nice -n 10 python -m src.cc_data ...
Kills the whole process tree when RSS > limit, when disk use under --disk-path grows by more
than the limit, or when free disk of the file system < --min-free-gb.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def children_map():
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open("/proc/%s/stat" % d) as f:
                    ppid = int(f.read().rsplit(")", 1)[1].split()[1])
                kids.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return kids


def tree(pid):
    kids, out, todo = children_map(), [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def rss_kb(pids, key="VmRSS:"):
    tot = 0
    for p in pids:
        try:
            with open("/proc/%d/status" % p) as f:
                for line in f:
                    if line.startswith(key):
                        tot += int(line.split()[1])
        except OSError:
            pass
    return tot


def sys_swap_used_mb():
    m = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                m[k] = int(v.split()[0])
    except OSError:
        return -1
    return (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) // 1024


def du_bytes(path):
    tot = 0
    for root, _, files in os.walk(path):
        for n in files:
            try:
                tot += os.lstat(os.path.join(root, n)).st_size
            except OSError:
                pass
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--max-rss-gb", type=float, default=6)
    ap.add_argument("--max-disk-gb", type=float, default=15)
    ap.add_argument("--min-free-gb", type=float, default=3)
    ap.add_argument("--disk-path", default=".")
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    disk0 = du_bytes(a.disk_path)
    proc = subprocess.Popen(cmd, start_new_session=True)
    peak, reason = 0, None
    with open(a.log, "a") as log:
        log.write("# start %s cmd=%s\n" % (time.strftime("%F %T"), " ".join(cmd)))
        while proc.poll() is None:
            pids = tree(proc.pid)
            r = rss_kb(pids)
            sw = rss_kb(pids, "VmSwap:")
            peak = max(peak, r)
            st = os.statvfs(a.disk_path)
            free = st.f_bavail * st.f_frsize
            used = du_bytes(a.disk_path) - disk0
            log.write("%s rss_mb=%d peak_rss_mb=%d swap_mb=%d sys_swap_used_mb=%d free_disk_gb=%.2f out_disk_mb=%d\n" % (
                time.strftime("%F %T"), r // 1024, peak // 1024, sw // 1024, sys_swap_used_mb(), free / 2**30,
                used // 2**20))
            log.flush()
            if r / 2**20 > a.max_rss_gb:
                reason = "RSS limit"
            elif used / 2**30 > a.max_disk_gb:
                reason = "disk use limit"
            elif free / 2**30 < a.min_free_gb:
                reason = "free disk below minimum"
            if reason:
                log.write("# KILL: %s\n" % reason)
                log.flush()
                os.killpg(proc.pid, signal.SIGKILL)
                break
            t_end = time.time() + a.interval
            while time.time() < t_end and proc.poll() is None:
                time.sleep(0.5)
        rc = proc.wait()
        log.write("# end rc=%s peak_rss_mb=%d reason=%s\n" % (rc, peak // 1024, reason))
    sys.exit(rc if rc >= 0 else 1)


if __name__ == "__main__":
    main()
