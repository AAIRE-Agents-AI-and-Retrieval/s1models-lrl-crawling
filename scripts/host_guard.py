"""The rule runs host guard: watch one runner process tree on a shared host (CLAUDE.md: memory, disk, watchdog).

  python scripts/host_guard.py --pid PID --log guard.log [--min-avail-gb 4] [--min-free-gb 20]
         [--max-tree-rss-gb 16] [--disk-path ~/lrl-crawl-data] [--interval 30]

Each INTERVAL: log MemAvailable, swap used, free disk, RSS of the tree of PID. Kill the tree (by PID list, SIGKILL,
never by name) when MemAvailable < --min-avail-gb, tree RSS > --max-tree-rss-gb, or free disk < --min-free-gb.
Ends when PID ends.
"""
import argparse
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from watchdog import rss_kb, tree  # noqa


def meminfo():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--min-avail-gb", type=float, default=4.0)
    ap.add_argument("--max-tree-rss-gb", type=float, default=16.0)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--disk-path", default=os.path.expanduser("~/lrl-crawl-data"))
    ap.add_argument("--interval", type=float, default=30.0)
    a = ap.parse_args()
    peak = 0
    with open(a.log, "a") as log:
        log.write("# start %s pid=%d\n" % (time.strftime("%F %T"), a.pid))
        while os.path.exists("/proc/%d" % a.pid):
            pids = tree(a.pid)
            r = rss_kb(pids) / 2**20
            peak = max(peak, r)
            m = meminfo()
            avail = m["MemAvailable"] / 2**20
            swap = (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 2**20
            st = os.statvfs(a.disk_path)
            free = st.f_bavail * st.f_frsize / 2**30
            log.write("%s tree_rss_gb=%.2f peak_tree_rss_gb=%.2f procs=%d avail_gb=%.2f swap_used_gb=%.2f "
                      "free_disk_gb=%.1f\n" % (time.strftime("%F %T"), r, peak, len(pids), avail, swap, free))
            log.flush()
            reason = ("MemAvailable below minimum" if avail < a.min_avail_gb else
                      "tree RSS limit" if r > a.max_tree_rss_gb else
                      "free disk below minimum" if free < a.min_free_gb else None)
            if reason:
                log.write("# KILL %s: pids %s\n" % (reason, " ".join(map(str, pids))))
                log.flush()
                for p in reversed(pids):
                    try:
                        os.kill(p, signal.SIGKILL)
                    except OSError:
                        pass
                break
            time.sleep(a.interval)
        log.write("# end %s peak_tree_rss_gb=%.2f\n" % (time.strftime("%F %T"), peak))


if __name__ == "__main__":
    main()
