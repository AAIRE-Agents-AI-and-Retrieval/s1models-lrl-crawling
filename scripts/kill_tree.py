"""Kill the process tree of the given PIDs (SIGKILL, by PID list, never by name).

  python scripts/kill_tree.py PID [PID ...]
"""
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from watchdog import tree  # noqa

for root in map(int, sys.argv[1:]):
    pids = tree(root)
    for p in reversed(pids):
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    print("killed tree of %d: %s" % (root, " ".join(map(str, pids))))
