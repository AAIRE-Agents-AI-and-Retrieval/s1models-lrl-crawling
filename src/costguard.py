"""Cost ledger and spend guard for paid runs (CLAUDE.md Rules).

Ledger: docs/costs.csv. One row per run, also for a failed run.
Guard: stops a run before it goes above the run cap (max $20) or the UTC day cap (max $30, all paid runs).
"""
import csv
import datetime as dt
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "docs", "costs.csv")
HEADER = ["date_utc", "experiment", "service", "model", "calls", "input_tokens", "output_tokens", "usd",
          "usd_source", "output_path"]
RUN_CAP_USD = 20.0
DAY_CAP_USD = 30.0


class BudgetExceeded(RuntimeError):
    pass


def utc_today():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def read_rows(path=LEDGER):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def day_total(day=None, path=LEDGER):
    day = day or utc_today()
    return sum(float(r["usd"] or 0) for r in read_rows(path) if r["date_utc"] == day)


def append_row(row, path=LEDGER):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in HEADER})


class Guard:
    """Tracks the spend of one run. Call check(est_usd) before a call and add(...) after it.

    Use as a context manager: the ledger row is written on exit, also after a failure.
    """

    def __init__(self, experiment, service, model, output_path="", run_cap=RUN_CAP_USD, day_cap=DAY_CAP_USD,
                 ledger=LEDGER, today=None):
        self.experiment, self.service, self.model, self.output_path = experiment, service, model, output_path
        self.run_cap, self.day_cap = min(run_cap, RUN_CAP_USD), min(day_cap, DAY_CAP_USD)
        self.ledger = ledger
        self.today = today or utc_today()
        self.calls = self.in_tok = self.out_tok = 0
        self.usd = 0.0
        self.usd_source = "estimated"
        self.error = ""
        self.start_day_total = day_total(self.today, ledger)
        if self.start_day_total >= self.day_cap:
            raise BudgetExceeded("UTC day total %.4f already at cap %.2f" % (self.start_day_total, self.day_cap))

    def check(self, est_usd):
        if self.usd + est_usd > self.run_cap:
            raise BudgetExceeded("run spend %.4f + next call %.4f > run cap %.2f" % (self.usd, est_usd, self.run_cap))
        if self.start_day_total + self.usd + est_usd > self.day_cap:
            raise BudgetExceeded("day total %.4f + next call %.4f > day cap %.2f"
                                 % (self.start_day_total + self.usd, est_usd, self.day_cap))

    def add(self, in_tok, out_tok, usd, reported=False):
        self.calls += 1
        self.in_tok += in_tok
        self.out_tok += out_tok
        self.usd += usd
        if reported:
            self.usd_source = "reported"

    def write_row(self):
        append_row(dict(date_utc=self.today, experiment=self.experiment, service=self.service, model=self.model,
                        calls=self.calls, input_tokens=self.in_tok, output_tokens=self.out_tok,
                        usd="%.6f" % self.usd, usd_source=self.usd_source,
                        output_path=self.output_path + (" [FAILED: %s]" % self.error[:80] if self.error else "")),
                   self.ledger)

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if ev is not None:
            self.error = "%s: %s" % (et.__name__, ev)
        self.write_row()
        return False
