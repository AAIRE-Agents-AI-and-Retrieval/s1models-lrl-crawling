"""Data root of the project (no fixed /home path in the code).

DATA = env LRL_DATA, else ~/lrl-crawl-data (the layout of the study).
Large files (stores, models, runs) live under DATA, not in the repo.
"""
import os

DATA = os.environ.get("LRL_DATA") or os.path.expanduser(os.path.join("~", "lrl-crawl-data"))


def data_path(*parts):
    return os.path.join(DATA, *parts)
