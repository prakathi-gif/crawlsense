"""Real page changes (Wikipedia edits), replayed hour by hour.

`RecordedWeb` offers the same methods as the simulator's `Web`, so every
scheduler, metric and explanation runs on real changes without modification.
The schedulers still see only what a crawler could: changed or not at each visit.
"""
import gzip
import json
from functools import lru_cache

import numpy as np

from .history import History
from .store import DATA

PATH = DATA / "wikipedia.json.gz"
TRAIN_HOURS = 30 * 24  # the first half may be learned from, the second half is the test


@lru_cache(maxsize=1)
def load(path=PATH):
    """Hourly state of every page: fingerprint number and size, shape (hours, pages)."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    hours, pages = raw["hours"], raw["pages"]
    version = np.zeros((hours + 1, len(pages)), dtype=np.int32)
    size = np.zeros((hours + 1, len(pages)))
    for i, p in enumerate(pages):
        # identical content gets an identical number, so an edit that is undone
        # before the crawler looks does not count as a change
        number, last = {}, 0
        size[:, i] = p["edits"][0][2] if p["edits"] else 20_000
        for at, mark, length in p["edits"]:
            row = min(int(at) + 1, hours)
            last = number.setdefault(mark, len(number) + 1)
            version[row:, i] = last
            size[row:, i] = length
    views = np.array([p["views"] for p in pages], dtype=float)
    weight = np.sqrt(views)  # damped, so a few giant articles do not decide everything
    wikis = list(dict.fromkeys(p["wiki"] for p in pages))
    return {"version": version, "size_kb": np.maximum(size, 1) / 1024,
            "importance": np.clip(weight / weight.mean(), 0.15, 6.0),
            "sites": np.array([wikis.index(p["wiki"]) for p in pages]),
            "wikis": wikis, "titles": [p["title"] for p in pages],
            "edits": [len(p["edits"]) for p in pages], "start": raw["start"]}


class RecordedWeb:
    """The recording from hour `start`, seen as a web that changes as we watch."""

    def __init__(self, data, start=0):
        self.data, self.hour = data, start
        self.n = data["version"].shape[1]
        self.sites, self.importance = data["sites"], data["importance"]
        self.size_kb = data["size_kb"][start].copy()
        self.copy = data["version"][start].copy()
        self.copy_size = self.size_kb.copy()
        self.stale = np.zeros(self.n, dtype=bool)
        self.stale_hours = np.zeros(self.n)

    def step(self):
        before = self.data["version"][self.hour]
        self.hour += 1
        now = self.data["version"][self.hour]
        self.size_kb = self.data["size_kb"][self.hour]
        self.stale = now != self.copy
        self.stale_hours = np.where(self.stale, self.stale_hours + 1, 0)
        return now != before

    def crawl(self, idx):
        found = self.stale[idx].copy()
        shift = np.abs(self.size_kb[idx] - self.copy_size[idx]) / np.maximum(self.copy_size[idx], 1)
        self.copy[idx] = self.data["version"][self.hour][idx]
        self.copy_size[idx] = self.size_kb[idx]
        self.stale[idx] = False
        self.stale_hours[idx] = 0
        return found, shift

    def new_history(self):
        return History(self.sites, self.size_kb)
