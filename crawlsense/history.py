"""What the crawler has observed, and the features built from it.

The crawler never sees how often a page changed, only whether it differs from the
copy taken at the previous visit (papers P2, P3). The simulator, the real-page
tracker and the replay all feed this same class, so the models see one definition
of every feature.
"""
import numpy as np

K = 16  # visits remembered per page
PRIOR_RATE = 0.03  # changes per hour assumed before anything is observed

FEATURES = [
    "hours_since_crawl", "hour_sin", "hour_cos", "change_rate", "poisson_chance",
    "changed_last_visit", "recent_change_share", "last3_change_share", "usual_gap",
    "hours_since_seen_change", "same_site_changes", "last_size_shift", "page_size",
]

LABELS = {
    "hours_since_crawl": "time since last crawl",
    "hour_sin": "time of day (a)",
    "hour_cos": "time of day (b)",
    "change_rate": "estimated change rate",
    "poisson_chance": "chance implied by change rate",
    "changed_last_visit": "changed at last visit",
    "recent_change_share": "share of recent visits with a change",
    "last3_change_share": "changes in the last 3 visits",
    "usual_gap": "usual gap between visits",
    "hours_since_seen_change": "time since a change was seen",
    "same_site_changes": "changes on related pages",
    "last_size_shift": "size shift at last change",
    "page_size": "page size",
    "p_change": "predicted change chance",
    "importance": "page importance",
    "crawl_price": "price of one crawl (set by the budget)",
}


class History:
    def __init__(self, sites, size_kb):
        n = len(sites)
        self.n = n
        self.sites = np.asarray(sites, dtype=int)
        self.n_sites = int(self.sites.max()) + 1 if n else 0
        self.size_kb = np.asarray(size_kb, dtype=float).copy()
        self.tau = np.ones(n)
        self.bits = np.zeros((n, K))
        self.gaps = np.zeros((n, K))
        self.visits = np.zeros(n, dtype=int)
        self.since_change = np.full(n, 48.0)
        self.size_shift = np.zeros(n)

    def tick(self, hours=1.0):
        self.tau += hours
        self.since_change += hours

    def observe(self, idx, changed, size_shift=None):
        """Record a visit to pages `idx`; `changed` says if each one differed."""
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            return
        changed = np.asarray(changed, dtype=float)
        self.bits[idx] = np.roll(self.bits[idx], 1, axis=1)
        self.gaps[idx] = np.roll(self.gaps[idx], 1, axis=1)
        self.bits[idx, 0] = changed
        self.gaps[idx, 0] = self.tau[idx]
        self.visits[idx] += 1
        hit = idx[changed > 0]
        self.since_change[hit] = 0.0
        if size_shift is not None:
            self.size_shift[hit] = np.asarray(size_shift, dtype=float)[changed > 0]
        self.tau[idx] = 0.0

    def change_rate(self):
        """Cho & Garcia-Molina estimator for irregularly spaced yes/no visits."""
        seen = np.minimum(self.visits, K).astype(float)
        hits = self.bits.sum(axis=1)
        mean_gap = self.gaps.sum(axis=1) / np.maximum(seen, 1)
        est = -np.log((seen - hits + 0.5) / (seen + 0.5)) / np.maximum(mean_gap, 1.0)
        trust = seen / (seen + 2.0)
        return np.clip(trust * est + (1 - trust) * PRIOR_RATE, 1e-4, 3.0)

    def site_activity(self):
        """Share of latest visits that found a change on *other* pages of the site."""
        visited = (self.visits > 0).astype(float)
        last = self.bits[:, 0] * visited
        total = np.bincount(self.sites, weights=last, minlength=self.n_sites)
        count = np.bincount(self.sites, weights=visited, minlength=self.n_sites)
        others = count[self.sites] - visited
        return np.where(others > 0, (total[self.sites] - last) / np.maximum(others, 1), 0.0)

    def features(self, hour):
        seen = np.minimum(self.visits, K).astype(float)
        tau = np.maximum(self.tau, 0.0)
        rate = self.change_rate()
        angle = 2 * np.pi * (hour % 24) / 24
        return np.column_stack([
            np.log1p(tau),
            np.full(self.n, np.sin(angle)),
            np.full(self.n, np.cos(angle)),
            np.log(rate),
            1 - np.exp(-rate * tau),
            self.bits[:, 0],
            self.bits.sum(axis=1) / np.maximum(seen, 1),
            self.bits[:, :3].sum(axis=1) / np.clip(seen, 1, 3),
            np.log1p(self.gaps.sum(axis=1) / np.maximum(seen, 1)),
            np.log1p(self.since_change),
            self.site_activity(),
            self.size_shift,
            np.log(np.maximum(self.size_kb, 1.0)),
        ])
