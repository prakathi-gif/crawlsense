"""Hour-by-hour simulator of pages that change in different ways."""
import numpy as np

from .history import History

KINDS = ["steady", "bursty", "periodic"]


class Web:
    """A population of pages. `steady` = Poisson, `bursty` = quiet spells and
    flurries shared across a site, `periodic` = every N hours (often daily)."""

    def __init__(self, n=400, seed=0, mix=(0.4, 0.35, 0.25)):
        rng = self.rng = np.random.default_rng(seed)
        self.n = n
        self.kind = rng.choice(3, size=n, p=mix)
        # pages of one site share a kind of behaviour
        order = np.argsort(self.kind, kind="stable")
        self.sites = np.empty(n, dtype=int)
        self.sites[order] = np.arange(n) // 8
        raw = rng.lognormal(0.0, 0.9, n)
        self.importance = np.clip(raw / raw.mean(), 0.15, 6.0)
        self.size_kb = np.clip(rng.lognormal(4.2, 0.7, n), 5, 800)

        self.rate = np.exp(rng.uniform(np.log(0.003), np.log(0.25), n))
        self.burst_rate = rng.uniform(0.25, 0.7, n)
        self.quiet_rate = rng.uniform(0.001, 0.008, n)
        self.period = rng.choice([8, 12, 24, 48], size=n, p=[0.15, 0.2, 0.5, 0.15])
        self.phase = rng.integers(0, 48, n)

        self.n_sites = self.sites.max() + 1
        self.site_burst = rng.random(self.n_sites) < 0.1
        self.hour = 0
        self.stale = np.zeros(n, dtype=bool)
        self.stale_hours = np.zeros(n)
        self.pending_shift = np.zeros(n)

    def step(self):
        """Advance one hour and return which pages changed during it."""
        rng = self.rng
        self.hour += 1
        flip = rng.random(self.n_sites)
        self.site_burst = np.where(self.site_burst, flip > 0.07, flip < 0.008)
        bursting = self.site_burst[self.sites]

        chance = 1 - np.exp(-self.rate)
        chance = np.where(self.kind == 1,
                          np.where(bursting, self.burst_rate, self.quiet_rate), chance)
        due = (self.hour + self.phase) % self.period == 0
        chance = np.where(self.kind == 2, np.where(due, 0.95, 0.002), chance)
        changed = rng.random(self.n) < chance

        shift = rng.gamma(2.0, np.where((self.kind == 1) & bursting, 0.09, 0.03))
        self.pending_shift = np.where(changed, self.pending_shift + shift, self.pending_shift)
        self.stale |= changed
        self.stale_hours = np.where(self.stale, self.stale_hours + 1, 0)
        return changed

    def crawl(self, idx):
        """Fetch pages `idx`; returns (found_change, size_shift)."""
        found = self.stale[idx].copy()
        shift = self.pending_shift[idx].copy()
        self.stale[idx] = False
        self.stale_hours[idx] = 0
        self.pending_shift[idx] = 0
        return found, shift

    def new_history(self):
        return History(self.sites, self.size_kb)
