"""Play a policy against a simulated web and measure what happened."""
import numpy as np

from .sim import Web

WARMUP = 168  # hours of round-robin crawling so every policy starts with history


class Episode:
    def __init__(self, policy, n=400, seed=0, budget=32, warmup=WARMUP, web=None):
        self.web = web or Web(n, seed)  # pass a RecordedWeb to use real changes
        n = self.web.n
        self.hist = self.web.new_history()
        self.policy, self.budget = policy, int(budget)
        for t in range(warmup):
            self.web.step()
            self.hist.tick()
            idx = np.arange(t % (n // self.budget + 1), n, n // self.budget + 1)
            found, shift = self.web.crawl(idx)
            self.hist.observe(idx, found, shift)
        self.t = 0
        self.t_crawls = self.t_wasted = 0
        self.t_kb = self.t_fresh = self.t_wfresh = 0.0
        self.delays = []

    def step(self):
        web, hist = self.web, self.hist
        changed = web.step()
        hist.tick()
        idx = self.policy.select(hist, web.importance, web.hour, self.budget)
        waited = web.stale_hours[idx].copy()
        found, shift = web.crawl(idx)
        hist.observe(idx, found, shift)
        self.t += 1
        self.t_crawls += len(idx)
        self.t_wasted += int((~found).sum())
        self.t_kb += float(web.size_kb[idx].sum())
        self.t_fresh += float((~web.stale).mean())
        self.t_wfresh += float(web.importance[~web.stale].sum() / web.importance.sum())
        self.delays.extend(waited[found].tolist())
        return changed, idx, found

    def metrics(self):
        t = max(self.t, 1)
        waiting = self.web.stale_hours[self.web.stale]
        delays = np.concatenate([self.delays, waiting]) if len(self.delays) else waiting
        return {
            "freshness": self.t_fresh / t,
            "weighted_freshness": self.t_wfresh / t,
            "staleness_delay": float(delays.mean()) if delays.size else 0.0,
            "crawls": self.t_crawls,
            "megabytes": self.t_kb / 1024,
            "wasted_share": self.t_wasted / max(self.t_crawls, 1),
        }


def run(policy, n=400, seed=0, budget=32, hours=500):
    ep = Episode(policy, n, seed, budget)
    for _ in range(hours):
        ep.step()
    return ep.metrics()
