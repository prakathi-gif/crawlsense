"""Component B: one Q-network shared by every page, deciding crawl or skip.

Double DQN with a dueling head, experience replay and a target network (P7).
"""
import numpy as np
import torch
from torch import nn

STATE = ["p_change", "change_rate", "hours_since_crawl", "importance",
         "changed_last_visit", "recent_change_share", "same_site_changes",
         "hours_since_seen_change", "crawl_price"]
PRICE_MIN, PRICE_MAX = 0.02, 10.0
torch.set_num_threads(1)


def build_state(X, p_change, importance, price, use_predictor=True):
    """Assemble the network input from the feature matrix of `History.features`."""
    n = len(X)
    return np.column_stack([
        p_change if use_predictor else np.zeros(n),
        (X[:, 3] + 4) / 3,
        X[:, 0] / 4,
        np.log(importance),
        X[:, 5],
        X[:, 6],
        X[:, 10],
        X[:, 9] / 5,
        (np.log(np.broadcast_to(price, n)) + 1.5) / 1.5,
    ]).astype(np.float32)


class QNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(len(STATE), width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.value = nn.Linear(width, 1)
        self.adv = nn.Linear(width, 2)  # 0 = skip, 1 = crawl

    def forward(self, s):
        h = self.body(s)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)

    @torch.no_grad()
    def advantage(self, s):
        """Q(crawl) - Q(skip): how much better crawling is than waiting."""
        q = self(torch.as_tensor(np.asarray(s, dtype=np.float32)))
        return (q[:, 1] - q[:, 0]).numpy()


class Replay:
    def __init__(self, size=300_000):
        d = len(STATE)
        self.s = np.zeros((size, d), np.float32)
        self.s2 = np.zeros((size, d), np.float32)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros(size, np.float32)
        self.size, self.pos, self.full = size, 0, 0

    def add(self, s, a, r, s2):
        i = (self.pos + np.arange(len(s))) % self.size
        self.s[i], self.a[i], self.r[i], self.s2[i] = s, a, r, s2
        self.pos = (self.pos + len(s)) % self.size
        self.full = min(self.full + len(s), self.size)

    def sample(self, k, rng):
        i = rng.integers(0, self.full, k)
        return [torch.from_numpy(x[i]) for x in (self.s, self.a, self.r, self.s2)]
