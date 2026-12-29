"""Schedulers. Each one picks at most `budget` pages to fetch this hour."""
import numpy as np

from .state import PRICE_MAX, PRICE_MIN, build_state


def top(score, budget):
    budget = min(int(budget), len(score))
    if budget <= 0:
        return np.empty(0, dtype=int)
    idx = np.argpartition(-score, budget - 1)[:budget]
    return idx


class Uniform:
    name = "Uniform revisit"

    def select(self, hist, importance, hour, budget):
        return top(hist.tau + np.random.default_rng(hour).random(hist.n) * 1e-3, budget)


class _Scheduled:
    """Turns per-page crawl frequencies into an hourly schedule."""

    def __init__(self):
        self.due = None

    def select(self, hist, importance, hour, budget):
        freq = self.frequencies(hist.change_rate(), importance, budget)
        if self.due is None:
            self.due = np.random.default_rng(0).random(hist.n)
        self.due = np.minimum(self.due + freq, 3.0)
        idx = top(self.due, budget)
        self.due[idx] -= 1.0
        return idx


class Proportional(_Scheduled):
    name = "Proportional to change rate"

    def frequencies(self, rate, importance, budget):
        return np.minimum(budget * rate / rate.sum(), 1.0)


def optimal_frequencies(rate, weight, budget):
    """Maximise sum w*f/(f+rate) subject to sum f = budget (Azar et al., P1)."""
    lo, hi = 1e-9, 1e9
    for _ in range(80):
        mu = np.sqrt(lo * hi)
        f = np.clip(np.sqrt(weight * rate / mu) - rate, 0, 1)
        lo, hi = (mu, hi) if f.sum() > budget else (lo, mu)
    return f


class OptimalRate(_Scheduled):
    name = "Optimal rate (Azar et al.)"

    def frequencies(self, rate, importance, budget):
        return optimal_frequencies(rate, importance, budget)


class PredictorGreedy:
    name = "Predictor only (no DQN)"

    def __init__(self, predictor):
        self.predictor = predictor

    def select(self, hist, importance, hour, budget):
        p = self.predictor.predict_proba(hist.features(hour))[:, 1]
        return top(importance * p, budget)


class DQNPolicy:
    """Crawl the pages with the highest Q(crawl) - Q(skip), up to the budget.

    The network is told what one crawl currently costs. The price rises when more
    pages look worth fetching than the budget allows, and falls when fewer do.
    """

    name = "DQN scheduler"

    def __init__(self, qnet, predictor, use_predictor=True, price=0.3):
        self.qnet, self.predictor = qnet, predictor
        self.use_predictor = use_predictor
        self.price = price
        self.last = None  # inputs of the latest decision, kept for explanations
        if not use_predictor:
            self.name = "DQN without predictor"

    def score(self, hist, importance, hour, price=None):
        X = hist.features(hour)
        p = self.predictor.predict_proba(X)[:, 1]
        state = build_state(X, p, importance, price or self.price, self.use_predictor)
        return self.qnet.advantage(state), p, state, X

    def select(self, hist, importance, hour, budget):
        adv, p, state, X = self.score(hist, importance, hour)
        idx = top(adv, budget)
        self.last = {"advantage": adv, "p_change": p, "state": state, "X": X,
                     "price": self.price}
        wanted = (adv > 0).sum() / max(budget, 1) - 1
        self.price = float(np.clip(self.price * np.exp(0.08 * np.clip(wanted, -1, 1)),
                                   PRICE_MIN, PRICE_MAX))
        return idx
