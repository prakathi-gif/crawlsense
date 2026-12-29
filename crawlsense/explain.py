"""Component C: SHAP explanations for the predictor and the DQN (P8, P9)."""
from itertools import product
from math import factorial

import numpy as np
import shap

from .state import STATE
from .history import FEATURES, LABELS
from .runner import Episode

SHOWN = STATE[:-1]  # the price is the same for every page, so it explains nothing

SUBSETS = np.array(list(product([False, True], repeat=len(SHOWN))))


def _shapley_weights():
    """Row i turns the scores of all subsets into the Shapley value of input i."""
    k, size = len(SHOWN), SUBSETS.sum(axis=1)
    with_i = np.array([factorial(max(n - 1, 0)) * factorial(k - n) / factorial(k) for n in size])
    without = np.array([factorial(n) * factorial(max(k - n - 1, 0)) / factorial(k) for n in size])
    return np.where(SUBSETS.T, with_i, -without)


WEIGHTS = _shapley_weights()


def background(qnet_policy, seed=321, size=64):
    """Typical page states, the reference point for every explanation."""
    ep = Episode(qnet_policy, seed=seed, budget=32)
    for _ in range(96):
        ep.step()
    rng = np.random.default_rng(seed)
    idx = rng.choice(ep.web.n, size, replace=False)
    return {"state": qnet_policy.last["state"][idx], "X": qnet_policy.last["X"][idx]}


class Explainer:
    def __init__(self, qnet, predictor, bg):
        self.qnet, self.bg = qnet, bg
        self.tree = shap.TreeExplainer(predictor)

    def decision(self, states):
        """Shapley value of each input for Q(crawl) - Q(skip), computed exactly.

        With 8 inputs there are only 256 subsets, so all of them are tried: known
        inputs come from the page, the others from each background page in turn.
        This equals shap.explainers.Exact (see the tests) without its slow start.
        """
        ref, out = self.bg["state"], []
        for row in np.atleast_2d(states):
            mixed = np.where(SUBSETS[:, None, :], row[:-1], ref[None, :, :-1])
            full = np.concatenate([mixed, np.full(mixed.shape[:2] + (1,), row[-1])], axis=2)
            score = self.qnet.advantage(full.reshape(-1, full.shape[2]))
            out.append(WEIGHTS @ score.reshape(len(SUBSETS), len(ref)).mean(axis=1))
        return np.array(out)

    def prediction(self, X):
        """Contribution of each feature to the predictor's log-odds of change."""
        return np.asarray(self.tree.shap_values(np.atleast_2d(X)))


def facts(x, p_change, importance):
    """Readable description of each DQN input for one page."""
    x = dict(zip(FEATURES, x))
    hours = np.expm1(x["hours_since_crawl"])
    since = np.expm1(x["hours_since_seen_change"])
    rate = np.exp(x["change_rate"])
    every = 1 / rate
    level = "high" if importance > 1.5 else "low" if importance < 0.6 else "about average"
    return {
        "p_change": f"predicted chance of a change is {p_change:.0%}",
        "change_rate": f"it changes about every {every:.0f} h" if every >= 1.5
                       else "it changes about every hour",
        "hours_since_crawl": f"it was last crawled {hours:.0f} h ago",
        "importance": f"its importance is {level} ({importance:.1f}× average)",
        "changed_last_visit": "it had changed at the last visit" if x["changed_last_visit"]
                              else "it had not changed at the last visit",
        "recent_change_share": f"{x['recent_change_share']:.0%} of recent visits found a change",
        "same_site_changes": f"{x['same_site_changes']:.0%} of related pages just changed",
        "hours_since_seen_change": f"a change was last seen {since:.0f} h ago",
    }


def describe(crawl, values, text):
    """'Crawled because ...' from the inputs that pushed towards the decision."""
    sign = 1 if crawl else -1
    order = np.argsort(-sign * values)
    reasons = [text[SHOWN[i]] for i in order if sign * values[i] > 0][:3]
    if not reasons:
        return ("Crawled because other pages looked even less worthwhile."
                if crawl else "Skipped because other pages ranked higher for this budget.")
    body = reasons[0] if len(reasons) == 1 else ", ".join(reasons[:-1]) + " and " + reasons[-1]
    verb = "Crawled" if crawl else "Skipped"
    return f"{verb} because {body}."


def bars(names, values):
    order = np.argsort(-np.abs(values))
    return [{"name": LABELS[names[i]], "value": float(values[i])} for i in order]


def explain_page(explainer, decision, page, importance, crawl):
    """Everything the dashboard shows about one decision."""
    values = explainer.decision(decision["state"][page])[0]
    pred = explainer.prediction(decision["X"][page])[0]
    merged = {}
    for name, v in zip(FEATURES, pred):
        label = "time of day" if name.startswith("hour_") else LABELS[name]
        merged[label] = merged.get(label, 0.0) + float(v)
    text = facts(decision["X"][page], decision["p_change"][page], importance)
    return {
        "reason": describe(crawl, values, text),
        "advantage": float(decision["advantage"][page]),
        "p_change": float(decision["p_change"][page]),
        "importance": float(importance),
        "decision_bars": bars(SHOWN, values),
        "predictor_bars": [{"name": k, "value": v} for k, v in
                           sorted(merged.items(), key=lambda kv: -abs(kv[1]))[:7]],
    }


def study(explainer, states, seed=0):
    """Global importance plus the two sanity checks of section 6.4/6.5."""
    values = explainer.decision(states)
    rng = np.random.default_rng(seed)
    order = np.argsort(-np.abs(values), axis=1)
    ref = explainer.bg["state"]
    base = explainer.qnet.advantage(states)

    def removed(cols):
        shift, flips = [], []
        for _ in range(20):  # average over several typical replacement values
            z = states.copy()
            donor = ref[rng.integers(0, len(ref), len(states))]
            rows = np.arange(len(states))[:, None]
            z[rows, cols] = donor[rows, cols]
            new = explainer.qnet.advantage(z)
            shift.append(np.abs(new - base).mean())
            flips.append(((new > 0) != (base > 0)).mean())
        return {"score_shift": float(np.mean(shift)), "decisions_flipped": float(np.mean(flips))}

    half = len(states) // 2
    a, b = (np.abs(values[:half]).mean(0), np.abs(values[half:]).mean(0))
    rank = lambda v: np.argsort(np.argsort(v))
    return {
        "importance": bars(SHOWN, np.abs(values).mean(0)),
        "remove_top2": removed(order[:, :2]),
        "remove_bottom2": removed(order[:, -2:]),
        "consistency": float(np.corrcoef(rank(a), rank(b))[0, 1]),
        "pages_explained": int(len(states)),
    }
