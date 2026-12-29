"""Compare every scheduler on pages none of the models were trained on."""
import numpy as np

from . import explain
from .history import LABELS, FEATURES
from .runner import Episode, run
from .store import POLICY_KEYS

PAGES = 400
BUDGETS = [8, 16, 24, 32, 48, 64, 96]  # crawls per hour
SEEDS = [500, 501, 502, 503, 504]
HOURS = 500


def sweep(models, log=print):
    out = {}
    for key in POLICY_KEYS:
        out[key] = []
        for b in BUDGETS:
            runs = [run(models.policy(key), PAGES, s, b, HOURS) for s in SEEDS]
            row = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            row["budget"] = b
            row["weighted_freshness_std"] = float(np.std([r["weighted_freshness"] for r in runs]))
            out[key].append(row)
        log(f"  evaluated {models.policy(key).name}")
    return out


def crawls_needed(rows, metric, target):
    """Crawls per hour needed to reach `target`, interpolated between budgets."""
    y = np.maximum.accumulate([r[metric] for r in rows])
    x = [r["budget"] for r in rows]
    if target > y[-1] or target < y[0]:
        return None
    return float(np.interp(target, y, x))


def savings(table):
    """Bandwidth saved by the DQN against each baseline at equal freshness."""
    out = {}
    for metric in ("weighted_freshness", "freshness"):
        rows = []
        for key in POLICY_KEYS[1:]:
            cases = []
            for point in table[key][1:-1]:
                mine = crawls_needed(table["dqn"], metric, point[metric])
                if mine is not None:
                    cases.append({"budget": point["budget"], "target": point[metric],
                                  "dqn_needs": mine,
                                  "saved": 1 - mine / point["budget"]})
            rows.append({"policy": key, "cases": cases,
                         "mean_saved": float(np.mean([c["saved"] for c in cases]))
                         if cases else None})
        out[metric] = rows
    return out


def savings_of(ours, others):
    """Mean share of crawls saved by `ours` against each other scheduler."""
    out = {}
    for metric in ("weighted_freshness", "freshness"):
        out[metric] = {}
        for key, rows in others.items():
            saved = [1 - mine / point["budget"] for point in rows[1:-1]
                     if (mine := crawls_needed(ours, metric, point[metric])) is not None]
            out[metric][key] = float(np.mean(saved)) if saved else None
    return out


def explanation_report(models, size=200):
    policy = models.policy("dqn")
    bg = explain.background(models.policy("dqn"))
    ex = explain.Explainer(models.qnet, models.predictor, bg)
    ep = Episode(policy, PAGES, seed=600, budget=32)
    for _ in range(120):
        ep.step()
    idx = np.random.default_rng(0).choice(PAGES, size, replace=False)
    report = explain.study(ex, policy.last["state"][idx])
    pred = np.abs(ex.prediction(policy.last["X"][idx])).mean(0)
    report["predictor_importance"] = explain.bars(FEATURES, pred)
    return report, bg
