"""Test every scheduler on real page changes (Wikipedia edits).

    python evaluate_real.py          about 2 minutes; writes results/real_results.json

Days 1-30 may be learned from. Days 31-60 are the test: 7 days of plain
round-robin crawling so every scheduler starts with some history, then 23 days
that are measured. Two versions of our system are tested:

  dqn          trained only in the simulator, never saw a real page
  dqn_adapted  the same network, trained further on days 1-30
"""
import json
import time

import joblib
import numpy as np
import torch
from sklearn.ensemble import GradientBoostingClassifier

from crawlsense import evaluate, policies, predictor, recorded, trainer
from crawlsense.runner import WARMUP, Episode
from crawlsense.store import MODELS, RESULTS, Models

BUDGETS = [2, 4, 8, 16, 24, 32, 48]  # crawls per hour, for 320 pages
SHOWN = 8                            # the budget used for the detailed breakdown
KEYS = ["dqn", "dqn_adapted", "optimal", "uniform", "proportional", "predictor_only"]


def real_visits(data, start, seeds):
    parts = [predictor.collect(s, hours=recorded.TRAIN_HOURS - 1, warmup=WARMUP,
                               web=recorded.RecordedWeb(data, start)) for s in seeds]
    return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def adapt(models, data):
    """Refit the predictor and continue training the DQN on days 1-30 only."""
    X, y = real_visits(data, 0, range(1, 7))
    model = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.08,
                                       subsample=0.7, random_state=0).fit(X, y)
    hours = 400
    last_start = recorded.TRAIN_HOURS - hours
    qnet, curve = trainer.train(
        model, episodes=25, hours=hours, n=data["version"].shape[1], lr=3e-4,
        start_from=models.qnet,
        make_web=lambda rng: recorded.RecordedWeb(data, int(rng.integers(0, last_start + 1))))
    return model, qnet, curve


def test(policy, data, budget):
    """Metrics over the test period, plus the share of time each page was fresh."""
    ep = Episode(policy, budget=budget, web=recorded.RecordedWeb(data, recorded.TRAIN_HOURS))
    hours = data["version"].shape[0] - 1 - ep.web.hour
    fresh = np.zeros(ep.web.n)
    series = []
    for _ in range(hours):
        ep.step()
        fresh += ~ep.web.stale
        series.append(ep.t_wfresh / ep.t)
    return ep.metrics() | {"budget": budget}, fresh / hours, series


def difference(a, b, weight, seed=0):
    """Weighted freshness of a minus b, with a 95% interval from resampling pages."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(weight), (4000, len(weight)))
    diffs = ((a - b)[pick] * weight[pick]).sum(1) / weight[pick].sum(1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"mean": float(((a - b) * weight).sum() / weight.sum()),
            "low": float(low), "high": float(high)}


def data_saved(ours, other):
    """Mean share of megabytes saved at equal weighted freshness."""
    fresh = np.maximum.accumulate([r["weighted_freshness"] for r in ours])
    size = [r["megabytes"] for r in ours]
    return float(np.mean([1 - np.interp(r["weighted_freshness"], fresh, size) / r["megabytes"]
                          for r in other[1:-1] if fresh[0] <= r["weighted_freshness"] <= fresh[-1]]))


def main():
    begin = time.time()
    data = recorded.load()
    models = Models()
    print("1/3  Adapting to real pages (days 1-30)")
    model, qnet, curve = adapt(models, data)
    joblib.dump(model, MODELS / "predictor_real.joblib", compress=3)
    torch.save(qnet.state_dict(), MODELS / "dqn_real.pt")

    print("2/3  Testing the change predictor (days 31-60)")
    X, y = real_visits(data, recorded.TRAIN_HOURS, (101, 102))
    scores = {"simulator": predictor.scores(y, models.predictor.predict_proba(X)[:, 1]),
              "adapted": predictor.scores(y, model.predict_proba(X)[:, 1]),
              "rate_only": predictor.scores(y, X[:, 4]), "visits": int(len(y))}

    print("3/3  Testing every scheduler (days 31-60)")
    make = {k: (lambda k=k: models.policy(k)) for k in KEYS if k != "dqn_adapted"}
    make["dqn_adapted"] = lambda: policies.DQNPolicy(qnet, model)
    table, pages, series = {}, {}, {}
    for key in KEYS:
        table[key] = []
        for b in BUDGETS:
            row, fresh, line = test(make[key](), data, b)
            table[key].append(row)
            if b == SHOWN:
                pages[key], series[key] = fresh, line
        print(f"     {key:15s}" + "  ".join(f"{r['weighted_freshness']:.3f}" for r in table[key]))

    weight, sites = data["importance"], data["sites"]
    ours = ["dqn", "dqn_adapted"]
    saved = {m: evaluate.savings_of(table[m], {o: table[o] for o in KEYS if o not in ours})
             for m in ours}
    edits = np.array(data["edits"])
    out = {
        "setup": {"pages": int(len(weight)), "wikis": data["wikis"], "start": data["start"],
                  "edits": int(edits.sum()), "median_edits": float(np.median(edits)),
                  "never_edited": int((edits == 0).sum()),
                  "test_hours": len(series["dqn"]), "budgets": BUDGETS, "shown": SHOWN},
        "table": table, "savings": saved,
        "data_saved": {m: {o: data_saved(table[m], table[o]) for o in KEYS if o not in ours}
                       for m in ours}, "predictor": scores, "series": series,
        "training": curve,
        "difference": {m: {o: difference(pages[m], pages[o], weight)
                           for o in KEYS if o not in ours} for m in ours},
        "by_wiki": {w: {k: float((pages[k] * weight)[sites == i].sum() / weight[sites == i].sum())
                        for k in KEYS} for i, w in enumerate(data["wikis"])},
    }
    (RESULTS / "real_results.json").write_text(json.dumps(out, indent=1))
    for m in ours:
        print(m, "saves", {k: v and round(v, 3) for k, v in saved[m]["weighted_freshness"].items()})
        print("   difference at", SHOWN, out["difference"][m])
    print({k: {m: round(v, 3) for m, v in s.items()} for k, s in scores.items() if k != "visits"})
    print(f"Done in {time.time() - begin:.0f} s.")


if __name__ == "__main__":
    main()
