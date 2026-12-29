"""Component A: will this page have changed since we last saw it?"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .sim import Web


def collect(seed, n=400, hours=900, warmup=300, web=None):
    """Visit pages after random gaps and record (features, did it change)."""
    web = web or Web(n, seed)
    n = web.n
    hist = web.new_history()
    rng = np.random.default_rng(seed + 10_000)
    target = np.exp(rng.uniform(0, np.log(336), n)).astype(int) + 1
    X, y = [], []
    for t in range(hours):
        web.step()
        hist.tick()
        idx = np.flatnonzero(hist.tau >= target)
        if idx.size == 0:
            continue
        feats = hist.features(web.hour)[idx]
        found, shift = web.crawl(idx)
        if t >= warmup:
            X.append(feats)
            y.append(found)
        hist.observe(idx, found, shift)
        target[idx] = np.exp(rng.uniform(0, np.log(336), idx.size)).astype(int) + 1
    return np.vstack(X), np.concatenate(y).astype(int)


def scores(y, p):
    hat = p >= 0.5
    return {
        "accuracy": accuracy_score(y, hat),
        "precision": precision_score(y, hat),
        "recall": recall_score(y, hat),
        "f1": f1_score(y, hat),
        "roc_auc": roc_auc_score(y, p),
        "majority_accuracy": float(max(y.mean(), 1 - y.mean())),
    }


def train(max_rows=60_000, seed=0):
    parts = [collect(seed=s) for s in range(1, 9)]
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    keep = np.random.default_rng(seed).permutation(len(y))[:max_rows]
    model = GradientBoostingClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.08, subsample=0.7, random_state=seed)
    model.fit(X[keep], y[keep])
    tests = [collect(seed=s) for s in (98, 99)]  # pages the model has never seen
    X_test = np.vstack([t[0] for t in tests])
    y_test = np.concatenate([t[1] for t in tests])
    report = scores(y_test, model.predict_proba(X_test)[:, 1])
    # the frequency-only approach of P3/P4, on the same test visits
    base = scores(y_test, X_test[:, 4])
    report["rate_only"] = {k: base[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
    report["train_rows"] = int(len(keep))
    report["test_rows"] = int(len(y_test))
    return model, report
