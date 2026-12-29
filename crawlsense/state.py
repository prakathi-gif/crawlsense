"""What the Q-network sees, and how to run a trained one without PyTorch.

Only training needs PyTorch. The dashboard and the evaluation use `TrainedQNet`,
which does the same arithmetic in NumPy.
"""
import numpy as np

STATE = ["p_change", "change_rate", "hours_since_crawl", "importance",
         "changed_last_visit", "recent_change_share", "same_site_changes",
         "hours_since_seen_change", "crawl_price"]
PRICE_MIN, PRICE_MAX = 0.02, 10.0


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


class TrainedQNet:
    """A trained dueling network, read from the .npz file next to its .pt file."""

    def __init__(self, path):
        with np.load(path) as w:
            self.w = {name: w[name] for name in w.files}

    def advantage(self, s):
        """Q(crawl) - Q(skip). The state value is in both, so it cancels out."""
        w, h = self.w, np.asarray(s, dtype=np.float32)
        for layer in ("body.0", "body.2"):
            h = np.maximum(h @ w[layer + ".weight"].T + w[layer + ".bias"], 0)
        a = h @ w["adv.weight"].T + w["adv.bias"]
        return a[:, 1] - a[:, 0]
