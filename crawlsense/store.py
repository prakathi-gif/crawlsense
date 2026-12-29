"""Save and load trained models."""
import json
from pathlib import Path

import joblib
import torch

from . import policies
from .dqn import QNet

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS, DATA = ROOT / "models", ROOT / "results", ROOT / "data"


def save(predictor, qnet, qnet_np):
    MODELS.mkdir(exist_ok=True)
    joblib.dump(predictor, MODELS / "predictor.joblib", compress=3)
    torch.save(qnet.state_dict(), MODELS / "dqn.pt")
    torch.save(qnet_np.state_dict(), MODELS / "dqn_no_predictor.pt")


def _qnet(name):
    net = QNet()
    net.load_state_dict(torch.load(MODELS / name, weights_only=True))
    return net.eval()


class Models:
    def __init__(self):
        if not (MODELS / "predictor.joblib").exists():
            raise SystemExit("No trained models found. Run:  python train.py")
        self.predictor = joblib.load(MODELS / "predictor.joblib")
        self.qnet = _qnet("dqn.pt")
        self.qnet_np = _qnet("dqn_no_predictor.pt")

    def policy(self, key):
        return {
            "dqn": lambda: policies.DQNPolicy(self.qnet, self.predictor),
            "dqn_no_predictor": lambda: policies.DQNPolicy(
                self.qnet_np, self.predictor, use_predictor=False),
            "predictor_only": lambda: policies.PredictorGreedy(self.predictor),
            "optimal": policies.OptimalRate,
            "proportional": policies.Proportional,
            "uniform": policies.Uniform,
        }[key]()


POLICY_KEYS = ["dqn", "optimal", "uniform", "proportional", "predictor_only",
               "dqn_no_predictor"]


def read_results(name="results.json"):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None
