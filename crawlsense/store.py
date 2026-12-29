"""Save and load trained models."""
import json
from pathlib import Path

import joblib
import numpy as np

from . import policies
from .state import TrainedQNet

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS, DATA = ROOT / "models", ROOT / "results", ROOT / "data"


def save_qnet(qnet, name):
    """The .pt file is for further training, the .npz file for running."""
    import torch
    torch.save(qnet.state_dict(), MODELS / f"{name}.pt")
    np.savez(MODELS / f"{name}.npz", **{k: v.numpy() for k, v in qnet.state_dict().items()})


def load_for_training(name):
    import torch
    from .dqn import QNet
    net = QNet()
    net.load_state_dict(torch.load(MODELS / f"{name}.pt", weights_only=True))
    return net.eval()


def save(predictor, qnet, qnet_np):
    MODELS.mkdir(exist_ok=True)
    joblib.dump(predictor, MODELS / "predictor.joblib", compress=3)
    save_qnet(qnet, "dqn")
    save_qnet(qnet_np, "dqn_no_predictor")


class Models:
    def __init__(self):
        if not (MODELS / "predictor.joblib").exists():
            raise SystemExit("No trained models found. Run:  python train.py")
        self.predictor = joblib.load(MODELS / "predictor.joblib")
        self.qnet = TrainedQNet(MODELS / "dqn.npz")
        self.qnet_np = TrainedQNet(MODELS / "dqn_no_predictor.npz")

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
