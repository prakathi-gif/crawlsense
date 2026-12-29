"""Train the Q-network inside the simulator (component B).

Every page is one Markov decision process and all pages share the network. Each
page is given a random crawl price during training, so one network learns how to
behave under any bandwidth budget.

The reward uses the simulator's knowledge of whether a copy is out of date. The
network's *input* never does: it only holds what a crawler could observe.
"""
import numpy as np
import torch

from .dqn import QNet, Replay
from .sim import Web
from .state import PRICE_MAX, PRICE_MIN, build_state

GAMMA = 0.98
AGE_PENALTY = 0.03    # how much faster the penalty grows the longer a copy is stale
FOUND_REBATE = 0.2    # a crawl that captures a change is cheaper ...
WASTE_EXTRA = 0.1     # ... and one that finds nothing costs more


def reward(web, idx, found, price):
    age = np.minimum(np.log1p(web.stale_hours), 3)
    r = -web.importance * web.stale * (1 + AGE_PENALTY * age)
    r[idx] -= price[idx] * np.where(found, 1 - FOUND_REBATE, 1 + WASTE_EXTRA)
    return (0.5 * r).astype(np.float32)


def train(predictor, use_predictor=True, episodes=50, hours=400, n=400, seed=0,
          lr=1e-3, updates=2, log=None, make_web=None, start_from=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    qnet, target = QNet(), QNet()
    if start_from is not None:
        qnet.load_state_dict(start_from.state_dict())
    target.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, episodes * hours * updates, lr * 0.05)
    memory = Replay(600_000)
    curve = []
    for ep in range(episodes):
        web = make_web(rng) if make_web else Web(n, 1000 + ep)
        hist = web.new_history()
        price = np.exp(rng.uniform(np.log(PRICE_MIN), np.log(PRICE_MAX), n))
        eps = max(0.05, 0.5 - ep / episodes)
        prev, rewards, losses = None, [], []
        for _ in range(hours):
            web.step()
            hist.tick()
            X = hist.features(web.hour)
            p = predictor.predict_proba(X)[:, 1]
            state = build_state(X, p, web.importance, price, use_predictor)
            if prev is not None:
                keep = rng.random(n) < 0.5
                memory.add(prev[0][keep], prev[1][keep], prev[2][keep], state[keep])
            act = qnet.advantage(state) > 0
            explore = rng.random(n) < eps
            act = np.where(explore, rng.random(n) < rng.choice([0.03, 0.1, 0.3]), act)
            idx = np.flatnonzero(act)
            found, shift = web.crawl(idx)
            hist.observe(idx, found, shift)
            r = reward(web, idx, found, price)
            prev = (state, act.astype(np.int64), r)
            rewards.append(r.mean())
            if memory.full < 5000:
                continue
            for _ in range(updates):
                s, a, rw, s2 = memory.sample(256, rng)
                q = qnet(s).gather(1, a[:, None])[:, 0]
                with torch.no_grad():
                    best = qnet(s2).argmax(1, keepdim=True)  # Double DQN
                    y = rw + GAMMA * target(s2).gather(1, best)[:, 0]
                loss = torch.nn.functional.smooth_l1_loss(q, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
                with torch.no_grad():
                    for tp, qp in zip(target.parameters(), qnet.parameters()):
                        tp.mul_(0.995).add_(qp, alpha=0.005)
        curve.append({"episode": ep + 1, "epsilon": round(float(eps), 2),
                      "reward": float(np.mean(rewards)),
                      "loss": float(np.mean(losses)) if losses else None})
        if log:
            log(curve[-1])
    return qnet.eval(), curve
