"""Data behind the Arena and Decision lab dashboards.

Nothing here trains or changes a model: it runs the existing schedulers side by
side, and asks the trained network about pages that the user makes up.
"""
import numpy as np

from . import explain
from .state import build_state
from .history import FEATURES, K
from .runner import Episode
from .sim import KINDS, Web
from .store import POLICY_KEYS

LAB_HOUR = 12        # the made-up page is always judged at noon
LAB_GAP = 12.0       # hours between its past visits
LAB_SIZE_KB = 66.0   # a typical page size in the simulator
MAP_HOURS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96, 168]
MAP_EVERY = [2, 4, 6, 8, 12, 24, 48, 72, 168, 336]


def play(models, key, budget, seed, hours=168, pages=400):
    """One scheduler's week. Freshness is a running average; `stale` holds one
    string per hour with a 1 for every page whose copy is out of date."""
    ep = Episode(models.policy(key), pages, seed, budget)
    web = ep.web
    series, stale, crawled = [], [], []
    age = ep.hist.tau.astype(int).tolist()  # hours since each page was crawled, at the start
    fresh, crawls = np.zeros(len(KINDS)), np.zeros(len(KINDS))
    for _ in range(hours):
        _, idx, _ = ep.step()
        series.append(ep.t_wfresh / ep.t)
        stale.append("".join("1" if s else "0" for s in web.stale))
        crawled.append(idx.tolist())
        for k in range(len(KINDS)):
            own = web.kind == k
            weight = web.importance[own]
            fresh[k] += weight[~web.stale[own]].sum() / max(weight.sum(), 1e-9)
        crawls += np.bincount(web.kind[idx], minlength=len(KINDS))
    return {
        "series": series, "stale": stale, "crawled": crawled, "age": age, "metrics": ep.metrics(),
        "kinds": {name: {"weighted_freshness": float(fresh[k] / hours),
                         "crawl_share": float(crawls[k] / max(crawls.sum(), 1))}
                  for k, name in enumerate(KINDS)},
    }


def arena(models, budget, seed, hours=168, pages=400, keys=POLICY_KEYS, play=play):
    """Several schedulers on identical pages. `play` can be a cached version."""
    web = Web(pages, seed)
    return {"hours": hours, "budget": budget,
            "policies": {k: play(models, k, budget, seed, hours, pages) for k in keys},
            "pages": [{"site": int(web.sites[i]), "kind": KINDS[web.kind[i]],
                       "importance": round(float(web.importance[i]), 2)} for i in range(pages)],
            "kind_counts": {name: int((web.kind == k).sum()) for k, name in enumerate(KINDS)}}


def made_up_pages(hours_since, change_every, changed_last, related):
    """Feature rows for imaginary pages, in the order of history.FEATURES.

    Inputs may be arrays. Values a user is not asked for follow from the others,
    so that a row never contradicts itself.
    """
    tau, every, last, related = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, dtype=float))
          for v in (hours_since, change_every, changed_last, related)))
    rate = 1 / every
    # visits LAB_GAP hours apart would have found a change this often
    share = np.maximum(1 - np.exp(-rate * LAB_GAP), last / K)
    angle = 2 * np.pi * LAB_HOUR / 24
    columns = {
        "hours_since_crawl": np.log1p(tau),
        "hour_sin": np.full(tau.shape, np.sin(angle)),
        "hour_cos": np.full(tau.shape, np.cos(angle)),
        "change_rate": np.log(rate),
        "poisson_chance": 1 - np.exp(-rate * tau),
        "changed_last_visit": last,
        "recent_change_share": share,
        "last3_change_share": share,
        "usual_gap": np.log1p(np.full(tau.shape, LAB_GAP)),
        # a change seen at the last visit was seen exactly `tau` hours ago
        "hours_since_seen_change": np.log1p(np.where(last > 0, tau, tau + every)),
        "same_site_changes": related,
        "last_size_shift": np.full(tau.shape, 0.06),
        "page_size": np.full(tau.shape, np.log(LAB_SIZE_KB)),
    }
    return np.column_stack([columns[name] for name in FEATURES])


def _decide(models, X, importance, price):
    p = models.predictor.predict_proba(X)[:, 1]
    state = build_state(X, p, np.full(len(X), importance), price)
    return {"advantage": models.qnet.advantage(state), "p_change": p, "state": state, "X": X}


def what_if(models, explainer, page, importance, price):
    """The decision for one made-up page, and why."""
    d = _decide(models, made_up_pages(**page), importance, price)
    crawl = bool(d["advantage"][0] > 0)
    return explain.explain_page(explainer, d, 0, importance, crawl) | {"crawl": crawl}


def policy_map(models, page, importance, price):
    """Crawl score over time since last crawl (columns) and change interval (rows)."""
    hours, every = np.meshgrid(MAP_HOURS, MAP_EVERY)
    grid = page | {"hours_since": hours.ravel(), "change_every": every.ravel()}
    d = _decide(models, made_up_pages(**grid), importance, price)
    return {"hours_since": MAP_HOURS, "change_every": MAP_EVERY,
            "score": d["advantage"].reshape(hours.shape).tolist()}
