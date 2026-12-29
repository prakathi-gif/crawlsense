"""Use the trained scheduler on recorded snapshots of real pages."""
from datetime import datetime, timezone
from urllib.parse import urlsplit

import numpy as np

from . import explain
from .history import History

HOUR = 3600.0


def parse(rows):
    """Turn CSV rows into {url: [(hours_since_epoch, hash, size_kb, importance)]}."""
    pages = {}
    for line, r in enumerate(rows, start=2):
        try:
            stamp = datetime.fromisoformat(r["timestamp"].strip().replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            item = (stamp.timestamp() / HOUR, r["hash"].strip(),
                    float(r.get("size_bytes") or 10_000) / 1024,
                    float(np.clip(float(r.get("importance") or 1), 0.1, 10)))
            url = r["url"].strip()
            if not url or not item[1] or not np.isfinite(item[2]):
                raise ValueError
        except (KeyError, ValueError, AttributeError):
            raise ValueError(
                f"Row {line} is not valid. Needed columns: timestamp, url, hash, "
                "size_bytes, importance.") from None
        pages.setdefault(url, []).append(item)
    for snaps in pages.values():
        snaps.sort()
    return pages


def _sites(urls):
    hosts = [urlsplit(u).netloc or u for u in urls]
    order = {h: i for i, h in enumerate(dict.fromkeys(hosts))}
    return [order[h] for h in hosts]


def build_history(pages, now):
    """Feed every recorded visit, in time order, into the observation history."""
    urls = list(pages)
    hist = History(_sites(urls), [pages[u][-1][2] for u in urls])
    events = sorted((s[0], i, k) for i, u in enumerate(urls) for k, s in enumerate(pages[u]))
    clock = events[0][0] if events else now
    for t, i, k in events:
        hist.tick(t - clock)
        clock = t
        snap = pages[urls[i]][k]
        if k == 0:  # first copy: nothing to compare with yet
            hist.tau[i] = 0.0
            continue
        prev = pages[urls[i]][k - 1]
        shift = abs(snap[2] - prev[2]) / max(prev[2], 1)
        hist.observe([i], [snap[1] != prev[1]], [shift])
    hist.tick(max(0.0, now - clock))
    return urls, hist


def recommend(models, rows, budget, explainer, now=None):
    """Which tracked pages should be fetched now, and why."""
    pages = parse(rows)
    if not pages:
        return []
    now = now if now is not None else datetime.now(timezone.utc).timestamp() / HOUR
    urls, hist = build_history(pages, now)
    weight = np.array([pages[u][-1][3] for u in urls])
    policy = models.policy("dqn")
    policy.price = 0.3
    adv, p, state, X = policy.score(hist, weight, int(now))
    chosen = set(np.argsort(-adv)[:budget].tolist())
    decision = {"advantage": adv, "p_change": p, "state": state, "X": X}
    out = []
    for rank, i in enumerate(np.argsort(-adv)):
        i = int(i)
        info = explain.explain_page(explainer, decision, i, weight[i], i in chosen)
        snaps = pages[urls[i]]
        out.append(info | {
            "url": urls[i], "rank": rank + 1, "crawl": i in chosen,
            "snapshots": len(snaps),
            "changes_seen": sum(a[1] != b[1] for a, b in zip(snaps, snaps[1:])),
            "hours_since": float(max(0.0, now - snaps[-1][0])),
        })
    return out


def evaluate(models, rows, share=0.25, keys=("dqn", "optimal", "uniform")):
    """Replay a recording: at each recorded time a scheduler may fetch only a share
    of the pages; we check how up to date its copies are against the recording."""
    pages = parse(rows)
    urls = [u for u in pages if len(pages[u]) > 1]
    if len(urls) < 4:
        raise ValueError("Replay needs at least 4 pages with 2 or more snapshots each.")
    slots = sorted({round(s[0]) for u in urls for s in pages[u]})
    if len(slots) < 24:
        raise ValueError(f"Replay needs at least 24 recording times; this file has {len(slots)}.")
    n = len(urls)
    latest = np.empty((len(slots), n), dtype=object)
    for i, u in enumerate(urls):
        k, snaps = 0, pages[u]
        for t, slot in enumerate(slots):
            while k + 1 < len(snaps) and round(snaps[k + 1][0]) <= slot:
                k += 1
            latest[t, i] = snaps[k][1]
    weight = np.array([pages[u][-1][3] for u in urls])
    budget = max(1, int(round(share * n)))
    out = {}
    for key in keys:
        policy = models.policy(key)
        hist = History(_sites(urls), [pages[u][-1][2] for u in urls])
        copy = latest[0].copy()
        fresh, wasted, crawls = [], 0, 0
        for t in range(1, len(slots)):
            hist.tick(slots[t] - slots[t - 1])
            idx = policy.select(hist, weight, slots[t], budget)
            found = latest[t, idx] != copy[idx]
            copy[idx] = latest[t, idx]
            hist.observe(idx, found)
            crawls += len(idx)
            wasted += int((~found.astype(bool)).sum())
            fresh.append(float(weight[copy == latest[t]].sum() / weight.sum()))
        out[key] = {"name": policy.name, "weighted_freshness": float(np.mean(fresh)),
                    "wasted_share": wasted / max(crawls, 1), "crawls": crawls}
    return {"pages": n, "times": len(slots), "budget": budget, "policies": out}
