"""Small local web server behind the dashboard."""
import os
import threading
from collections import OrderedDict
from functools import lru_cache
from urllib.parse import urlsplit

import joblib
from flask import Flask, jsonify, request, send_from_directory

from . import collector, explain, insights, replay
from .runner import Episode
from .sim import KINDS
from .state import PRICE_MAX, PRICE_MIN
from .store import DATA, MODELS, POLICY_KEYS, ROOT, Models, read_results

PAGES, SHOW, HOURS = 400, 18, 168
SNAPSHOTS = DATA / "snapshots.csv"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
# On a public address nobody may make this server fetch pages or change its files.
app.config["PUBLIC"] = os.environ.get("CRAWLSENSE_PUBLIC") == "1"
_lock = threading.Lock()  # models keep per-run state; serve one job at a time
_runs = OrderedDict()
WARM = MODELS / "warm"  # runs worked out beforehand for slow servers, one file each
BUDGETS = range(8, 97, 4)  # what the sliders on the Arena and Live crawl screens offer


@lru_cache(maxsize=1)
def shared():
    models = Models()
    bg_path = MODELS / "explain_background.joblib"
    bg = joblib.load(bg_path) if bg_path.exists() else explain.background(models.policy("dqn"))
    return models, explain.Explainer(models.qnet, models.predictor, bg)


class BadRequest(ValueError):
    pass


def number(source, name, default, lo, hi):
    try:
        value = int(source.get(name, default))
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a whole number.") from None
    if not lo <= value <= hi:
        raise BadRequest(f"{name} must be between {lo} and {hi}.")
    return value


@app.errorhandler(BadRequest)
def bad(err):
    return jsonify(error=str(err)), 400


@app.before_request
def local_only():
    """Refuse other websites that try to drive this local app from your browser."""
    if app.config["PUBLIC"]:
        if request.path.startswith("/api/pages"):
            return jsonify(error="Tracking pages is switched off on the public demo."), 403
    elif request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
        return jsonify(error="Open the dashboard at http://127.0.0.1."), 403
    if request.method == "POST" and not request.is_json:
        return jsonify(error="Send JSON."), 415


def showcase(web):
    """A readable mix of important pages of every kind."""
    pages = []
    for kind in range(len(KINDS)):
        idx = [i for i in range(web.n) if web.kind[i] == kind]
        idx.sort(key=lambda i: -web.importance[i])
        pages += idx[: SHOW // len(KINDS)]
    return pages


def simulate(budget, rival, seed):
    key = (budget, rival, seed)
    if key in _runs:
        _runs.move_to_end(key)
        return _runs[key]
    result = warm("run", *key)
    if result is None:
        result = run_week(*key)
    _runs[key] = result
    while len(_runs) > 6:
        _runs.popitem(last=False)
    return result


def run_week(budget, rival, seed):
    models, _ = shared()
    sides, decisions = {}, []
    for side, name in (("dqn", "dqn"), ("rival", rival)):
        policy = models.policy(name)
        ep = Episode(policy, PAGES, seed, budget)
        pages = showcase(ep.web)
        cells = [[] for _ in pages]
        series = []
        for _ in range(HOURS):
            changed, idx, found = ep.step()
            got = dict(zip(idx.tolist(), found.tolist()))
            for row, page in enumerate(pages):
                cells[row].append([int(changed[page]), int(ep.web.stale[page]),
                                   0 if page not in got else (2 if got[page] else 1)])
            m = ep.metrics()
            series.append([m["weighted_freshness"], m["crawls"], m["wasted_share"],
                           m["staleness_delay"], m["megabytes"]])
            if side == "dqn":
                d = policy.last
                decisions.append({k: d[k][pages].copy()
                                  for k in ("advantage", "p_change", "state", "X")}
                                 | {"crawl": [p in got for p in pages]})
        sides[side] = {"name": policy.name, "cells": cells, "series": series}
    web = ep.web
    info = [{"id": int(p), "kind": KINDS[web.kind[p]], "site": int(web.sites[p]),
             "importance": float(web.importance[p])} for p in pages]
    return {"view": {"pages": info, "hours": HOURS, "budget": budget,
                     "total_pages": PAGES, **sides}, "decisions": decisions}


def sim_args():
    rival = request.args.get("rival", "uniform")
    if rival not in POLICY_KEYS[1:]:
        raise BadRequest("Unknown scheduler.")
    return (number(request.args, "budget", 32, 4, 120), rival,
            number(request.args, "seed", 11, 0, 99999))


@app.get("/api/simulate")
def api_simulate():
    with _lock:
        return jsonify(simulate(*sim_args())["view"])


@app.get("/api/explain")
def api_explain():
    row = number(request.args, "row", 0, 0, SHOW - 1)
    hour = number(request.args, "hour", 0, 0, HOURS - 1)
    with _lock:
        run = simulate(*sim_args())
        _, explainer = shared()
        d = run["decisions"][hour]
        importance = run["view"]["pages"][row]["importance"]
        return jsonify(explain.explain_page(explainer, d, row, importance, d["crawl"][row])
                       | {"crawl": d["crawl"][row]})


def decimal(source, name, default, lo, hi):
    try:
        value = float(source.get(name, default))
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a number.") from None
    if not lo <= value <= hi:  # also refuses nan
        raise BadRequest(f"{name} must be between {lo:g} and {hi:g}.")
    return value


def warm(*key):
    path = WARM / ("-".join(map(str, key)) + ".joblib")
    return joblib.load(path) if path.exists() else None


@lru_cache(maxsize=36)  # the Overview and the Arena share runs
def play(models, key, budget, seed, hours, pages):
    return (warm("play", key, budget, seed, hours, pages)
            or insights.play(models, key, budget, seed, hours, pages))


def prepare_budget(budget, seed=11):
    models, _ = shared()
    for key in POLICY_KEYS:
        name = "-".join(map(str, ("play", key, budget, seed, HOURS, PAGES)))
        joblib.dump(insights.play(models, key, budget, seed, HOURS, PAGES),
                    WARM / f"{name}.joblib", compress=3)
    for rival in POLICY_KEYS[1:]:
        joblib.dump(run_week(budget, rival, seed),
                    WARM / f"run-{budget}-{rival}-{seed}.joblib", compress=3)


def prepare():
    """Work out every slider position on the first set of pages: python -m crawlsense.server"""
    WARM.mkdir(exist_ok=True)
    joblib.Parallel(n_jobs=min(4, joblib.cpu_count()))(
        joblib.delayed(prepare_budget)(b) for b in BUDGETS)


@app.get("/api/arena")
def api_arena():
    budget = number(request.args, "budget", 32, 4, 120)
    seed = number(request.args, "seed", 11, 0, 99999)
    keys = request.args.get("only", ",".join(POLICY_KEYS)).split(",")
    if not set(keys) <= set(POLICY_KEYS):
        raise BadRequest("Unknown scheduler.")
    with _lock:
        return jsonify(insights.arena(shared()[0], budget, seed, keys=keys, play=play))


@app.get("/api/whatif")
def api_whatif():
    a = request.args
    page = {"hours_since": decimal(a, "hours_since", 24, 0, 336),
            "change_every": decimal(a, "change_every", 24, 1, 720),
            "changed_last": number(a, "changed_last", 1, 0, 1),
            "related": decimal(a, "related", 0.2, 0, 1)}
    importance = decimal(a, "importance", 1, 0.15, 6)
    price = decimal(a, "price", 1.7, PRICE_MIN, PRICE_MAX)
    with _lock:
        models, explainer = shared()
        return jsonify(insights.what_if(models, explainer, page, importance, price)
                       | {"map": insights.policy_map(models, page, importance, price)})


@app.get("/api/mode")
def api_mode():
    return jsonify(public=app.config["PUBLIC"])


@app.get("/api/results")
def api_results():
    results = read_results()
    if not results:
        return jsonify(error="No results yet. Run: python train.py"), 404
    return jsonify(results)


@app.get("/api/real")
def api_real():
    results = read_results("real_results.json")
    if not results:
        return jsonify(error="No real-page results yet. Run: python evaluate_real.py"), 404
    return jsonify(results)


def clean_url(value):
    url = str(value or "").strip()
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc or any(c.isspace() for c in url):
        raise BadRequest("Enter a full address starting with http:// or https://")
    return url


def tracked():
    path = DATA / "urls.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    out = {}
    for line in lines:
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            try:
                out[parts[0]] = float(parts[1]) if len(parts) > 1 else 1.0
            except ValueError:
                out[parts[0]] = 1.0
    return out


def save_tracked(pages):
    DATA.mkdir(exist_ok=True)
    text = "# one page per line, optionally followed by importance (0.1 to 10)\n"
    text += "".join(f"{u} {w:g}\n" for u, w in pages.items())
    (DATA / "urls.txt").write_text(text, encoding="utf-8")


def my_pages(budget):
    pages = tracked()
    rows = [r for r in collector.read_csv(SNAPSHOTS) if r["url"] in pages]
    for r in rows:
        r["importance"] = pages[r["url"]]
    models, explainer = shared()
    try:
        ranked = replay.recommend(models, rows, budget, explainer)
    except ValueError as err:
        raise BadRequest(f"data/snapshots.csv: {err}") from None
    seen = {r["url"] for r in ranked}
    return {"pages": ranked, "waiting": [u for u in pages if u not in seen]}


@app.get("/api/pages")
def api_pages():
    with _lock:
        return jsonify(my_pages(number(request.args, "budget", 3, 1, 1000)))


@app.post("/api/pages")
def api_add():
    body = request.get_json()
    url = clean_url(body.get("url"))
    try:
        weight = float(body.get("importance") or 1)
    except (TypeError, ValueError):
        raise BadRequest("Importance must be a number.") from None
    if not 0.1 <= weight <= 10:
        raise BadRequest("Importance must be between 0.1 and 10.")
    with _lock:
        save_tracked(tracked() | {url: weight})
    return jsonify(ok=True)


@app.post("/api/pages/remove")
def api_remove():
    url = request.get_json().get("url")
    with _lock:
        pages = tracked()
        pages.pop(url, None)
        save_tracked(pages)
    return jsonify(ok=True)


@app.post("/api/pages/check")
def api_check():
    """Fetch new pages first, then the ones the DQN ranks highest."""
    budget = number(request.get_json(), "budget", 3, 1, 50)
    with _lock:
        state = my_pages(budget)
        weights = tracked()
    due = state["waiting"] + [p["url"] for p in state["pages"] if p["crawl"]]
    saved, errors = collector.collect(SNAPSHOTS, [(u, weights[u]) for u in due[:budget]])
    return jsonify(saved=len(saved), errors=errors)


@app.post("/api/replay")
def api_replay():
    body = request.get_json()
    share = number(body, "share", 25, 1, 100) / 100
    if body.get("sample"):
        rows = collector.read_csv(DATA / "sample_recording.csv")
    else:
        rows = body.get("rows")
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise BadRequest("Choose a CSV file first.")
    if len(rows) > 100_000:
        raise BadRequest("The file is too large: 100,000 rows at most.")
    with _lock:
        try:
            return jsonify(replay.evaluate(shared()[0], rows, share))
        except ValueError as err:
            raise BadRequest(str(err)) from None


@app.get("/")
def index():
    return send_from_directory(ROOT / "web", "index.html")


@app.get("/<path:name>")
def static_file(name):
    return send_from_directory(ROOT / "web", name)


if __name__ == "__main__":
    from crawlsense.server import prepare  # so that worker processes can import it
    prepare()
