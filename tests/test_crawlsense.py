import gzip
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from crawlsense import collector, insights, recorded, replay, server
from crawlsense.history import FEATURES, History
from crawlsense.policies import optimal_frequencies
from crawlsense.runner import Episode
from crawlsense.sim import Web
from crawlsense.store import DATA, POLICY_KEYS, Models


@pytest.fixture(scope="module")
def models():
    return Models()


def test_same_seed_gives_same_changes_whatever_is_crawled():
    a, b = Web(50, 3), Web(50, 3)
    for hour in range(40):
        np.testing.assert_array_equal(a.step(), b.step())
        a.crawl(np.arange(50))


def test_history_records_only_yes_or_no():
    h = History([0, 0, 1], [10, 10, 10])
    h.tick(5)
    h.observe([0, 1], [True, False])
    assert h.features(0).shape == (3, len(FEATURES))
    assert list(h.tau) == [0, 0, 6]
    assert h.change_rate()[0] > h.change_rate()[1]


def test_optimal_frequencies_spend_exactly_the_budget():
    rng = np.random.default_rng(0)
    f = optimal_frequencies(rng.uniform(.01, .5, 200), rng.uniform(.2, 3, 200), 20)
    assert f.sum() == pytest.approx(20, rel=1e-3)
    assert f.min() >= 0 and f.max() <= 1


@pytest.mark.parametrize("key", POLICY_KEYS)
def test_every_scheduler_respects_the_budget(models, key):
    ep = Episode(models.policy(key), n=100, seed=1, budget=7)
    for _ in range(30):
        _, idx, _ = ep.step()
        assert len(idx) == 7 and len(set(idx.tolist())) == 7


def test_dqn_beats_uniform_on_unseen_pages(models):
    scores = {}
    for key in ("dqn", "uniform"):
        ep = Episode(models.policy(key), seed=900, budget=32)
        for _ in range(200):
            ep.step()
        scores[key] = ep.metrics()["weighted_freshness"]
    assert scores["dqn"] > scores["uniform"] + 0.02


def test_api(models):
    c = server.app.test_client()
    q = "/api/simulate?budget=32&rival=optimal&seed=4"
    view = c.get(q).get_json()
    assert len(view["dqn"]["cells"]) == server.SHOW
    why = c.get("/api/explain?budget=32&rival=optimal&seed=4&row=0&hour=50").get_json()
    assert why["reason"].startswith("Crawled" if why["crawl"] else "Skipped")
    assert c.get("/api/results").status_code == 200
    for bad in ("budget=abc", "budget=9999", "rival=nope"):
        assert c.get("/api/simulate?" + bad).status_code == 400
    assert c.post("/api/pages", data="x").status_code == 415
    assert c.post("/api/pages", json={"url": "file:///etc/passwd"}).status_code == 400
    assert c.get("/", headers={"Host": "evil.example"}).status_code == 403
    assert c.get("/..%2Frun.py").status_code == 404


def test_arena_runs_every_scheduler_on_the_same_budget(models):
    out = insights.arena(models, budget=20, seed=5, hours=24)
    assert set(out["policies"]) == set(POLICY_KEYS)
    assert sum(out["kind_counts"].values()) == 400
    for p in out["policies"].values():
        assert len(p["series"]) == len(p["stale"]) == 24
        assert all(len(hour) == 400 for hour in p["stale"])
        assert len(p["age"]) == 400 and min(p["age"]) >= 0
        # a page is up to date right after it was crawled
        assert all(hour[i] == "0" for hour, idx in zip(p["stale"], p["crawled"]) for i in idx)
        assert p["metrics"]["crawls"] == 24 * 20
        assert p["series"][-1] == pytest.approx(p["metrics"]["weighted_freshness"])
        assert sum(k["crawl_share"] for k in p["kinds"].values()) == pytest.approx(1)


def test_lab_features_match_a_real_history():
    """A made-up page must be described the way History describes a real one."""
    h = History([0], [insights.LAB_SIZE_KB])
    h.tick(11)  # a new page starts at 1 hour, so this visit comes after 12
    h.observe([0], [True], [0.06])
    h.tick(5)
    real = dict(zip(FEATURES, h.features(insights.LAB_HOUR)[0]))
    every = 1 / h.change_rate()[0]
    row = dict(zip(FEATURES, insights.made_up_pages(5, every, 1, 0)[0]))
    # the lab assumes a long record, so shares over past visits differ from one visit
    for name in set(FEATURES) - {"recent_change_share", "last3_change_share"}:
        assert row[name] == pytest.approx(real[name]), name


def test_what_if_api(models):
    c = server.app.test_client()
    quiet = c.get("/api/whatif?hours_since=1&change_every=300&changed_last=0"
                  "&importance=0.3&price=2").get_json()
    busy = c.get("/api/whatif?hours_since=48&change_every=4&changed_last=1"
                 "&importance=5&price=0.1").get_json()
    assert busy["crawl"] and not quiet["crawl"]
    assert busy["advantage"] > quiet["advantage"]
    assert len(busy["map"]["score"]) == len(insights.MAP_EVERY)
    for bad in ("importance=nan", "price=0", "hours_since=x", "changed_last=2"):
        assert c.get("/api/whatif?" + bad).status_code == 400
    assert c.get("/api/arena?budget=1").status_code == 400
    assert c.get("/api/arena?only=nope").status_code == 400


def tiny_recording(tmp_path):
    """Page a: edited at 1.5 h, undone at 1.8 h, edited again at 3.2 h. Page b: never."""
    path = tmp_path / "tiny.json.gz"
    edits = [[0.5, "x", 1024], [1.5, "y", 2048], [1.8, "x", 1024], [3.2, "z", 2048]]
    pages = [{"wiki": "en", "title": t, "views": 10, "edits": e} for t, e in (("a", edits), ("b", []))]
    with gzip.open(path, "wt") as fh:
        json.dump({"start": "", "hours": 6, "pages": pages}, fh)
    return recorded.load(path)


def test_recorded_web_replays_real_edits(tmp_path):
    web = recorded.RecordedWeb(tiny_recording(tmp_path), start=1)
    web.crawl(np.array([0, 1]))
    assert not web.step().any() and not web.stale.any()  # an undone edit is no change
    web.step()
    assert not web.stale.any()
    assert list(web.step()) == [True, False]
    web.step()
    assert list(web.stale) == [True, False] and web.stale_hours[0] == 2
    found, shift = web.crawl(np.array([0, 1]))
    assert list(found) == [True, False] and shift[0] == pytest.approx(1)
    assert not web.stale.any()


def test_every_scheduler_runs_on_recorded_pages(models, tmp_path):
    data = tiny_recording(tmp_path)
    for key in POLICY_KEYS:
        ep = Episode(models.policy(key), budget=1, warmup=1, web=recorded.RecordedWeb(data))
        for _ in range(4):
            assert len(ep.step()[1]) == 1


def test_numpy_network_matches_pytorch(models):
    pytest.importorskip("torch")
    from crawlsense.store import load_for_training
    states = np.random.default_rng(0).normal(size=(500, 9)).astype(np.float32)
    np.testing.assert_allclose(models.qnet.advantage(states),
                               load_for_training("dqn").advantage(states), atol=1e-5)


def test_shapley_values_match_the_shap_library(models):
    import shap
    _, explainer = server.shared()
    bg = explainer.bg["state"]
    pages = np.random.default_rng(1).permutation(bg)[:3] + 0.1
    for page in pages:
        def f(z):
            return models.qnet.advantage(np.column_stack([z, np.full(len(z), page[-1])]))
        masker = shap.maskers.Independent(bg[:, :-1], max_samples=len(bg))
        theirs = shap.explainers.Exact(f, masker)(page[None, :-1], silent=True).values[0]
        np.testing.assert_allclose(explainer.decision(page)[0], theirs, atol=1e-5)


def test_public_demo_cannot_fetch_or_change_anything(models, monkeypatch):
    monkeypatch.setitem(server.app.config, "PUBLIC", True)
    c = server.app.test_client()
    demo = {"headers": {"Host": "demo.example"}}
    assert c.get("/", **demo).status_code == 200
    assert c.get("/api/mode", **demo).get_json() == {"public": True}
    assert c.get("/api/pages", **demo).status_code == 403
    for path in ("/api/pages", "/api/pages/remove", "/api/pages/check"):
        assert c.post(path, json={"url": "http://127.0.0.1/"}, **demo).status_code == 403


def test_prepared_runs_equal_fresh_ones(models, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WARM", tmp_path)
    monkeypatch.setattr(server, "HOURS", 6)
    server.prepare_budget(12)
    assert server.warm("play", "dqn", 12, 11, 6, 400) == insights.play(models, "dqn", 12, 11, 6, 400)
    for rival in POLICY_KEYS[1:]:
        assert server.warm("run", 12, rival, 11)["view"] == server.run_week(12, rival, 11)["view"]
    assert server.warm("run", 13, "uniform", 11) is None


def test_replay_of_the_sample_recording(models):
    out = replay.evaluate(models, collector.read_csv(DATA / "sample_recording.csv"))
    assert out["pages"] == 24
    assert all(0 < p["weighted_freshness"] <= 1 for p in out["policies"].values())


def test_replay_rejects_bad_rows():
    with pytest.raises(ValueError, match="Row 2"):
        replay.parse([{"timestamp": "yesterday", "url": "u", "hash": "h"}])


class Page(BaseHTTPRequestHandler):
    body = "<html><script>var t=1</script><p>Price 10</p></html>"

    def do_GET(self):
        if self.path == "/robots.txt":
            data = b"User-agent: *\nDisallow: /private\n"
        else:
            data = type(self).body.encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_collector_against_a_local_site(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/page"
    first = collector.fetch(url)
    Page.body = Page.body.replace("var t=1", "var t=2")  # script noise only
    assert collector.fetch(url)["hash"] == first["hash"]
    Page.body = Page.body.replace("Price 10", "Price 12")
    assert collector.fetch(url)["hash"] != first["hash"]
    with pytest.raises(PermissionError):
        collector.fetch(url.replace("/page", "/private"))
    saved, errors = collector.collect(tmp_path / "s.csv", [(url, 2.0)])
    assert len(saved) == 1 and not errors
    assert collector.read_csv(tmp_path / "s.csv")[0]["importance"] == "2.0"
    srv.shutdown()
