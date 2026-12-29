# CrawlSense

A crawler scheduler that learns when to revisit pages (Double DQN), predicts
whether a page has changed (gradient boosting) and explains each decision (SHAP).

**Live demo: https://crawlsense.onrender.com** (free hosting: the first visit
after a quiet spell can take a minute to load)

![The Overview screen: the DQN and uniform revisiting side by side](docs/overview.png)

- **Simulator:** about 30% fewer crawls than uniform revisiting, with important
  pages just as fresh.
- **Real Wikipedia edits:** about 36% fewer crawls than uniform revisiting, and
  about 15% less data. No clear difference from the optimal-rate method.

Both compare freshness weighted by page importance. The results sections below
give the full tables and the limits.

## Run it

You need Python 3.10 to 3.13. In this folder:

    python -m venv venv
    venv\Scripts\activate            # Windows
    source venv/bin/activate         # macOS / Linux
    pip install -r requirements.txt
    python run.py

The dashboard opens at http://127.0.0.1:8000. Trained models are included, so no
training is needed. On Linux, `pip` downloads the large GPU build of PyTorch by
default; a GPU is not needed.

To only look at the dashboard, `pip install -r requirements-run.txt` is enough
and skips PyTorch, which is needed for training and for all the tests.

If Windows says "An Application Control policy has blocked this file" for torch,
use `requirements-run.txt`, or try an older one: `pip install torch==2.14.0`.

| Screen | What you can do |
|---|---|
| Present (button) | Walks through a seven-step demo of the screens below; arrow keys work too |
| Overview | A living web of all 400 pages, drifting outwards as their copies age, under the DQN and uniform revisiting; headline figures, crawls saved, and a planner: pick a freshness, see the budget each scheduler needs |
| Arena | Race all six schedulers on identical pages; see who handles steady, bursty and periodic pages |
| Decision lab | Describe a page, see if the DQN would crawl it and why, and view the policy as a map |
| Training | Reward, loss and exploration over the 50 training episodes |
| Live crawl | Set the budget, compare the DQN with a baseline, press Play, click any hour to see why |
| Results | Freshness curves, bandwidth saved, ablations, predictor scores, SHAP checks |
| Real test | How every scheduler did on real Wikipedia edits, with uncertainty ranges |
| My pages | Track real addresses, see which to fetch next, replay a recording |
| How it works | Short explanation and limits |

## Put it online

The `Dockerfile` runs the dashboard on port 7860 in public mode, where tracking
websites is switched off so that visitors cannot make the server fetch pages.

    docker build -t crawlsense .
    docker run -p 7860:7860 crawlsense      # then open http://127.0.0.1:7860

On [Render](https://render.com), choose New > Blueprint and pick this repository:
`render.yaml` holds the settings. The live demo above runs this way. The free
plan sleeps when unused, so open the site a few minutes before showing it.

The build works out every slider position on the Arena and Live crawl screens
beforehand, so they load quickly on a slow server. New sets of pages are still
simulated on request, which can take about a minute there. The same step works
on your own computer:

    python -m crawlsense.server      # optional; run it again after retraining

## Results (simulator)

Five unseen sets of 400 pages, 500 hours each. At 32 crawls per hour:

| Scheduler | Fresh, weighted | Fresh, every page equal |
|---|---|---|
| DQN | 85.3% | 77.3% |
| DQN without predictor | 84.9% | 76.4% |
| Optimal rate (Azar et al.) | 84.4% | 75.3% |
| Uniform | 79.4% | 79.1% |
| Predictor only | 78.7% | 59.0% |
| Proportional | 77.1% | 77.0% |

Crawls saved by the DQN at equal weighted freshness, averaged over five budgets:
about 30% against uniform, 41% against proportional, 3% against optimal-rate
and 3% against the DQN without the predictor.

**How to read this honestly**

- The large saving is against the simple strategies. Against the optimal-rate
  method of Azar et al. the gain is small.
- The change predictor adds little to the DQN, because the DQN already sees most
  of the same signals. This weakens gap G3 in the literature review; report it.
- When every page counts equally, the DQN needs about 13% *more* crawls than
  uniform revisiting: it is trained to favour important pages.
- Everything above is simulated. The next section uses real pages.
- Explanation check: replacing the two top-ranked inputs flips 29% of decisions,
  against 19% for the two lowest. The ranking is informative but not sharp.

## Results (real pages)

320 Wikipedia articles in 8 languages, 3,538 real edits over 60 days, replayed
hour by hour. Articles were picked by a fixed rule from an earlier month's
most-viewed lists. The test covers the last 23 days. At 8 crawls per hour:

| Scheduler | Fresh, weighted | Fresh, every page equal |
|---|---|---|
| DQN, trained in the simulator only | 94.2% | 94.9% |
| DQN, adapted on days 1-30 | 94.2% | 93.8% |
| Optimal rate (Azar et al.) | 93.9% | 94.4% |
| Predictor only | 93.0% | 92.0% |
| Proportional | 92.7% | 94.6% |
| Uniform | 90.8% | 93.9% |

- The DQN needed about 36% fewer crawls than uniform revisiting for the same
  weighted freshness, although it had never seen a real page.
- Counted in data downloaded, the saving is about 15%, because the DQN fetches
  larger pages more often. Sizes are those of the article source text.
- Against the optimal-rate method there is no clear difference (+0.3 points,
  95% range -0.2 to +0.7), and the DQN needed about 1% more crawls.
- Adapting the DQN to real pages did not clearly help.
- Always guessing "no change" is right 88.8% of the time. The simulator-trained
  predictor scores 83.1%, the one trained on real pages 89.9%.
- The gain over uniform comes mostly from the busy English edition; in Dutch,
  Polish and Portuguese, uniform was slightly fresher than the DQN.
- Wikipedia is one kind of website. News or shop pages may behave differently.

Repeat it with `python evaluate_real.py` (about 2 minutes; the data is included).
`python fetch_wikipedia.py` downloads the data again (about 30 minutes).

## Where this differs from the literature review

| Document | Built | Why |
|---|---|---|
| State includes the fraction of budget remaining | State includes the current price of one crawl | One network then works at any budget, and each page can be trained on its own |
| Reward: bonus for finding a change, extra penalty for wasted crawls | The same two effects, as a discount or surcharge on the crawl price | Keeps them in proportion to the budget |
| SHAP on Q-values | SHAP on Q(crawl) - Q(skip) | That difference is what decides the action |
| Predictor trained on historical snapshots | Trained on simulated visit histories; a second version is trained on real ones | Shows whether the simulator is good enough |
| Test on real recorded snapshots | Tested on recorded Wikipedia edits; a collector for other sites is included | Edit histories give exact change times without weeks of crawling |
| Ablation without the explanation module | Not run | Explanations do not change any decision, so results are identical |

"Related pages" means pages on the same site. Content signals are page size and
how much it shifted at the last change.

## Collect real data

Add pages on the My pages screen, or list them in `data/urls.txt`. Then:

    python collect.py --every 60     # fetch all of them hourly: use for evaluation
    python collect.py --smart 3      # fetch only the 3 the DQN ranks highest

Leave the first one running for several days, then upload `data/snapshots.csv`
under "Test on a recording". Use pages you are allowed to fetch; the collector
obeys robots.txt. A page whose visible text includes a clock or a visitor
counter will look changed on every fetch.

## Retrain and test

    python train.py          # about 5 minutes; rewrites models/ and results/
    python -m pytest         # 23 tests

## Files

    crawlsense/sim.py         simulated pages: steady, bursty, periodic
    crawlsense/history.py     observations and features (yes/no change only)
    crawlsense/predictor.py   component A
    crawlsense/state.py       network input, and running a trained network
    crawlsense/dqn.py         network and replay memory
    crawlsense/trainer.py     Double DQN training
    crawlsense/policies.py    DQN and baseline schedulers
    crawlsense/explain.py     component C
    crawlsense/evaluate.py    metrics, ablations, bandwidth saved
    crawlsense/insights.py    arena and decision lab
    crawlsense/recorded.py    real page changes, replayed
    crawlsense/collector.py   real page snapshots
    crawlsense/replay.py      recommendations and replay on snapshots
    crawlsense/server.py      web server
    web/                      dashboard (no internet needed)
    Dockerfile, render.yaml   hosting

`data/sample_recording.csv` is synthetic.
