"""Record snapshots of the pages listed in data/urls.txt.

    python collect.py                 fetch every page once
    python collect.py --every 60      repeat every 60 minutes (Ctrl+C to stop)
    python collect.py --smart 3       fetch only the 3 pages the DQN ranks highest

data/urls.txt: one page per line, optionally followed by a space and an
importance from 0.1 to 10 (default 1).
"""
import argparse
import time

from crawlsense import collector
from crawlsense.store import DATA

SNAPSHOTS = DATA / "snapshots.csv"


def url_list():
    path = DATA / "urls.txt"
    if not path.exists():
        raise SystemExit(f"Create {path} with one URL per line.")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and not parts[0].startswith("#"):
            out.append((parts[0], float(parts[1]) if len(parts) > 1 else 1.0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--every", type=float, help="minutes between rounds")
    ap.add_argument("--smart", type=int, help="fetch only this many pages, chosen by the DQN")
    args = ap.parse_args()
    if args.smart:
        from crawlsense import explain, replay
        from crawlsense.server import shared
        models, explainer = shared()
    while True:
        pages = url_list()
        if args.smart:
            rows = collector.read_csv(SNAPSHOTS)
            known = {r["url"] for r in rows}
            due = [p for p in pages if p[0] not in known]
            tracked = {u for u, _ in pages}
            rows = [r for r in rows if r["url"] in tracked]
            ranked = replay.recommend(models, rows, args.smart, explainer)
            weight = dict(pages)
            due += [(r["url"], weight[r["url"]]) for r in ranked if r["crawl"]]
            pages = due[: args.smart]
        saved, errors = collector.collect(SNAPSHOTS, pages)
        print(f"Saved {len(saved)} snapshot(s) to {SNAPSHOTS}")
        for e in errors:
            print(f"  failed: {e['url']}: {e['error']}")
        if not args.every:
            break
        time.sleep(args.every * 60)


if __name__ == "__main__":
    main()
