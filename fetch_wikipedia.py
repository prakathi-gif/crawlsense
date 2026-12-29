"""Download real page changes: every edit to 320 Wikipedia articles over 60 days.

    python fetch_wikipedia.py        about 30 minutes; writes data/wikipedia.json.gz
                                     (continues where it stopped if interrupted)

Articles are chosen by rule, not by hand: 40 from each of 8 language editions,
evenly spaced through the most-viewed list of the month BEFORE the recording, so
nothing about the recorded period influences the choice. Importance comes from
the same earlier page views. Only edit times, content fingerprints and sizes are
stored, no text and no editor names.
"""
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

WIKIS = ["en", "de", "fr", "es", "it", "pt", "nl", "pl"]
PER_WIKI = 40
START, DAYS = datetime(2026, 10, 28, tzinfo=timezone.utc), 60
VIEWS_MONTH = "2026/09"
PAUSE = 1.0
OUT = Path(__file__).parent / "data" / "wikipedia.json.gz"


def get(url):
    """One polite request: at most one per PAUSE seconds, and wait when told to."""
    for attempt in range(8):
        time.sleep(PAUSE)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "StudentCrawlerResearch/1.0"})
            with urllib.request.urlopen(req, timeout=30) as res:
                return json.load(res)
        except (urllib.error.URLError, TimeoutError) as err:
            code = getattr(err, "code", 500)
            if attempt == 7 or code in (400, 403, 404):
                raise
            asked = err.headers.get("Retry-After", "") if code == 429 else ""
            time.sleep(max(int(asked) if asked.isdigit() else 0, 5 * (attempt + 1)))


def choose(wiki):
    """Evenly spaced real articles from last month's most-viewed list."""
    top = get("https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
              f"{wiki}.wikipedia/all-access/{VIEWS_MONTH}/all-days")["items"][0]["articles"]
    info = get(f"https://{wiki}.wikipedia.org/w/api.php?action=query&format=json&meta=siteinfo"
               "&siprop=general")["query"]["general"]
    skip = info["mainpage"].replace(" ", "_")
    # a colon marks special, portal and talk pages
    names = [(a["article"], a["views"]) for a in top if ":" not in a["article"] and a["article"] != skip]
    step = len(names) / PER_WIKI
    return [names[int(i * step)] for i in range(PER_WIKI)]


def edits(wiki, title):
    """[(hours since START, fingerprint, bytes)], oldest first."""
    query = {"action": "query", "format": "json", "formatversion": 2, "prop": "revisions",
             "titles": title, "rvprop": "timestamp|sha1|size", "rvlimit": "max", "rvdir": "newer",
             "rvstart": START.isoformat(), "rvend": (START + timedelta(days=DAYS)).isoformat(),
             "maxlag": 5}
    out, more = [], {}
    while True:
        url = f"https://{wiki}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(query | more)
        data = get(url)
        if "error" in data:
            if data["error"].get("code") != "maxlag":
                raise RuntimeError(data["error"])
            time.sleep(5)
            continue
        for r in data["query"]["pages"][0].get("revisions", []):
            t = datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))
            out.append([round((t - START).total_seconds() / 3600, 3), r.get("sha1", "hidden")[:12],
                        r.get("size", 0)])
        more = data.get("continue")
        if not more:
            return out


def main():
    part = OUT.with_name("wikipedia.partial.json")
    pages = json.loads(part.read_text(encoding="utf-8")) if part.exists() else []
    done = {(p["wiki"], p["title"]) for p in pages}
    for wiki in WIKIS:
        if sum(w == wiki for w, _ in done) == PER_WIKI:
            continue
        for title, views in choose(wiki):
            if (wiki, title) in done:
                continue
            pages.append({"wiki": wiki, "title": title, "views": views, "edits": edits(wiki, title)})
            part.write_text(json.dumps(pages), encoding="utf-8")
        print(f"{wiki}: {sum(len(p['edits']) for p in pages if p['wiki'] == wiki)} edits", flush=True)
    with gzip.open(OUT, "wt", encoding="utf-8") as fh:
        json.dump({"source": "Wikimedia page views and MediaWiki revision APIs",
                   "start": START.isoformat(), "hours": DAYS * 24, "pages": pages}, fh)
    part.unlink(missing_ok=True)
    print(f"Saved {len(pages)} pages to {OUT}")


if __name__ == "__main__":
    main()
