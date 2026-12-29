"""Record real pages: fetch, fingerprint the visible text, append to a CSV."""
import csv
import hashlib
import html
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from urllib.parse import urlsplit

AGENT = "CrawlSenseStudentProject/1.0"
FIELDS = ["timestamp", "url", "hash", "size_bytes", "importance"]
MAX_BYTES = 3_000_000


def visible_text(page):
    """Drop scripts, styles, comments and tags so only real edits count."""
    page = re.sub(r"(?is)<(script|style|noscript|template|svg)\b.*?</\1\s*>", " ", page)
    page = re.sub(r"(?s)<!--.*?-->", " ", page)
    page = re.sub(r"(?s)<[^>]+>", " ", page)
    return " ".join(html.unescape(page).split())


_robots = {}


def allowed(url):
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            req = urllib.request.Request(root + "/robots.txt", headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=10) as res:
                rp.parse(res.read(500_000).decode("utf-8", "replace").splitlines())
        except urllib.error.HTTPError as err:
            if err.code in (401, 403) or err.code >= 500:
                return False
            rp.parse([])  # no robots.txt means everything is allowed
        except Exception:
            return False
        _robots[root] = rp
    return _robots[root].can_fetch(AGENT, url)


def fetch(url, importance=1.0):
    if urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("Only http and https addresses can be tracked.")
    if not allowed(url):
        raise PermissionError("robots.txt does not allow fetching this page (or could not be read).")
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=20) as res:
        raw = res.read(MAX_BYTES)
        charset = res.headers.get_content_charset() or "utf-8"
    try:
        page = raw.decode(charset, "replace")
    except LookupError:
        page = raw.decode("utf-8", "replace")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "url": url,
        "hash": hashlib.sha256(visible_text(page).encode()).hexdigest()[:20],
        "size_bytes": len(raw),
        "importance": importance,
    }


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def append(path, rows):
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def collect(path, pages, pause=1.0):
    """Fetch [(url, importance)] one by one, politely. Returns (saved, errors)."""
    saved, errors = [], []
    for i, (url, importance) in enumerate(pages):
        if i:
            time.sleep(pause)
        try:
            row = fetch(url, importance)
            append(path, [row])
            saved.append(row)
        except Exception as err:
            errors.append({"url": url, "error": str(err)})
    return saved, errors
