"""Write data/sample_recording.csv: SYNTHETIC snapshots for trying the replay screen."""
import csv
from datetime import datetime, timedelta, timezone

from crawlsense.collector import FIELDS
from crawlsense.sim import Web
from crawlsense.store import DATA

web = Web(n=24, seed=7)
version = [0] * web.n
start = datetime(2026, 1, 1, tzinfo=timezone.utc)
DATA.mkdir(exist_ok=True)
with open(DATA / "sample_recording.csv", "w", newline="", encoding="utf-8") as fh:
    out = csv.writer(fh)
    out.writerow(FIELDS)
    for hour in range(14 * 24):
        for i, changed in enumerate(web.step()):
            version[i] += int(changed)
            out.writerow([(start + timedelta(hours=hour)).isoformat(),
                          f"https://site{web.sites[i]}.example/page{i}",
                          f"v{version[i]}", int(web.size_kb[i] * 1024),
                          round(float(web.importance[i]), 2)])
print("Wrote", DATA / "sample_recording.csv")
