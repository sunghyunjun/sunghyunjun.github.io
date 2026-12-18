"""Notify IndexNow (Bing, Yandex, Naver, ...) about recently changed pages.

Reads the built sitemaps in public/ and submits URLs whose lastmod is within
the last few days. Run after deploy; the key file lives in static/.
"""
import datetime as dt
import json
import pathlib
import sys
import urllib.request
import xml.etree.ElementTree as ET

HOST = "sunghyunjun.github.io"
KEY = "83217de77fbe4ee5b98646247962b6da"
DAYS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
NS = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}

cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=DAYS)
urls = []
for sm in sorted(pathlib.Path("public").glob("*/sitemap.xml")):
    for u in ET.parse(sm).getroot().findall("s:url", NS):
        loc = u.findtext("s:loc", namespaces=NS)
        lastmod = u.findtext("s:lastmod", namespaces=NS)
        if not loc or not lastmod:
            continue
        if DAYS == 0 or dt.datetime.fromisoformat(lastmod) >= cutoff:
            urls.append(loc)

urls = sorted(set(urls))
print(f"{len(urls)} URL(s) to submit")
if not urls:
    sys.exit(0)

body = json.dumps({
    "host": HOST,
    "key": KEY,
    "keyLocation": f"https://{HOST}/{KEY}.txt",
    "urlList": urls,
}).encode()
req = urllib.request.Request(
    "https://api.indexnow.org/indexnow",
    data=body,
    headers={"Content-Type": "application/json; charset=utf-8"},
)
with urllib.request.urlopen(req, timeout=30) as r:
    print("IndexNow status", r.status)
