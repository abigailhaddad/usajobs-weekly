"""Check every posting in an email against the live usajobs.gov page before it is saved as a draft or sent.

The data is collected when a posting opens; by the time the email goes out an agency may have cancelled
it, taken it down, renamed it, or edited the text (one Secret Service posting dropped its Schedule
Policy/Career sentence two days after it opened). So before any Buttondown write:

- gone (404): removed from the email
- canceled ("Job canceled" on the page): removed from the email
- title changed: kept, under the live title
- fetch failed: kept, but if more than MAX_FAILED of the email's postings can't be checked, the email is
  not sent (run.py saves a draft instead and says why)
- not an announcement page: any other page that comes back 200 (a maintenance page, a bot challenge) counts as
  fetch failed, and its og:title is never used as the posting's title

How the live page shows each state was checked on 2026-11-27 against postings with each Historical API
status: a bad ID returns 404 ("USAJOBS - Not Found"); a canceled posting shows "Job canceled"; the title
is in og:title. A real announcement page (checked 2026-11-29 on open, closed, canceled and edited postings) has
<title>USAJOBS - Job Announcement</title> and its own control number under "Control number"; the 404 page has
neither.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import html
import re
import time
import urllib.error
import urllib.request

MAX_FAILED = 0.10
URL = "https://www.usajobs.gov/job/{}"
OG_TITLE = re.compile(r'<meta[^>]+property="og:title"[^>]+content="([^"]*)"', re.I)
OG_TITLE_ALT = re.compile(r'og:title"\s+content="([^"]*)"', re.I)


ANNOUNCEMENT_TITLE = re.compile(r"<title>\s*USAJOBS - Job Announcement\s*</title>", re.I)


def is_announcement(page: str, cn) -> bool:
    """The page is this posting's announcement: the announcement <title> and this control number in the
    "Control number" field."""
    cn_field = re.compile(r"Control number\s*</dt>\s*<dd>\s*" + re.escape(str(cn)) + r"\s*</dd>", re.I)
    return bool(ANNOUNCEMENT_TITLE.search(page or "")) and bool(cn_field.search(page or ""))


def _norm_title(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", html.unescape(str(s or "")).lower()).strip()


def fetch(cn: str, tries: int = 3) -> tuple[int | None, str]:
    """(HTTP status, page) — status None when the page couldn't be fetched at all."""
    req = urllib.request.Request(URL.format(cn), headers={"User-Agent": "Mozilla/5.0"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, ""
            if i == tries - 1:
                return None, ""
        except Exception:
            if i == tries - 1:
                return None, ""
        time.sleep(2 * (i + 1))
    return None, ""


def classify(status: int | None, page: str, expected_title: str, cn=None) -> dict:
    if status is None:
        return {"state": "fetch_failed", "live_title": None}
    if status == 404 or "<title>USAJOBS - Not Found" in page:
        return {"state": "gone", "live_title": None}
    if not is_announcement(page, cn):     # unverified: never "ok", and its og:title is not this posting's title
        return {"state": "fetch_failed", "live_title": None, "reason": "not an announcement page"}
    m = OG_TITLE.search(page) or OG_TITLE_ALT.search(page)
    live_title = html.unescape(m.group(1)).strip() if m else None
    if re.search(r"\bJob cancell?ed\b", page):
        return {"state": "canceled", "live_title": live_title}
    if live_title and _norm_title(live_title) != _norm_title(expected_title):
        return {"state": "title_changed", "live_title": live_title}
    return {"state": "ok", "live_title": live_title}


def check_all(postings: list[tuple[str, str]], workers: int = 6) -> dict[str, dict]:
    """{control number: {"state", "live_title"}} for [(control number, title we have)]."""
    def one(p):
        cn, title = p
        return cn, classify(*fetch(cn), title, cn)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(one, postings))


def summary(results: dict[str, dict]) -> dict:
    states = [r["state"] for r in results.values()]
    n = len(states)
    failed = states.count("fetch_failed")
    return {"checked_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "postings": n,
            **{s: states.count(s) for s in ("ok", "title_changed", "canceled", "gone", "fetch_failed")},
            "safe_to_send": n == 0 or failed / n <= MAX_FAILED}
