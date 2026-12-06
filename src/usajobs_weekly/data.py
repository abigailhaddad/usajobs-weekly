"""Read USAJobs postings from the Hugging Face mirror (abigailhaddad/usajobs-scraping).

The mirror holds one parquet per month, data/YYYY_MM.parquet: Historical API fields plus the announcement page
text. A posting sits in one file only, and not always its open month's: when its open date moved later it stays in
an earlier month's file, as far back as 41 months (and a few sit one month later). So the week has to come from
every month file, filtered by positionOpenDate.

This reads a small extract of them instead of the 155 files (11.5 GB), which the publisher
(abigailhaddad/usajobs_historical, scripts/weekly_extract.py) writes in the same commit as the month files:

  weekly/recent.parquet   WEEK_COLUMNS of every posting opened in the last 28 days, with the announcement text
  weekly/history.parquet  HISTORY_COLUMNS of every posting opened in the last 400 days
  weekly/extract.json     what they were built from, checked below

Both are downloaded whole, one request each. Rows are the month files' own rows, in month-file order. Nothing is
read if the extract is missing, was built from a month file that has since changed or was added, does not reach
back to the dates asked for, or does not hold the rows its sidecar says: the run fails and says why.
"""
from __future__ import annotations

import atexit
import datetime as dt
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

from .render import TEXT

REPO = "abigailhaddad/usajobs-scraping"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data"
MONTH_FILE = re.compile(r"^data/(\d{4}_\d{2})\.parquet$")

# Must equal the publisher's WEEK_COLUMNS / HISTORY_COLUMNS (scripts/weekly_extract.py); tests/test_weekly_extract.py
# checks them against the sidecar the publisher wrote.
WEEK_COLUMNS = [
    "usajobsControlNumber", "positionTitle", "hiringAgencyName", "hiringDepartmentName", "hiringSubelementName", "payScale",
    "minimumGrade", "maximumGrade", "minimumSalary", "maximumSalary", "salaryType", "hiringPaths",
    "jobCategories", "positionOpeningStatus", "positionOpenDate", "positionCloseDate", "positionExpireDate",
    "announcementClosingTypeDescription", "positionLocations", "text",
]
HISTORY_COLUMNS = ["usajobsControlNumber", "positionOpenDate", "jobCategories"]
HISTORY_DAYS = 365
EXTRACT_VERSION = 1
EXTRACT_PARTS = {"recent": "weekly/recent.parquet", "history": "weekly/history.parquet"}
EXTRACT_SIDECAR = "weekly/extract.json"


class ExtractError(RuntimeError):
    """The weekly extract cannot be used; the message says what to fix. The run stops rather than read less."""


def _listing(url: str) -> list[dict]:
    """Every entry of a Hub file listing, following its pages."""
    out = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "usajobs-weekly"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out += json.load(r)
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = nxt.group(1) if nxt else None
    return out


def month_hashes() -> dict[str, str | None]:
    """{YYYY_MM: SHA-256 the Hub lists} of every month file in the mirror, oldest first, from its file listing
    (every page of it). A failed or empty listing raises: the week is not read from a guessed list.

    Reading only a week's month and the two before it (until 2026-12-01) missed postings whose open date had moved
    later: re-run on 2026-12-01, the week of Nov 23, 2026 read 3,496 postings where the mirror holds 3,514 (850368000,
    a TSA posting usajobs.gov shows as "Open 11/23/2026", sits in an older month's file). Weeks from Oct 5, 2026 on
    missed 10 to 25 each."""
    out = {}
    for x in _listing(TREE + "?limit=1000"):
        if m := MONTH_FILE.match(x.get("path") or ""):
            out[m.group(1)] = (x.get("lfs") or {}).get("oid")
    if not out:
        raise RuntimeError(f"no month files listed at {TREE}")
    return dict(sorted(out.items()))


def month_files() -> list[str]:
    """YYYY_MM of every month file in the mirror, oldest first."""
    return list(month_hashes())


_EXTRACT: dict = {}


def _extract() -> dict:
    """Download the extract once per run and check everything about it that does not depend on the week asked
    for: {"paths": {part: local file}, "info": sidecar}. Raises ExtractError."""
    if _EXTRACT:
        return _EXTRACT
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    tmp = Path(tempfile.mkdtemp(prefix="usajobs_weekly_extract_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    try:
        side = hf_hub_download(REPO, EXTRACT_SIDECAR, repo_type="dataset", local_dir=tmp)
    except EntryNotFoundError:
        raise ExtractError(f"{REPO} has no {EXTRACT_SIDECAR}: the publisher has not built the weekly extract "
                           f"(run usajobs_historical's daily-data-update with rebuild_extract)") from None
    info = json.loads(Path(side).read_text())
    if info.get("version") != EXTRACT_VERSION:
        raise ExtractError(f"the weekly extract is version {info.get('version')}, this code reads {EXTRACT_VERSION}")
    # Every month file in the mirror must be the one the extract was built from. A month file the extract does not
    # list was added since; one with another hash was rewritten since (a daily publish rewrites both together, so
    # this only fails when something else changed a month file, or the publisher's extract step was refused).
    built = info.get("month_sha256") or {}
    listed = month_hashes()
    added = sorted(set(listed) - set(built))
    changed = sorted(m for m, sha in listed.items() if m in built and (sha is None or sha != built[m]))
    if added or changed:
        raise ExtractError(
            f"the weekly extract (built {info.get('built_at')}) is older than the month files: "
            + (f"not in it: {', '.join(added)}. " if added else "")
            + (f"rewritten since: {', '.join(changed)}. " if changed else "")
            + "Run the publisher (usajobs_historical daily-data-update) to refresh it.")
    paths = {}
    for part, rel in EXTRACT_PARTS.items():
        meta = (info.get("parts") or {}).get(part)
        if not meta or meta.get("file") != rel:
            raise ExtractError(f"the weekly extract's sidecar does not describe {part}")
        want = {"recent": WEEK_COLUMNS, "history": HISTORY_COLUMNS}[part] + ["sourceMonth"]
        if meta.get("columns") != want:
            raise ExtractError(f"the weekly extract's {part} columns are {meta.get('columns')}, expected {want}")
        path = paths[part] = Path(hf_hub_download(REPO, rel, repo_type="dataset", local_dir=tmp))
        n = duckdb.connect().execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchone()[0]
        if n != meta["rows"]:
            raise ExtractError(f"the weekly extract's {part} file has {n:,} rows, its sidecar says {meta['rows']:,}")
    _EXTRACT.update(paths=paths, info=info)
    return _EXTRACT


def covers_week(week_start: dt.date) -> str | None:
    """None when the extract was built after the week ended (on or after the Monday that follows it), so Sunday's
    postings can be in it. Otherwise a sentence saying it was not: a mirror that stopped updating partway through
    the week (a day at half its usual postings passes thin_days) is caught by this, not by the day counts."""
    as_of = _extract()["info"].get("as_of")
    try:
        built = dt.date.fromisoformat(str(as_of)[:10])
    except ValueError:
        return f"the weekly extract's as_of ({as_of!r}) is not a date, so it cannot be compared with the week"
    need = week_start + dt.timedelta(days=7)
    if built < need:
        return (f"the weekly extract is as of {built}, before the week of {week_start} ended and was collected "
                f"(needs {need} or later)")
    return None


def _read(part: str, columns: list[str], where: str, reaches: dt.date) -> pd.DataFrame:
    """`columns` of the extract's `part` rows matching `where`, in month-file order. `reaches` is the earliest open
    date the query needs: an extract that starts after it would return fewer rows than the month files hold, so
    that raises instead."""
    ex = _extract()
    meta = ex["info"]["parts"][part]
    if reaches.isoformat() < meta["open_date_from"]:
        raise ExtractError(
            f"the weekly extract's {part} file only holds postings opened from {meta['open_date_from']} on "
            f"(the last {meta['days']} days before {ex['info'].get('as_of')}); this run needs them from {reaches}. "
            f"A week that old cannot be built from it.")
    path = ex["paths"][part]
    return duckdb.connect().execute(
        f"SELECT {', '.join(columns)} FROM read_parquet('{path}') WHERE {where}").df()


# USAJobs catch-all names in hiringAgencyName that say nothing about who is hiring (checked 2026-11-30 over Sep 1 -
# Nov 30, 2026: the only agency names that are also department names, plus the one other catch-all found by searching
# for "other", "misc", "various", "unknown"). "Other Agencies and Independent Organizations" (720 postings) sits over
# State, Energy, Education, NASA and others; "Non-DOD And Other Support" (14) over the Air Force.
BUCKET_AGENCIES = {"Other Agencies and Independent Organizations", "Non-DOD And Other Support"}


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | s.astype(str).str.strip().isin(["", "nan", "None"])


def office(v) -> str | None:
    """hiringSubelementName when it reads as a name ("Office of the Chief Information Officer (OCIO)"); None when blank,
    masked, or an all-caps unit code ("AFELM PROG RES OF", "16 AIR FORCE AF")."""
    s = " ".join(str(v or "").split())
    if not s or s in ("nan", "None", "DATA MASKED") or not any(c.islower() for c in s):
        return None
    return s


def agency_names(df: pd.DataFrame) -> pd.Series:
    """hiringAgencyName, except a blank or catch-all one (BUCKET_AGENCIES), which becomes the department and, when it
    has a readable one, the office ("Department of Energy, Office of the Chief Information Officer (OCIO)")."""
    agency = df["hiringAgencyName"]
    swap = _blank(agency) | agency.isin(BUCKET_AGENCIES)
    dept = df["hiringDepartmentName"].where(~_blank(df["hiringDepartmentName"]))
    sub = df["hiringSubelementName"] if "hiringSubelementName" in df else pd.Series(None, index=df.index)
    named = [TEXT["agency_office"].format(department=d, office=o) if isinstance(d, str) and (o := office(s)) and o != d
             else d for d, s in zip(dept, sub)]
    out = agency.where(~swap, pd.Series(named, index=df.index, dtype=object))
    # a catch-all with no department keeps its name rather than going blank
    return out.where(out.notna() | ~agency.isin(BUCKET_AGENCIES), agency)


def load_week(week_start: dt.date) -> pd.DataFrame:
    """Postings whose positionOpenDate falls in the 7 days from week_start (a Monday)."""
    end = week_start + dt.timedelta(days=7)
    df = _read("recent", WEEK_COLUMNS,
               f"left(positionOpenDate, 10) >= '{week_start}' AND left(positionOpenDate, 10) < '{end}'", week_start)
    df = df.drop_duplicates("usajobsControlNumber").reset_index(drop=True)
    # 270 of 43,644 postings (Sep 28 – Nov 22, 2026) have no hiringAgencyName but do have a department
    # (e.g. "Department of the Air Force"); without this they print as "nan". A catch-all name is treated the same.
    df["hiringAgencyName"] = agency_names(df).fillna(TEXT["agency_not_given"])
    return df


def load_history(week_start: dt.date, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Light columns for postings opened in the `days` before week_start (for "rare series")."""
    start = week_start - dt.timedelta(days=days)
    df = _read("history", HISTORY_COLUMNS,
               f"left(positionOpenDate, 10) >= '{start}' AND left(positionOpenDate, 10) < '{week_start}'", start)
    return df.drop_duplicates("usajobsControlNumber").reset_index(drop=True)


# ── Is the week's data complete? ──────────────────────────────────────────
# A weekday the mirror only half-collected would go out as a normal week. Replayed on the 49 weeks Dec 15, 2025 –
# Nov 16, 2026 (checked 2026-11-29): once federal holidays and the Friday after Thanksgiving (Nov 28, 2025: 248
# postings, against about 730 that week) are skipped, the lowest weekday was 0.561 of its trailing median (Fri
# Jan 2, 2026: 397 postings, median 707.5). Holidays run near zero (Veterans Day, Nov 11, 2026: 122 postings,
# against about 1,100). The only weekdays THIN would have held were Dec 24 and 26, 2025 (42 and 16 postings),
# when Executive Order 14371 closed agencies; a closure like that holds the send for a person to release.
THIN = 0.4          # a checked weekday under this share of the trailing median holds the send
TRAILING = 20       # checked weekdays before the week in that median


def _nth(year: int, month: int, weekday: int, n: int) -> dt.date:
    """The nth (1-based; -1 = last) given weekday (Mon=0) of a month."""
    if n > 0:
        d = dt.date(year, month, 1)
        return d + dt.timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
    d = dt.date(year + month // 12, month % 12 + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def federal_holidays(year: int) -> set[dt.date]:
    """5 U.S.C. 6103 holidays as observed (Saturday -> Friday, Sunday -> Monday). Inauguration Day is left out."""
    fixed = [dt.date(year, 1, 1), dt.date(year, 6, 19), dt.date(year, 7, 4), dt.date(year, 11, 11),
             dt.date(year, 12, 25)]
    out = {d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d
           for d in fixed}
    out |= {_nth(year, 1, 0, 3), _nth(year, 2, 0, 3), _nth(year, 5, 0, -1), _nth(year, 9, 0, 1),
            _nth(year, 10, 0, 2), _nth(year, 11, 3, 4)}
    # Jan 1 of next year observed on Fri Dec 31 of this one
    if dt.date(year + 1, 1, 1).weekday() == 5:
        out.add(dt.date(year, 12, 31))
    return out


def checked_day(d: dt.date) -> bool:
    """A weekday that isn't a federal holiday or the Friday after Thanksgiving."""
    return d.weekday() < 5 and d not in federal_holidays(d.year) and d != _nth(d.year, 11, 3, 4) + dt.timedelta(days=1)


def thin_days(wk: pd.DataFrame, history: pd.DataFrame, week_start: dt.date, frac: float = THIN,
              n: int = TRAILING) -> list[dict]:
    """Checked weekdays of the week with fewer than frac x the median postings of the n checked weekdays before it
    (from history, by positionOpenDate). Empty when the week looks complete or there is too little history."""
    def per_day(df):
        return pd.to_datetime(df["positionOpenDate"].astype(str).str[:10], errors="coerce").dt.date.value_counts()
    past, now = per_day(history), per_day(wk)
    days = [week_start - dt.timedelta(days=i) for i in range(1, 400)]
    prior = [int(past.get(d, 0)) for d in days if checked_day(d) and d >= min(past.index, default=week_start)][:n]
    if len(prior) < n // 2:
        return []
    med = float(pd.Series(prior).median())
    out = []
    for d in (week_start + dt.timedelta(days=i) for i in range(7)):
        k = int(now.get(d, 0))
        if checked_day(d) and k < frac * med:
            out.append({"day": d.isoformat(), "weekday": f"{d:%A}", "postings": k, "trailing_median": med})
    return out
