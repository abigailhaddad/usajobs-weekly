"""Read USAJobs postings from the Hugging Face mirror (abigailhaddad/usajobs-scraping).

One parquet per month, data/YYYY_MM.parquet: Historical API fields plus the announcement page text.
A posting sits in one file only, and not always its open month's: when its open date moved later it stays in an
earlier month's file, as far back as 41 months (and a few sit one month later). So every month file is read and the
rows are filtered by positionOpenDate (month_files lists them).
"""
from __future__ import annotations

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
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/data/{{}}.parquet"   # where a month file lives (for links)
TREE = "https://huggingface.co/api/datasets/abigailhaddad/usajobs-scraping/tree/main/data"
MONTH_FILE = re.compile(r"^data/(\d{4}_\d{2})\.parquet$")

WEEK_COLUMNS = [
    "usajobsControlNumber", "positionTitle", "hiringAgencyName", "hiringDepartmentName", "hiringSubelementName", "payScale",
    "minimumGrade", "maximumGrade", "minimumSalary", "maximumSalary", "salaryType", "hiringPaths",
    "jobCategories", "positionOpeningStatus", "positionOpenDate", "positionCloseDate", "positionExpireDate",
    "announcementClosingTypeDescription", "positionLocations", "text",
]


def month_files() -> list[str]:
    """YYYY_MM of every month file in the mirror, oldest first, from the Hub's file listing (every page of it).

    Reading only a week's month and the two before it (until 2026-12-01) missed postings whose open date had moved
    later: re-run on 2026-12-01, the week of Nov 23, 2026 read 3,496 postings where the mirror holds 3,514 (850368000,
    a TSA posting usajobs.gov shows as "Open 11/23/2026", sits in an older month's file). Weeks from Oct 5, 2026 on
    missed 10 to 25 each. A failed or empty listing raises: the week is not read from a guessed list."""
    out, url = [], TREE + "?limit=1000"
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "usajobs-weekly"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out += [m.group(1) for x in json.load(r) if (m := MONTH_FILE.match(x.get("path") or ""))]
            nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = nxt.group(1) if nxt else None
    if not out:
        raise RuntimeError(f"no month files listed at {TREE}")
    return sorted(set(out))


def _pull(months: list[str], jobs: dict) -> dict:
    """{name: DataFrame} for jobs {name: (columns, where)}, each over every month file in `months`.

    Each month file comes down whole in one request, one at a time (about 150 MB each, 11 GB for the mirror, so
    the files are not all held at once): the columns and rows each job wants are copied to a small local file and
    the big file is deleted. Every job reads the same download. DuckDB over the /resolve/ URL sent a request per
    row group and column for each file, twice (week, then history), and every request counts against the
    account's Hugging Face limit of 5,000 resolver requests per 5 minutes, shared by every job on the account.

    Each job's `where` may use only columns the job selects. A column a month file lacks reads as NULL there (as
    read_parquet(..., union_by_name=true) gave) and a file's extract leaves it out; the final read fills it in.
    """
    from huggingface_hub import hf_hub_download

    con = duckdb.connect()
    with tempfile.TemporaryDirectory(prefix="usajobs_weekly_") as tmp:
        tmp = Path(tmp)
        parts = {name: [] for name in jobs}
        for m in months:
            big = Path(hf_hub_download(REPO, f"data/{m}.parquet", repo_type="dataset", local_dir=tmp / "download"))
            have = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{big}')").fetchall()}
            for name, (columns, where) in jobs.items():
                keep = [c for c in columns if c in have]
                absent = ", ".join(f"CAST(NULL AS VARCHAR) AS {c}" for c in columns if c not in have)
                out = tmp / f"{name}_{m}.parquet"
                con.execute(f"COPY (SELECT {', '.join(keep)} FROM (SELECT *{', ' + absent if absent else ''} "
                            f"FROM read_parquet('{big}')) WHERE {where}) TO '{out}' (FORMAT parquet)")
                parts[name].append(out)
            shutil.rmtree(tmp / "download")
        result = {}
        for name, (columns, _) in jobs.items():
            files = ", ".join(f"'{p}'" for p in parts[name])
            result[name] = con.execute(
                f"SELECT {', '.join(columns)} FROM read_parquet([{files}], union_by_name=true)").df()
        return result


HISTORY_COLUMNS = ["usajobsControlNumber", "positionOpenDate", "jobCategories"]
HISTORY_DAYS = 365
_PASSES: dict = {}


def _passes(week_start: dt.date, days: int) -> dict:
    """The week and its history from one pass over the month files (see _pull), kept for the second call."""
    key = (week_start, days)
    if key not in _PASSES:
        end, start = week_start + dt.timedelta(days=7), week_start - dt.timedelta(days=days)
        _PASSES.clear()
        _PASSES[key] = _pull(month_files(), {
            "week": (WEEK_COLUMNS,
                     f"left(positionOpenDate, 10) >= '{week_start}' AND left(positionOpenDate, 10) < '{end}'"),
            "history": (HISTORY_COLUMNS,
                        f"left(positionOpenDate, 10) >= '{start}' AND left(positionOpenDate, 10) < '{week_start}'"),
        })
    return _PASSES[key]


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
    df = _passes(week_start, HISTORY_DAYS)["week"]
    df = df.drop_duplicates("usajobsControlNumber").reset_index(drop=True)
    # 270 of 43,644 postings (Sep 28 – Nov 22, 2026) have no hiringAgencyName but do have a department
    # (e.g. "Department of the Air Force"); without this they print as "nan". A catch-all name is treated the same.
    df["hiringAgencyName"] = agency_names(df).fillna(TEXT["agency_not_given"])
    return df


def load_history(week_start: dt.date, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Light columns for postings opened in the `days` before week_start (for "rare series")."""
    df = _passes(week_start, days)["history"]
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
