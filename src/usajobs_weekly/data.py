"""Read USAJobs postings from the Hugging Face mirror (abigailhaddad/usajobs-scraping).

One parquet per month, data/YYYY_MM.parquet: Historical API fields plus the announcement page text.
A posting can sit in an earlier month's file when its open date moved later, so a week is read from
its own month and the two before it, then filtered by positionOpenDate.
"""
from __future__ import annotations

import datetime as dt

import duckdb
import pandas as pd

from .render import TEXT

URL = "https://huggingface.co/datasets/abigailhaddad/usajobs-scraping/resolve/main/data/{}.parquet"

WEEK_COLUMNS = [
    "usajobsControlNumber", "positionTitle", "hiringAgencyName", "hiringDepartmentName", "payScale",
    "minimumGrade", "maximumGrade", "minimumSalary", "maximumSalary", "salaryType", "hiringPaths",
    "jobCategories", "positionOpeningStatus", "positionOpenDate", "positionCloseDate", "positionExpireDate",
    "announcementClosingTypeDescription", "positionLocations", "text",
]


def months_back(day: dt.date, n: int) -> list[str]:
    """YYYY_MM for day's month and the n-1 months before it, oldest first."""
    y, m, out = day.year, day.month, []
    for _ in range(n):
        out.append(f"{y}_{m:02d}")
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return out[::-1]


def _read(urls: list[str], columns: list[str], where: str) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    cols = ", ".join(columns)
    files = ", ".join(f"'{u}'" for u in urls)
    return con.execute(f"SELECT {cols} FROM read_parquet([{files}], union_by_name=true) WHERE {where}").df()


def load_week(week_start: dt.date) -> pd.DataFrame:
    """Postings whose positionOpenDate falls in the 7 days from week_start (a Monday)."""
    end = week_start + dt.timedelta(days=7)
    urls = [URL.format(m) for m in months_back(end - dt.timedelta(days=1), 3)]
    df = _read(urls, WEEK_COLUMNS,
               f"left(positionOpenDate, 10) >= '{week_start}' AND left(positionOpenDate, 10) < '{end}'")
    df = df.drop_duplicates("usajobsControlNumber").reset_index(drop=True)
    # 270 of 43,644 postings (Sep 28 – Nov 22, 2026) have no hiringAgencyName but do have a department
    # (e.g. "Department of the Air Force"); without this they print as "nan".
    blank = df["hiringAgencyName"].isna() | df["hiringAgencyName"].astype(str).str.strip().isin(["", "nan", "None"])
    df.loc[blank, "hiringAgencyName"] = df.loc[blank, "hiringDepartmentName"]
    df["hiringAgencyName"] = df["hiringAgencyName"].fillna(TEXT["agency_not_given"])
    return df


def load_history(week_start: dt.date, days: int = 365) -> pd.DataFrame:
    """Light columns for postings opened in the `days` before week_start (for "rare series")."""
    start = week_start - dt.timedelta(days=days)
    n = (week_start.year - start.year) * 12 + week_start.month - start.month + 3
    urls = [URL.format(m) for m in months_back(week_start, n)]
    df = _read(urls, ["usajobsControlNumber", "positionOpenDate", "jobCategories"],
               f"left(positionOpenDate, 10) >= '{start}' AND left(positionOpenDate, 10) < '{week_start}'")
    return df.drop_duplicates("usajobsControlNumber").reset_index(drop=True)
