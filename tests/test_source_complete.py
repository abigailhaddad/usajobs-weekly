"""The week is read from every month file in the mirror, not the week's month and the two before it.

2026-12-01: re-run then, the week of Nov 23, 2026 read 3,496 postings where the mirror holds 3,514; the 18 missed
sit in older month files because their open date moved later (850368000: usajobs.gov shows "Open 11/23/2026")."""
import datetime as dt
import io
import json

import pandas as pd
import pytest

from usajobs_weekly import data


class Resp(io.BytesIO):
    def __init__(self, body, link=None):
        super().__init__(json.dumps(body).encode())
        self.headers = {"Link": link} if link else {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_month_files_follows_every_page(monkeypatch):
    pages = {
        data.TREE + "?limit=1000": Resp([{"path": "data/2026_10.parquet"}, {"path": "data/README.md"}],
                                         '<https://hf.example/next?cursor=x>; rel="next"'),
        "https://hf.example/next?cursor=x": Resp([{"path": "data/2013_09.parquet"}, {"path": "data/2026_11.parquet"}]),
    }
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda req, timeout=0: pages[req.full_url])
    assert data.month_files() == ["2013_09", "2026_10", "2026_11"]


def test_empty_listing_raises(monkeypatch):
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda req, timeout=0: Resp([]))
    with pytest.raises(RuntimeError):
        data.month_files()


def test_week_and_history_read_every_month_file_in_one_pass(monkeypatch):
    months = ["2023_06", "2026_08", "2026_11", "2026_12"]
    seen = []
    monkeypatch.setattr(data, "month_files", lambda: months)
    monkeypatch.setattr(data, "_PASSES", {})

    def pull(ms, jobs):
        seen.append((ms, sorted(jobs)))
        row = {"usajobsControlNumber": "850368000", "positionOpenDate": "2026-11-23"}
        return {name: pd.DataFrame([{c: None for c in cols} | row]) for name, (cols, _) in jobs.items()}
    monkeypatch.setattr(data, "_pull", pull)
    data.load_week(dt.date(2026, 11, 23))
    data.load_history(dt.date(2026, 11, 23))
    # every month file, and the week and its history share one pass (one download of each file, not two)
    assert seen == [(months, ["history", "week"])]
