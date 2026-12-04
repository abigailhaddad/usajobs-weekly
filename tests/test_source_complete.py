"""The week is read from every month file in the mirror, not the week's month and the two before it.

2026-12-01: re-run then, the week of Nov 23, 2026 read 3,496 postings where the mirror holds 3,514; the 18 missed
sit in older month files because their open date moved later (850368000: usajobs.gov shows "Open 11/23/2026")."""
import io
import json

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


def pages():
    return {
        data.TREE + "?limit=1000": Resp([{"path": "data/2026_10.parquet", "lfs": {"oid": "a" * 64}},
                                         {"path": "data/README.md"}],
                                        '<https://hf.example/next?cursor=x>; rel="next"'),
        "https://hf.example/next?cursor=x": Resp([{"path": "data/2013_09.parquet", "lfs": {"oid": "b" * 64}},
                                                  {"path": "data/2026_11.parquet"}]),
    }


def test_month_files_follows_every_page(monkeypatch):
    p = pages()
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda req, timeout=0: p[req.full_url])
    assert data.month_files() == ["2013_09", "2026_10", "2026_11"]
    p = pages()
    assert data.month_hashes() == {"2013_09": "b" * 64, "2026_10": "a" * 64, "2026_11": None}   # none listed: not trusted


def test_empty_listing_raises(monkeypatch):
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda req, timeout=0: Resp([]))
    with pytest.raises(RuntimeError):
        data.month_files()
