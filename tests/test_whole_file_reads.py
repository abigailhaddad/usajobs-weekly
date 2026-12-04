"""The month files come down whole, one at a time, and DuckDB reads local copies, never the /resolve/ URL.

No network: huggingface_hub.hf_hub_download is replaced by a fake that copies a local file and records the call."""
import datetime as dt
import shutil
from pathlib import Path

import duckdb
import huggingface_hub
import pandas as pd
import pytest
from huggingface_hub.errors import EntryNotFoundError

from usajobs_weekly import data


def month_df(cns, opens, extra=None, drop=()):
    n = len(cns)
    df = pd.DataFrame({c: [f"{c}-{i}" for i in range(n)] for c in data.WEEK_COLUMNS})
    df["usajobsControlNumber"] = cns
    df["positionOpenDate"] = [f"{d}T00:00:00" for d in opens]
    df["jobCategories"] = [[{"series": str(i)}] for i in range(n)]
    for c in drop:
        df = df.drop(columns=c)
    return df


@pytest.fixture
def hub(tmp_path, monkeypatch):
    files = {}
    calls = []
    sizes = []
    monkeypatch.setattr(data, "_PASSES", {})

    def fake(repo_id, filename, repo_type=None, local_dir=None, **kw):
        calls.append((repo_id, filename, repo_type))
        if filename not in files:
            raise EntryNotFoundError.__new__(EntryNotFoundError)
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(files[filename], dest)
        # at most one big file on disk at a time
        sizes.append(len(list(Path(local_dir).rglob("*.parquet"))))
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)

    class H:
        pass
    h = H()
    h.files, h.calls, h.sizes, h.tmp = files, calls, sizes, tmp_path

    def add(month, df):
        p = tmp_path / f"src_{month}.parquet"
        df.to_parquet(p, index=False)
        files[f"data/{month}.parquet"] = p
        return p
    h.add = add
    return h


WEEK, END = dt.date(2026, 11, 23), "2026-11-30"


def direct(files, columns, where):
    """What the old code did, over the same files: one DuckDB union read with the filter."""
    fl = ", ".join(f"'{f}'" for f in files)
    return duckdb.connect().execute(
        f"SELECT {', '.join(columns)} FROM read_parquet([{fl}], union_by_name=true) WHERE {where}").df()


def test_pull_matches_a_direct_union_read_and_downloads_each_file_once(hub):
    hub.add("2013_01", month_df(["1", "2"], ["2013-01-05", "2013-01-06"], drop=["hiringSubelementName"]))  # older schema
    hub.add("2026_10", month_df(["3", "4", "5"], ["2026-10-30", "2026-11-23", "2026-11-24"]))
    hub.add("2026_11", month_df(["6", "7"], ["2026-11-25", "2026-12-01"]))
    where = f"left(positionOpenDate, 10) >= '{WEEK}' AND left(positionOpenDate, 10) < '{END}'"
    hist_where = f"left(positionOpenDate, 10) >= '2025-11-23' AND left(positionOpenDate, 10) < '{WEEK}'"
    got = data._pull(["2013_01", "2026_10", "2026_11"], {
        "week": (data.WEEK_COLUMNS, where), "history": (data.HISTORY_COLUMNS, hist_where)})
    files = [hub.files[f"data/{m}.parquet"] for m in ("2013_01", "2026_10", "2026_11")]
    pd.testing.assert_frame_equal(got["week"], direct(files, data.WEEK_COLUMNS, where))
    pd.testing.assert_frame_equal(got["history"], direct(files, data.HISTORY_COLUMNS, hist_where))
    assert sorted(got["week"]["usajobsControlNumber"]) == ["4", "5", "6"]
    assert [c[1] for c in hub.calls] == ["data/2013_01.parquet", "data/2026_10.parquet", "data/2026_11.parquet"]
    assert max(hub.sizes) == 1


def test_a_month_file_that_is_missing_raises(hub):
    hub.add("2026_10", month_df(["3"], ["2026-11-23"]))
    with pytest.raises(EntryNotFoundError):
        data._pull(["2026_10", "2026_11"], {"week": (data.WEEK_COLUMNS, "true")})


def test_load_week_and_history_share_one_download_pass(hub, monkeypatch):
    hub.add("2026_10", month_df(["3", "4"], ["2026-10-30", "2026-11-23"]))
    hub.add("2026_11", month_df(["6", "7"], ["2026-11-25", "2026-12-01"]))
    monkeypatch.setattr(data, "month_files", lambda: ["2026_10", "2026_11"])
    wk = data.load_week(WEEK)
    hist = data.load_history(WEEK)
    assert sorted(wk["usajobsControlNumber"]) == ["4", "6"]
    assert sorted(hist["usajobsControlNumber"]) == ["3"]
    assert len(hub.calls) == 2   # two files, once each, for both
    assert list(hist.columns) == data.HISTORY_COLUMNS


def test_nothing_reads_the_resolve_url_through_duckdb():
    src = Path(data.__file__).read_text()
    assert "httpfs" not in src and "read_parquet(URL" not in src and "read_parquet('{u}" not in src
