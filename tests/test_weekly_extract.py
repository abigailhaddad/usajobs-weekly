"""The week and its history come from the publisher's small extract, and only from one that is whole and current.

The extract (abigailhaddad/usajobs_historical scripts/weekly_extract.py) is what the 155 month files, 11.5 GB, were
read for: this week's rows with their text, and the year of open dates before it. These tests build one the way the
publisher does, from small month files, and check that reading it gives what reading the month files gave."""
import datetime as dt
import json
import shutil

import duckdb
import pandas as pd
import pytest

from usajobs_weekly import data

WEEK = dt.date(2026, 11, 23)


def month_file(tmp_path, name, rows):
    """A month file: every WEEK_COLUMN, plus announcementNumber the extract leaves out. rows: (cn, open, title, text)."""
    values = ", ".join(
        f"('{cn}', '{title}', 'Agency {cn}', 'Dept', NULL, 'GS', '07', '13', 60000.0, 90000.5, 'PA', 'Public', "
        f"'[2210]', 'Open', '{od}', '2026-12-31', NULL, 'Open until', 'Here', '{text}', 'ANN-{cn}')"
        for cn, od, title, text in rows)
    path = tmp_path / f"{name}.parquet"
    duckdb.connect().execute(f"""COPY (SELECT * FROM (VALUES {values}) t({', '.join(data.WEEK_COLUMNS)},
        announcementNumber)) TO '{path}' (FORMAT parquet)""")
    return path


MONTHS = {   # month -> rows. 850368000 sits in an older month file with an open date that moved into the week.
    "2025_10": [("1", "2025-10-01", "too old", "t"), ("2", "2025-11-23", "history edge, a year before", "t")],
    "2025_11": [("850368000", "2026-11-23", "moved", "moved text")],
    "2026_05": [("3", "2026-05-04", "history", "t"), ("dup", "2026-11-24", "first copy", "FIRST")],
    "2026_11": [("4", "2026-11-22", "Sunday before", "t"), ("5", "2026-11-23", "Monday", "mon text"),
                ("dup", "2026-11-24", "second copy", "SECOND"), ("6", "2026-11-30", "next Monday", "t")],
}


def publish(tmp_path, monkeypatch, months=None, as_of=dt.date(2026, 12, 4), recent_days=28, history_days=400,
            listing=None, sidecar_edit=None):
    """Write what the publisher writes into a fake dataset, and point data at it. Returns the month file paths."""
    months = months or MONTHS
    files = {m: month_file(tmp_path, m, rows) for m, rows in months.items()}
    ds = tmp_path / "dataset"
    (ds / "weekly").mkdir(parents=True)
    con = duckdb.connect()
    info = {"version": 1, "built_at": "2026-12-04T12:00:00+00:00", "as_of": as_of.isoformat(),
            "months": sorted(months), "month_sha256": {m: f"sha-{m}" for m in months}, "parts": {}}
    for part, (cols, days) in {"recent": (data.WEEK_COLUMNS, recent_days), "history": (data.HISTORY_COLUMNS, history_days)}.items():
        cut = (as_of - dt.timedelta(days=days)).isoformat()
        pieces = [f"SELECT {', '.join(cols)}, '{m}' AS sourceMonth FROM read_parquet('{f}') WHERE left(positionOpenDate, 10) >= '{cut}'"
                  for m, f in sorted(files.items())]
        rel = data.EXTRACT_PARTS[part]
        con.execute(f"COPY ({' UNION ALL '.join(pieces)}) TO '{ds / rel}' (FORMAT parquet)")
        n = con.execute(f"SELECT count(*) FROM read_parquet('{ds / rel}')").fetchone()[0]
        info["parts"][part] = {"file": rel, "columns": cols + ["sourceMonth"], "days": days, "open_date_from": cut, "rows": n}
    if sidecar_edit:
        sidecar_edit(info)
    (ds / data.EXTRACT_SIDECAR).write_text(json.dumps(info))
    downloads = []

    def fake_download(repo, filename, repo_type=None, local_dir=None, **kw):
        downloads.append(filename)
        src = ds / filename
        if not src.exists():
            from huggingface_hub.errors import EntryNotFoundError
            raise EntryNotFoundError(filename)
        dest = shutil.copy(src, __import__("pathlib").Path(local_dir) / filename.split("/")[-1])
        return dest

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(data, "month_hashes", lambda: listing or {m: f"sha-{m}" for m in sorted(months)})
    data._EXTRACT.clear()
    return files, downloads


@pytest.fixture(autouse=True)
def fresh():
    data._EXTRACT.clear()
    yield
    data._EXTRACT.clear()


def reference(files, columns, where):
    """What reading the month files directly gave (the code this replaced, over local files)."""
    paths = ", ".join(f"'{files[m]}'" for m in sorted(files))
    return duckdb.connect().execute(
        f"SELECT {', '.join(columns)} FROM read_parquet([{paths}], union_by_name=true) WHERE {where}").df()


def test_the_week_and_its_history_equal_what_the_month_files_gave(tmp_path, monkeypatch):
    files, _ = publish(tmp_path, monkeypatch)
    end = WEEK + dt.timedelta(days=7)
    want_week = reference(files, data.WEEK_COLUMNS, f"left(positionOpenDate, 10) >= '{WEEK}' AND left(positionOpenDate, 10) < '{end}'")
    start = WEEK - dt.timedelta(days=365)
    want_hist = reference(files, data.HISTORY_COLUMNS, f"left(positionOpenDate, 10) >= '{start}' AND left(positionOpenDate, 10) < '{WEEK}'")
    got_week = data._read("recent", data.WEEK_COLUMNS, f"left(positionOpenDate, 10) >= '{WEEK}' AND left(positionOpenDate, 10) < '{end}'", WEEK)
    got_hist = data.load_history(WEEK)
    pd.testing.assert_frame_equal(got_week, want_week)                       # same rows, order and dtypes
    pd.testing.assert_frame_equal(got_hist, want_hist.drop_duplicates("usajobsControlNumber").reset_index(drop=True))
    assert got_week["usajobsControlNumber"].tolist() == ["850368000", "dup", "5", "dup"]


def test_load_week_keeps_the_first_copy_of_a_posting_in_two_month_files(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch)
    wk = data.load_week(WEEK)
    assert wk["usajobsControlNumber"].tolist() == ["850368000", "dup", "5"]
    assert wk.loc[wk["usajobsControlNumber"] == "dup", "text"].item() == "FIRST"       # the older month file's row
    assert "sourceMonth" not in wk.columns and "announcementNumber" not in wk.columns
    assert list(wk.columns) == data.WEEK_COLUMNS


def test_history_is_the_365_days_before_the_week_and_not_the_week(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch)
    hist = data.load_history(WEEK)
    assert list(hist.columns) == data.HISTORY_COLUMNS
    assert hist["usajobsControlNumber"].tolist() == ["2", "3", "4"]         # 2025-11-23 (365 days back) is in; Oct 1 is not


def test_week_and_history_are_two_whole_downloads_and_a_sidecar_however_often_they_are_read(tmp_path, monkeypatch):
    _, downloads = publish(tmp_path, monkeypatch)
    data.load_week(WEEK), data.load_history(WEEK), data.load_week(WEEK), data.load_history(WEEK, 30)
    assert sorted(downloads) == sorted([data.EXTRACT_SIDECAR, *data.EXTRACT_PARTS.values()])


def test_no_extract_on_the_dataset_fails_and_says_to_build_it(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch)
    (tmp_path / "dataset" / data.EXTRACT_SIDECAR).unlink()
    with pytest.raises(data.ExtractError, match="has not built the weekly extract"):
        data.load_week(WEEK)


def test_a_month_file_added_since_the_extract_was_built_fails(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, listing={**{m: f"sha-{m}" for m in MONTHS}, "2026_12": "new"})
    with pytest.raises(data.ExtractError, match=r"older than the month files.*not in it: 2026_12"):
        data.load_week(WEEK)


def test_a_month_file_rewritten_since_the_extract_was_built_fails(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, listing={**{m: f"sha-{m}" for m in MONTHS}, "2026_05": "rewritten"})
    with pytest.raises(data.ExtractError, match=r"rewritten since: 2026_05"):
        data.load_history(WEEK)


def test_a_month_file_with_no_listed_hash_cannot_be_trusted(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, listing={**{m: f"sha-{m}" for m in MONTHS}, "2026_11": None})
    with pytest.raises(data.ExtractError, match="rewritten since: 2026_11"):
        data.load_week(WEEK)


def test_a_week_older_than_the_texts_window_fails_instead_of_reading_less(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, as_of=dt.date(2026, 12, 25))          # text from 2026-11-27: the week of Nov 23 is gone
    with pytest.raises(data.ExtractError, match="2026-11-27.*needs them from 2026-11-23"):
        data.load_week(WEEK)


def test_history_that_reaches_back_further_than_the_extract_fails(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch)
    with pytest.raises(data.ExtractError, match="history file only holds postings opened from 2025-10-30"):
        data.load_history(WEEK, days=500)


def test_a_file_with_fewer_rows_than_its_sidecar_says_fails(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, sidecar_edit=lambda info: info["parts"]["recent"].update(rows=99))
    with pytest.raises(data.ExtractError, match="has 3 rows|rows, its sidecar says 99"):
        data.load_week(WEEK)


def test_other_columns_than_this_code_reads_fail(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, sidecar_edit=lambda info: info["parts"]["history"].update(columns=["usajobsControlNumber"]))
    with pytest.raises(data.ExtractError, match="history columns"):
        data.load_history(WEEK)


def test_another_version_fails(tmp_path, monkeypatch):
    publish(tmp_path, monkeypatch, sidecar_edit=lambda info: info.update(version=2))
    with pytest.raises(data.ExtractError, match="version 2"):
        data.load_week(WEEK)


def test_covers_week_needs_an_extract_built_after_the_week_ended(tmp_path, monkeypatch):
    # WEEK is a Monday; the extract must be as of the following Monday or later (Sunday's postings are in by then)
    for i, (days, covered) in enumerate([(7, True), (6, False), (3, False)]):   # 6: built on the Sunday itself
        data._EXTRACT.clear()
        (tmp_path / str(i)).mkdir()
        publish(tmp_path / str(i), monkeypatch, as_of=WEEK + dt.timedelta(days=days))
        assert (data.covers_week(WEEK) is None) == covered
        assert covered or "before the week of" in data.covers_week(WEEK)


def test_covers_week_with_an_unreadable_as_of_is_a_problem(tmp_path, monkeypatch):
    def bad(info):
        info["as_of"] = "yesterday"
    publish(tmp_path, monkeypatch, sidecar_edit=bad)
    assert "not a date" in data.covers_week(WEEK)
