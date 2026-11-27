"""Worst job titles: dedupe, and every shown pick backed by checks."""
import pandas as pd

from usajobs_weekly import llm, run, titles


def week():
    return pd.DataFrame({
        "usajobsControlNumber": ["1", "2", "3", "4"],
        "positionTitle": ["SUPV IT SPECIALIST (PLCYPLN)", "Supv IT  Specialist (PLCYPLN)", "Nurse", "Interdisciplinary"],
        "hiringAgencyName": ["DISA"] * 4, "hiringDepartmentName": ["DoD"] * 4,
        "payScale": ["GS"] * 4, "minimumGrade": ["15"] * 4, "maximumGrade": ["15"] * 4,
        "positionOpeningStatus": ["Job closed", "Job closed", "Job closed", "Job canceled"],
        "text": ["Summary x Duties Help Leads policy and planning for enterprise IT security across the agency. Requirements Help x"] * 4,
    })


def test_distinct_titles_dedupes_and_skips_cancelled():
    d = titles.distinct_titles(week())
    assert d["_k"].tolist() == ["nurse", "supv it specialist (plcypln)"]
    assert d.set_index("_k").loc["supv it specialist (plcypln)", "copies"] == 2


def test_titles_topic_keeps_only_checked_picks(monkeypatch):
    calls = iter([llm.BadTitles(titles=[llm.BadTitle(n=1, kind="internal code"), llm.BadTitle(n=99, kind="jargon")])])
    def fake_parse(model, system, user, **k):
        if model is llm.BadTitles:
            return next(calls)
        return llm.PlainTitle(plain="IT security policy chief", quote="Leads policy and planning for enterprise IT security")
    monkeypatch.setattr(llm, "_parse", fake_parse)
    monkeypatch.setattr(run.verify, "check_all", lambda ps: {cn: {"state": "ok", "live_title": t} for cn, t in ps})
    e = run.build("titles", run.dt.date(2026, 11, 16), week(), None, use_llm=True)
    assert e["count"] == 1
    assert "In plain words: IT security policy chief" in e["body"] and "(internal code)" in e["body"]
    assert "Written with Claude" in e["body"]


def test_plain_title_needs_a_real_quote(monkeypatch):
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.PlainTitle(plain="Boss", quote="not in the duties at all here"))
    assert llm.plain_title("X", "Leads policy and planning.") is None
