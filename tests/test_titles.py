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
    # titles is a section of the oddities email; the other two sections are empty here
    monkeypatch.setattr(run, "weird_part", lambda wk, h, use_llm: run.Part([(3, None, [])], head="W"))
    monkeypatch.setattr(run, "edits_part", lambda wk, use_llm: run.Part([(3, "E", [])], head="E"))
    e = run.build("usajobs-oddities", run.dt.date(2026, 11, 16), week(), None, use_llm=True)
    assert e["count"] == 1 and e["topic"] == "USAJobs oddities"
    # two postings share the title: the plain title is said to be for the linked one, in one clause with the kind
    assert "In plain words, for posting 1: IT security policy chief" in e["body"]
    assert "SUPV IT SPECIALIST (PLCYPLN), DISA, DoD, GS-15 (internal code; the title of 2 postings this week) · [1](" in e["body"]
    assert "(2 postings)" not in e["body"] and ") (" not in e["body"]
    assert "Written with Claude" in e["body"]


def test_plain_title_needs_a_real_quote(monkeypatch):
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.PlainTitle(plain="Boss", quote="not in the duties at all here"))
    assert llm.plain_title("X", "Leads policy and planning.") is None


def test_test_postings_are_recognised():
    from usajobs_weekly import select as sel
    df = pd.DataFrame({"positionTitle": ["KB Tasker", "Nurse", "FAMS-J BAND TESTING", "Test Control Officer",
                                         "2026.3 Release Smoke Testing - Do Not Apply", "2026.3 Smoke Test - Do Not Apply"],
                       "text": [" Duties Help This is a test announcement. Please do not apply. Requirements Help x",
                                " Duties Help Provides care. Requirements Help x",
                                " Duties Help Air marshal duties. Requirements Help x",
                                " Duties Help Reviews testing practices to develop procedures. Requirements Help x",
                                " Duties Help Supervises staff. Requirements Help x",
                                " Duties Help Researches markets. Requirements Help x"]})
    assert sel.test_postings(df).tolist() == [True, False, True, False, True, True]
