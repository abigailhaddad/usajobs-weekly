"""2026-12-04: the spc and short editions give each job the same one-line summary senior-tech does (llm.item_note, via
run.notes), open with a hand-written line on what the topic is, and the Dec 1 Blink top item's garbled sentence."""
import pandas as pd

from usajobs_weekly import llm, run

from test_house_rules import HISTORY, WEEK, build, check_rules, week

# The Dec 1, 2026 Blink top item, as sent (posts/short/2026-11-23.md)
GARBLED = ("A state construction and facilities management officer for Army National Guard Units in Centennial, "
           "Colorado, closed the day it opened, will advise the Adjutant General on buildings and environmental programs.")
CLEAN = ("A state construction and facilities management officer for Army National Guard Units in Centennial, "
         "Colorado, will advise the Adjutant General on buildings and environmental programs.")


def sentence(text):
    return llm.Sentence(text=text, mentions=[llm.Mention(posting=1, field="title", words="State Construction")])


def test_garbled_blink_top_item_is_rejected():
    assert llm.top_problems(sentence(GARBLED)) and "closed the day it opened" in llm.top_problems(sentence(GARBLED))[0]
    assert llm.top_problems(sentence(CLEAN)) == []


def test_window_phrases_the_list_line_writes_are_all_caught():
    for phrase in ("closed the day it opened", "closed after 1 day", "closed after 2 days", "open 1 day", "open 2 days"):
        assert llm.top_problems(sentence(f"The officer, {phrase}, will advise the Adjutant General.")), phrase
    # ordinary uses are fine
    assert llm.top_problems(sentence("The officer opens the day shift at a Colorado depot.")) == []


def test_synthesis_drops_the_garbled_top_item_and_asks_again(monkeypatch):
    rows = [{"title": "State Construction and Facilities Management Officer, Army National Guard Units",
             "agency": "Army National Guard Units", "department": "Department of Defense",
             "location": "Centennial, Colorado", "text": "GS-14 GS-14 Army National Guard Units in Centennial, Colorado will advise the Adjutant General on buildings and environmental programs"}]
    drafts = [llm.Synthesis(sentences=[llm.Sentence(text="Guard and health jobs.", mentions=[]), sentence(GARBLED)]),
              llm.Synthesis(sentences=[llm.Sentence(text="Guard and health jobs.", mentions=[]), sentence(CLEAN)])]
    seen = []
    monkeypatch.setattr(llm, "_parse", lambda cls, system, user, **k: seen.append(user) or drafts.pop(0))
    o = llm.synthesis("short", "[1] x", "Postings: 1.", rows, set())
    assert o.top == CLEAN and len(seen) == 2 and "closed the day it opened" in seen[1]


def test_short_prompt_no_longer_asks_for_the_window_in_the_top_item():
    g = llm.GUIDES["short"]
    assert "Do not say how long" in g and "the way its digest line does" not in g


def fake_notes(monkeypatch):
    monkeypatch.setattr(llm, "item_note", lambda title, agency, text, **k: f"Note on {title}.")
    monkeypatch.setattr(llm, "classify", lambda *a, **k: {})
    monkeypatch.setattr(llm, "synthesis", lambda *a, **k: None)


def test_spc_jobs_get_a_line_each_with_the_same_machinery(monkeypatch):
    fake_notes(monkeypatch)
    e = build("spc", monkeypatch, use_llm=True)
    assert "Note on Budget Analyst (Schedule Policy/Career)." in e["body"] and "Note on Program Analyst" in e["body"]
    assert "Written with Claude" in e["body"]
    assert "Top item" not in e["body"]                       # spc still has no top item


def test_short_jobs_get_a_line_each(monkeypatch):
    fake_notes(monkeypatch)
    e = build("short", monkeypatch, use_llm=True)
    assert "Note on Supervisory Attorney." in e["body"] or "Note on Supervisory Attorney" in e["body"]
    check_rules(e)


def test_a_job_whose_note_fails_is_still_listed(monkeypatch):
    fake_notes(monkeypatch)
    monkeypatch.setattr(llm, "item_note", lambda *a, **k: None)
    e = build("spc", monkeypatch, use_llm=True)
    assert "[8](" in e["body"] and "[9](" in e["body"] and "Note on" not in e["body"]


def test_no_llm_spc_has_no_notes_and_no_claude_line(monkeypatch):
    e = build("spc", monkeypatch)
    assert "Written with Claude" not in e["body"]


def test_intro_is_the_second_paragraph_for_spc_and_short_only(monkeypatch):
    for key in ("spc", "short"):
        paras = build(key, monkeypatch)["body"].split("\n\n")
        assert paras[0] == run.scope_line(key, WEEK) and paras[1] == run.T["intro"][key]
    for key in ("senior-tech", "usajobs-oddities"):
        assert run.T["intro"].get(key) is None
    assert "Schedule Policy/Career" in run.T["intro"]["spc"] and "a day or less" in run.T["intro"]["short"]


def test_stock_ai_words_are_rejected_but_job_words_are_not():
    for w in ("delves into", "a pivotal role", "leveraging data", "underscores", "robust", "showcasing"):
        assert llm.HYPE.search(f"Leads a team {w} the office."), w
    # words that are ordinary in job titles stay allowed
    for w in ("Landscape Architect", "Comprehensive Care", "Foster Care", "Journeyman Electrician"):
        assert not llm.HYPE.search(w), w
