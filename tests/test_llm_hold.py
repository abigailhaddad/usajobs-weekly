"""2026-12-06 rule (topic_mail.LLMCheck): a model call that falls back after failing, or a posting left out because
its live page couldn't be fetched, is recorded in llm.CHECK (the topic being built), which holds that topic's send.
Options or notes the code checks turn down are not failures. No network, no model calls."""
import pandas as pd
import pytest
from topic_mail import LLMCheck

from usajobs_weekly import edits, llm, run, subject, verify
from usajobs_weekly import titles as tt

from test_subject import NAME, SENTENCE, TEXT, fake, vet_item


@pytest.fixture
def check(monkeypatch):
    c = LLMCheck(required=False)
    monkeypatch.setattr(llm, "CHECK", c)
    return c


def test_a_failed_subject_call_is_recorded_and_falls_back(check):
    def broken(*a, **k):
        raise RuntimeError("overloaded after retries")
    s = subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=broken)
    assert s.startswith(NAME) and check.failures == ["subject: RuntimeError: overloaded after retries"]


def test_subject_options_turned_down_by_the_checks_are_not_a_failure(check):
    subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=fake("Physician posting closed Dec 5"))
    assert check.problems == []


def test_spending_limit_is_not_turned_into_a_fallback(check):
    def capped(*a, **k):
        raise llm.CapReached("over")
    with pytest.raises(llm.CapReached):
        subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=capped)


def test_a_failed_shorten_call_is_recorded(check, monkeypatch):
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.ItemNote(note="a long note", quote="q"))
    monkeypatch.setattr(llm, "note_problems", lambda *a: [f"{llm.TOO_LONG} {llm.NOTE_MAX} words"])

    def down(note):
        raise RuntimeError("timed out")
    monkeypatch.setattr(llm, "shorten_note", down)
    assert llm.item_note("Title", "Agency", "text") is None
    assert check.failures == ["shorten note for Title: RuntimeError: timed out"]


def test_a_note_the_checks_refuse_is_not_a_failure(check, monkeypatch):
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.ItemNote(note="a note", quote="q"))
    monkeypatch.setattr(llm, "note_problems", lambda *a: ["quote not in the posting"])
    assert llm.item_note("Title", "Agency", "text") is None and check.problems == []


def test_an_edits_posting_whose_page_cant_be_fetched_is_recorded(check, monkeypatch):
    row = {"usajobsControlNumber": "900", "positionTitle": "Clerk", "hiringAgencyName": "Agency", "text": "x"}
    monkeypatch.setattr(edits, "hits", lambda wk: pd.DataFrame(columns=["usajobsControlNumber", "match", "kind"]))
    monkeypatch.setattr(edits, "candidates", lambda wk, h: pd.DataFrame([row]))
    monkeypatch.setattr(edits, "template_errors", lambda wk, h: pd.DataFrame(columns=["match", "postings", "example"]))
    monkeypatch.setattr(edits, "fetch_page", lambda cn: None)
    part = run.edits_part(pd.DataFrame([row]), use_llm=True)
    assert part.n == 0 and check.failures == ["live page 900: could not be fetched; left out of the edits"]


def test_a_title_whose_page_cant_be_fetched_is_recorded_but_a_gone_one_is_not(check, monkeypatch):
    d = pd.DataFrame([{"usajobsControlNumber": "901", "positionTitle": "IT SPEC", "copies": 1, "text": "x"},
                      {"usajobsControlNumber": "902", "positionTitle": "MGMT ANALYST", "copies": 1, "text": "y"}])
    monkeypatch.setattr(tt, "distinct_titles", lambda wk: d)
    kind = llm.TITLE_KINDS[0]
    monkeypatch.setattr(llm, "bad_titles", lambda titles, k: [llm.BadTitle(n=0, kind=kind), llm.BadTitle(n=1, kind=kind)])
    monkeypatch.setattr(verify, "check_all", lambda ps: {"901": {"state": "fetch_failed"}, "902": {"state": "gone"}})
    part = run.titles_part(d, use_llm=True)
    assert part.n == 0 and check.failures == ["live page 901: could not be fetched; left out of the titles"]
