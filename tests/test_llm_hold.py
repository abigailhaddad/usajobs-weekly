"""2026-12-05 rule (topic_mail 0.6.0 LLMCheck): a model call that falls back after an API failure is recorded in
llm.CHECK (the topic being built) and holds that topic's send. One posting whose live page can't be fetched, or that
the model refuses, is an item failure: logged, and it holds only when more than half of the postings the topic tried
to read fail. Options or notes the code checks turn down are not failures. No network, no model calls."""
import pandas as pd
import pytest
from topic_mail import LLMCheck

from usajobs_weekly import edits, llm, run, subject, verify
from usajobs_weekly import titles as tt

from test_subject import NAME, SENTENCE, TEXT, fake, vet_item

REAL_UNSENT = run.unsent   # conftest replaces run.unsent for every test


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


def _edits_row(cn):
    return {"usajobsControlNumber": cn, "positionTitle": "Clerk", "hiringAgencyName": "Agency", "hiringDepartmentName": "Dept", "text": "x"}


def _edits_setup(monkeypatch, rows, fetch):
    monkeypatch.setattr(edits, "hits", lambda wk: pd.DataFrame(columns=["usajobsControlNumber", "match", "kind"]))
    monkeypatch.setattr(edits, "candidates", lambda wk, h: pd.DataFrame(rows))
    monkeypatch.setattr(edits, "template_errors", lambda wk, h: pd.DataFrame(columns=["match", "postings", "example"]))
    monkeypatch.setattr(edits, "fetch_page", fetch)
    monkeypatch.setattr(llm, "copyedit", lambda *a: [])
    monkeypatch.setattr(llm, "synthesis", lambda *a, **k: None)


def test_one_edits_page_that_cant_be_fetched_is_logged_and_does_not_hold(check, monkeypatch):
    rows = [_edits_row(str(i)) for i in range(900, 904)]
    _edits_setup(monkeypatch, rows, lambda cn: None if cn == "900" else "page")
    run.edits_part(pd.DataFrame(rows), use_llm=True)
    assert check.item_failures == ["live page 900: could not be fetched; left out of the edits"]
    assert check.n_items == 4 and check.problems == [] and check.notes == check.item_failures


def test_more_than_half_the_edits_pages_failing_holds(check, monkeypatch):
    rows = [_edits_row(str(i)) for i in range(900, 904)]
    _edits_setup(monkeypatch, rows, lambda cn: "page" if cn == "903" else None)
    run.edits_part(pd.DataFrame(rows), use_llm=True)
    assert len(check.item_failures) == 3 and check.n_items == 4
    assert check.problems and "3 of 4 items failed" in check.problems[0] and check.notes == []


def test_exactly_half_failing_does_not_hold(check, monkeypatch):
    rows = [_edits_row(str(i)) for i in range(900, 904)]
    _edits_setup(monkeypatch, rows, lambda cn: None if cn in ("900", "901") else "page")
    run.edits_part(pd.DataFrame(rows), use_llm=True)
    assert len(check.item_failures) == 2 and check.problems == []


def test_a_copyedit_refusal_leaves_the_posting_out_and_does_not_hold(check, monkeypatch):
    rows = [_edits_row(str(i)) for i in range(900, 903)]
    _edits_setup(monkeypatch, rows, lambda cn: "page")

    def copyedit(title, agency, text):
        raise llm.NoUsableAnswer("no usable answer (stop_reason=refusal)")
    monkeypatch.setattr(llm, "copyedit", copyedit)
    part = run.edits_part(pd.DataFrame(rows), use_llm=True)
    assert part.n == 0 and len(check.item_failures) == 3 and check.failures == []
    # all three refused: that is past half, so it holds; one of three would not
    assert check.problems


def test_a_title_page_that_cant_be_fetched_is_an_item_failure_and_a_gone_one_is_neither(check, monkeypatch):
    d = pd.DataFrame([{"usajobsControlNumber": c, "positionTitle": f"T{c}", "copies": 1, "text": "y"}
                      for c in ("901", "902", "903", "904")])
    monkeypatch.setattr(tt, "distinct_titles", lambda wk: d)
    kind = llm.TITLE_KINDS[0]
    monkeypatch.setattr(llm, "bad_titles", lambda titles, k: [llm.BadTitle(n=i, kind=kind) for i in range(4)])
    monkeypatch.setattr(verify, "check_all", lambda ps: {"901": {"state": "fetch_failed"}, "902": {"state": "gone"},
                                                         "903": {"state": "ok"}, "904": {"state": "ok"}})
    monkeypatch.setattr(llm, "plain_title", lambda t, d: None)
    run.titles_part(d, use_llm=True)
    assert check.item_failures == ["live page 901: could not be fetched; left out of the titles"]
    assert check.n_items == 4 and check.problems == []


def test_an_item_note_refusal_is_logged_not_held(check, monkeypatch):
    def refuse(*a, **k):
        raise llm.NoUsableAnswer("no usable answer (stop_reason=refusal)")
    monkeypatch.setattr(llm, "_parse", refuse)
    check.items(4)
    assert llm.item_note("Title", "Agency", "text") is None
    assert len(check.item_failures) == 1 and check.problems == [] and check.failures == []


def test_an_api_failure_in_an_item_call_is_not_an_item_failure(check, monkeypatch):
    """Only a refusal is softened; an outage still raises out of the call and stops the run."""
    def down(*a, **k):
        raise ConnectionError("overloaded")
    monkeypatch.setattr(llm, "_parse", down)
    with pytest.raises(ConnectionError):
        llm.item_note("Title", "Agency", "text")


def test_a_failed_shorten_refusal_is_an_item_failure_not_an_api_failure(check, monkeypatch):
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.ItemNote(note="a long note", quote="q"))
    monkeypatch.setattr(llm, "note_problems", lambda *a: [f"{llm.TOO_LONG} {llm.NOTE_MAX} words"])

    def refuse(note):
        raise llm.NoUsableAnswer("no usable answer (stop_reason=refusal)")
    monkeypatch.setattr(llm, "shorten_note", refuse)
    check.items(5)
    assert llm.item_note("Title", "Agency", "text") is None
    assert check.failures == [] and len(check.item_failures) == 1 and check.problems == []


def test_item_failures_with_no_count_hold(check):
    llm.item_failed("live page 1", "x")
    assert check.problems and "no item count" in check.problems[0]


def test_helpers_do_nothing_outside_a_run():
    assert llm.CHECK is None
    llm.item_failed("x", "y"), llm.refused("x", "y"), llm.items(3), llm.failed("x", "y")   # no error


def test_the_client_is_topic_mails_retrying_client(monkeypatch):
    import topic_mail
    built = []
    monkeypatch.setattr(topic_mail, "anthropic_client", lambda **kw: built.append(kw) or "client")
    monkeypatch.setattr(llm, "_client", None)
    assert llm.client() == "client" and llm.client() == "client" and built == [{}]


def test_a_retry_skips_topics_whose_edition_already_went_out(monkeypatch, capsys):
    import datetime as dt
    seen = []

    def find(tag, edition, api_key=None):
        seen.append((tag, edition))
        if tag == run.TOPICS["short"]["tag"]:
            return [{"status": "sent"}]
        if tag == run.TOPICS["spc"]["tag"]:
            return [{"status": "draft"}]
        raise RuntimeError("Buttondown is down")
    monkeypatch.setattr("topic_mail.core.find_edition", find)
    keys = REAL_UNSENT(["short", "spc", "senior-tech"], dt.date(2026, 11, 30))
    assert keys == ["spc", "senior-tech"]            # sent: skipped; a draft or an unreachable lookup: still built
    assert {e for _, e in seen} == {"2026-11-30"}    # the edition is the week's Monday, not a clock time
