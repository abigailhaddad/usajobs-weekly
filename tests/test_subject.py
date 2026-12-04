"""The subject line (2026-12-01): no date ("we dont want week of November 23-29, 2026 in the title ... or anything
else"); the topic's name and a short subject for the top item, written by the model from the checked top item only and
checked like its sentence, else the item's title and agency cut at a word; the name alone when there is no top item."""
import pandas as pd

from usajobs_weekly import llm, render, run, subject

from test_house_rules import HISTORY, WEEK, build, post, week

NAME = run.TOPICS["short"]["name"]
TEXT = (" Duties Help Physician (Emergency Medicine) at the VA medical center. Serves as an emergency physician."
        " Requirements Help x")


def vet_item(extra=" — closed after 1 day (listed to close Dec 5)"):
    r = pd.Series(post(895000100, "Physician (Emergency Medicine)", agency="Veterans Health Administration",
                       dept="Department of Veterans Affairs", series="0602", lo="15", hi="15", text=TEXT, plan="VM"))
    return render.item(r, extra)


SENTENCE = "A physician at the Veterans Health Administration posting closed after 1 day."


def card():
    return subject.card(vet_item(), SENTENCE)


def fake(*opts):
    calls = []

    def call(cls, system, user, **k):
        calls.append({"system": system, "user": user, **k})
        return cls(options=list(opts))
    call.calls = calls
    return call


def test_no_built_subject_has_a_date_and_each_fits(monkeypatch):
    for key in run.TOPICS:
        e = build(key, monkeypatch)
        s = e["subject"]
        assert not subject.DATE.search(s) and "week" not in s.lower(), s
        assert len(s) <= subject.SUBJECT_MAX_CHARS, s
        if key in run.NO_TOP:                                         # no top item: the topic's name alone
            assert s == run.TOPICS[key]["name"], s
            continue
        assert s.startswith(run.TOPICS[key]["name"] + ": "), s
        assert "…" not in s and not s.endswith(("...", ",", " the", " of")), s


def test_model_subject_used_when_it_passes():
    call = fake("VA physician posting closed after 1 day, GS-15 pay", "VA physician posting closed after 1 day",
                "Physician posting closed in 1 day")
    s = subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=call)
    assert s == f"{NAME}: VA physician posting closed after 1 day"   # the first is too long for the room left
    assert len(call.calls) == 1 and call.calls[0]["model"] == llm.CONFIG["subject_model"]
    # the model sees the top item only, and is told the prefix and the room
    assert "Physician (Emergency Medicine)" in call.calls[0]["user"] and SENTENCE in call.calls[0]["user"]
    assert f'"{subject.prefix(NAME)}"' in call.calls[0]["system"] and str(subject.room(NAME)) in call.calls[0]["system"]


def test_numbers_must_be_in_the_top_item_and_dates_do_not_count():
    c = card()
    assert subject.problems("VA physician posting closed after 1 day", c, TEXT, 40) == []
    assert "numbers not in the top item: 3" in subject.problems("Physician posting closed after 3 days", c, TEXT, 40)[0]
    assert subject.problems("Physician posting closed after two days", c, TEXT, 40)   # spelled-out numbers too
    # "listed to close Dec 5": 5 is a date, not a fact the subject may reuse
    assert any("numbers not in" in p for p in subject.problems("Physician posting open 5 days", c, TEXT, 40))


def test_dates_and_weeks_are_turned_down():
    c = card()
    for bad in ("Physician posting closed Dec 5", "Physician posting, week of Nov 23", "Physician posting in November",
                "Physician posting from 2026"):
        assert any(p.startswith("a date") for p in subject.problems(bad, c, TEXT, 60)), bad


def test_names_must_be_in_the_top_item_or_its_posting():
    c = card()
    assert subject.problems("Emergency physician posting at the VA", c, TEXT, 60) == []
    assert any("names not in" in p for p in subject.problems("Army physician posting closed after 1 day", c, TEXT, 60))
    # an acronym as the first word is checked too
    assert any("names not in" in p for p in subject.problems("DHA physician posting closed after 1 day", c, TEXT, 60))


def test_style_and_length_are_checked():
    c = card()
    assert any("exclamation" in p for p in subject.problems("Physician posting closed after 1 day!", c, TEXT, 60))
    assert any("banned word" in p for p in subject.problems("Notably, physician posting closed", c, TEXT, 60))
    assert any("quotation" in p for p in subject.problems('Physician "posting" closed', c, TEXT, 60))
    assert subject.problems("Physician posting closed after 1 day", c, TEXT, 10)[0].startswith("longer than 10")


def test_falls_back_to_title_and_agency_when_every_option_fails_or_the_call_fails():
    bad = fake("Army physician closed after 3 days", "Physician posting closed Dec 5")
    want = f"{NAME}: Physician (Emergency Medicine), Veterans Health Administration"
    assert len(want) > subject.SUBJECT_MAX_CHARS
    got = subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=bad)
    assert got == f"{NAME}: Physician (Emergency Medicine)"              # title and agency too long: the title
    log = []

    def broken(*a, **k):
        raise RuntimeError("cap")
    assert subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=broken, log=log.append) == got
    assert log[0]["subject_error"].startswith("RuntimeError") and log[0]["subject_fallback"]


def test_no_model_call_without_claude_text():
    call = fake("VA physician posting closed after 1 day")
    subject.make(NAME, vet_item(), SENTENCE, TEXT, write=False, call=call)
    assert call.calls == []


def test_spc_never_asks_the_model(monkeypatch):
    called = []
    monkeypatch.setattr(subject, "CALL", lambda *a, **k: called.append(1))
    monkeypatch.setattr(llm, "item_note", lambda *a, **k: None)     # spc's job lines are llm.item_note, not the subject
    e = build("spc", monkeypatch, use_llm=True)
    assert called == [] and e["subject"] == run.TOPICS["spc"]["name"]      # no top item (2026-12-01): name alone


def test_no_top_item_is_the_name_alone():
    assert subject.make(NAME, None, None, "", write=True, call=fake("x")) == NAME


def test_cut_at_a_word_with_no_ellipsis_or_dangling_word():
    assert subject.cut("Supervisory Economic Sanctions Licensing Analyst", 30) == "Supervisory Economic Sanctions"
    assert subject.cut("Director of the Office of Policy", 22) == "Director of the Office"
    assert subject.cut("Director of the Office of Policy", 19) == "Director"            # not "Director of the"
    assert subject.cut("Analyst, Office of Policy", 12) == "Analyst"                    # no trailing comma
    assert subject.cut("Short title", 40) == "Short title"
    long_title = "Supervisory Interdisciplinary Engineer (Electrical, Mechanical, Civil) and Program Lead"
    item = render.item(pd.Series(post(1, long_title)))
    s = subject.fallback(item, subject.room(NAME))
    assert len(s) <= subject.room(NAME) and "…" not in s and long_title.startswith(s)


def test_model_echoing_the_prefix_is_stripped():
    call = fake(f"{NAME}: VA physician posting closed after 1 day")
    assert subject.make(NAME, vet_item(), SENTENCE, TEXT, write=True, call=call) == \
        f"{NAME}: VA physician posting closed after 1 day"


def test_built_email_uses_the_checked_model_subject(monkeypatch):
    monkeypatch.setattr(llm, "item_note", lambda *a, **k: None)
    monkeypatch.setattr(llm, "classify", lambda *a, **k: {})
    monkeypatch.setattr(llm, "synthesis", lambda key, digest, counts, rows, *a, **k: llm.Opening(
        "Quick closes.", "A supervisory attorney posting at the Defense Logistics Agency.", 1))
    monkeypatch.setattr(subject, "CALL", fake("Supervisory attorney posting at DLA closed fast",
                                              "Defense Logistics Agency attorney job"))
    e = build("short", monkeypatch, use_llm=True)
    # "DLA" is not in the top item or its posting, so the first option is turned down
    assert e["subject"] == f"{run.TOPICS['short']['name']}: Defense Logistics Agency attorney job"


def test_fallback_never_ends_mid_phrase():
    """Week of Nov 23 (--no-llm dry run): a plain word cut gave 'Chief Nurse (Community Care) Detail Not'."""
    def fb(title, n):
        return subject.fallback(render.item(pd.Series(post(1, title, agency="Veterans Health Administration"))), n)
    assert fb("Chief Nurse (Community Care) Detail Not to Exceed 120 Days", 40) == "Chief Nurse"
    assert fb("Upholsterer", 50) == "Upholsterer, Veterans Health Administration"
    assert fb("Supervisory Economic Sanctions Licensing Analyst", 41) == "Economic Sanctions Licensing Analyst"
    assert fb("IT Specialist (INFOSEC)", 40) == "IT Specialist (INFOSEC)"


def test_a_subject_never_leads_with_how_many_postings_a_job_has():
    # 2026-12-01 preview of the Nov 23 senior-tech email
    from usajobs_weekly import subject
    card = "IT Program Manager, Office of Justice Programs, Department of Justice, GS-15 (2 postings)"
    assert any(p.startswith("posting count") for p in subject.problems("DOJ IT program manager posted in two copies", card, "", 70))
    assert any(p.startswith("posting count") for p in subject.problems("DOJ IT program manager has 2 postings", card, "", 70))
    assert not any(p.startswith("posting count") for p in subject.problems("VA physician posting closed after 1 day", card, "", 70))
