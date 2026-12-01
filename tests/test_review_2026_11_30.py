"""Fixes from the user's review of the Nov 16, 2026 editions (2026-11-30). One test per problem found."""
import datetime as dt
import json

import pandas as pd

from usajobs_weekly import data, llm, render, run
from usajobs_weekly import select as sel
from usajobs_weekly.render import TEXT
from usajobs_weekly.titles import display_title


def blink(cn, opened, close, expire, plan="GS", lo="15", hi="15"):
    return {"usajobsControlNumber": cn, "positionTitle": f"Program Officer {cn}", "hiringAgencyName": "CDC",
            "hiringDepartmentName": "Department of Health and Human Services", "payScale": plan, "minimumGrade": lo,
            "maximumGrade": hi, "positionOpenDate": opened, "positionCloseDate": close, "positionExpireDate": expire,
            "positionOpeningStatus": "Job closed", "jobCategories": "[]", "text": "", "hiringPaths": "[]",
            "positionLocations": "[]", "salaryType": "Per Year", "minimumSalary": None}


# 1. "1-day window, closed early" was wrong for postings listed to close days later.
def test_blink_says_closed_after_n_days_with_the_listed_date_never_a_window():
    df = pd.DataFrame([
        blink("893247200", "2026-11-20", "2026-12-01", "2026-11-21"),     # CDC: listed Nov 20 -> Dec 1, closed Nov 21
        blink("893549600", "2026-11-19", "2027-09-30", "2026-11-20"),   # VA: listed to close in 2027
        blink("893097000", "2026-11-16", "2026-11-17", None),  # a real 1-day window
        blink("892960500", "2026-11-17", "2026-12-01", "2026-11-17"),     # closed the day it opened
    ])
    out = {r["usajobsControlNumber"]: render.how_long_open(r) for _, r in sel.short_window(df).iterrows()}
    assert out == {"893247200": "closed after 1 day (listed to close Dec 1)",
                   "893549600": "closed after 1 day (listed to close Sep 30, 2027)",
                   "893097000": "open 1 day",
                   "892960500": "closed the day it opened (listed to close Dec 1)"}
    body = run.build("short", dt.date(2026, 11, 16), df, None, use_llm=False)["body"]
    assert "window" not in body and "closed early" not in body
    assert "— closed after 1 day (listed to close Dec 1) · [893247200]" in body
    # final dry run: "(listed to close Nov 25) (2 postings)" stacked; the count joins the parenthetical
    two = pd.DataFrame([blink("893427700", "2026-11-18", "2026-11-25", "2026-11-19"),
                        {**blink("893502100", "2026-11-18", "2026-11-25", "2026-11-19"), "positionTitle": "Program Officer 893427700"}])
    body = run.build("short", dt.date(2026, 11, 16), two, None, use_llm=False)["body"]
    assert "— closed after 1 day (listed to close Nov 25; 2 postings) · [893427700]" in body and ") (" not in body


# 2. USAJobs' catch-all "Other Agencies and Independent Organizations" was shown as the agency.
def test_catch_all_agency_names_fall_back_to_department_and_office():
    df = pd.DataFrame({
        "hiringAgencyName": ["Other Agencies and Independent Organizations", "Other Agencies and Independent Organizations",
                             "Non-DOD And Other Support", None, "Federal Aviation Administration",
                             "Other Agencies and Independent Organizations"],
        "hiringDepartmentName": ["Department of Energy", "Department of State", "Department of the Air Force",
                                 "Department of the Navy", "Department of Transportation", None],
        "hiringSubelementName": ["Office of the Chief Information Officer (OCIO)", None, "AFELM PROG RES OF", "DATA MASKED",
                                 "Air Traffic Organization", None]})
    assert data.agency_names(df).tolist() == [
        "Department of Energy, Office of the Chief Information Officer (OCIO)", "Department of State",
        "Department of the Air Force", "Department of the Navy", "Federal Aviation Administration",
        "Other Agencies and Independent Organizations"]     # no department to fall back to: kept, never blank


# 3. The plain title was written from one posting but shown for 10 different jobs; parentheticals stacked.
#    (tests/test_titles.py checks the rendered line.)
def test_shared_title_text_is_one_clause_about_the_linked_posting():
    assert TEXT["title_kind_shared"].count("(") == 1 and "{cn}" in TEXT["plain_title_one"]


# 5. Schedule Policy/Career headings.
def test_spc_headings():
    assert TEXT["headings"]["spc_is"] == "In Schedule Policy/Career"
    assert TEXT["headings"]["spc_maybe"] == ("Possibly in Schedule Policy/Career (the posting says it may be, or only "
                                             "under a condition)")


# 6. All-caps titles shown in title case outside the plain-language titles section; headings in sentence case.
def test_all_caps_titles_in_title_case_keeping_acronyms():
    assert display_title("SUPV IT SPECIALIST (PLCYPLN)") == "Supv IT Specialist (PLCYPLN)"
    assert display_title("IT PROGRAM MANAGER") == "IT Program Manager"
    assert display_title("DIRECTOR OF STAFF") == "Director of Staff"
    assert display_title("PHYSICIAN (INTERNAL MEDICINE/DISABILITY EVALUATION)") == \
        "Physician (Internal Medicine/Disability Evaluation)"
    assert display_title("AIRCRAFT MECHANIC (UH-72A) (T32)") == "Aircraft Mechanic (UH-72A) (T32)"
    assert display_title("Supervisory IT Specialist (SI)") == "Supervisory IT Specialist (SI)"   # mixed case: as is
    r = {"usajobsControlNumber": "1", "positionTitle": "DIRECTOR OF STAFF", "hiringAgencyName": "Pacific Air Forces",
         "payScale": "GS", "minimumGrade": "15", "maximumGrade": "15"}
    assert render.item(r).line.startswith("Director of Staff, Pacific Air Forces")
    assert render.item(r, as_written=True).line.startswith("DIRECTOR OF STAFF, ")


def test_headings_are_sentence_case():
    proper = {"Schedule", "Policy/Career", "Top"}
    for k, h in TEXT["headings"].items():
        later = [w for w in h.split()[1:] if w[:1].isupper() and w.strip("()") not in proper]
        assert not later, (k, h)


# 7. Non-GS pay plans get a short gloss on first use; FAA bands keep their letter.
def test_pay_plan_gloss_on_first_use_and_fv_band_letter():
    def r(cn, plan, lo, hi, agency="X"):
        return {"usajobsControlNumber": cn, "positionTitle": "Engineer", "hiringAgencyName": agency,
                "hiringDepartmentName": "D", "payScale": plan, "minimumGrade": lo, "maximumGrade": hi, "text": ""}
    assert render.grade_label(r("1", "FV", "J", "J")) == "FV-J"
    assert render.grade_label(r("1", "ES", "00", "00")) == "ES"
    assert render.pay_gloss(r("1", "FV", "J", "J")) == "FAA pay band, equal to GS-14"
    assert render.pay_gloss(r("1", "EN", "05", "05")) == "NNSA pay band, higher than GS-15"
    assert render.pay_gloss(r("1", "ND", "5", "5", "Naval Sea Systems Command")) == "Navy lab pay band, GS-14 to GS-15"
    assert render.pay_gloss(r("1", "CT", "14", "14")) == "Commodity Futures Trading Commission pay scale"
    # CT is judged by salary (select.salary_meets): CFTC 893122100, CT-14, starts at $180,060, above GS-15 step 1 in DC
    assert render.pay_gloss({**r("1", "CT", "14", "14"), "salaryType": "Per Year", "minimumSalary": 180060.0}) == \
        "Commodity Futures Trading Commission pay scale, pay starts at $180,060 a year"
    assert render.pay_gloss(r("1", "GG", "15", "15")) == "same grades as GS"
    assert render.pay_gloss(r("1", "IE", "00", "00")) == "Defense Intelligence Senior Executive Service, higher than GS-15"
    assert render.pay_gloss(r("1", "GS", "15", "15")) is None
    for plan in ("CT", "GG", "IP", "IE", "ND", "EN", "FV"):          # the plans the user named
        assert plan in TEXT["pay_plans"]
    a, b, c = (render.item(r(cn, p, g, g)) for cn, p, g in [("1", "CT", "14"), ("2", "CT", "15"), ("3", "GS", "15")])
    body = run.assemble("senior-tech", [run.Part([(2, "D", [a, b, c])])], claude=False)
    # the top item (the first listed, with no lead) is the first use; the second CT posting gets no gloss
    assert "CT-14 (Commodity Futures Trading Commission pay scale) · [1](" in body
    assert "CT-15 · [2](" in body and "GS-15 · [3](" in body


# 8. A note called Air Forces Central "the Air Force's Central command".
def test_note_names_must_be_the_posting_s_own():
    text = "Duties Help Serves as Chief Data Officer for Air Forces Central (AFCENT) at Shaw Air Force Base. Requirements Help"
    q = "Serves as Chief Data Officer for Air Forces Central (AFCENT) at Shaw Air Force Base."
    bad = llm.note_problems("Runs data strategy for the Air Force's Central command at Shaw Air Force Base.", q,
                            "Chief Data Officer", "Department of the Air Force", text)
    assert any("Air Force's Central" in p for p in bad)
    assert llm.note_problems("Runs data strategy for Air Forces Central at Shaw Air Force Base.", q,
                             "Chief Data Officer", "Department of the Air Force", text) == []
    # "Interior Department" for "Department of the Interior" is the same name
    assert llm.note_problems("Leads tech programs at the Interior Department.", q, "IT Program Manager",
                             "Department of the Interior", text) == []
    assert "Air Forces Central" in llm.NOTE_SYSTEM


# 9. Filler openings: "from the Veterans Health Administration to the National Nuclear Security Administration".
def test_opening_rejects_from_to_spans_and_squared_with():
    rows = [{"title": "General Engineer", "agency": "National Nuclear Security Administration", "department": "Department of Energy",
             "location": "", "text": "Engineering work."},
            {"title": "Physician", "agency": "Veterans Health Administration", "department": "Department of Veterans Affairs",
             "location": "", "text": "Medical work."}]
    s = llm.Sentence(text="Engineering and medical work, at agencies from the Veterans Health Administration to the "
                          "National Nuclear Security Administration.", mentions=[])
    assert any("from ... to" in p for p in llm.check_sentence(s, rows, "Postings: 2.", set()))
    s = llm.Sentence(text="A physician will run car registration, squared with German law.", mentions=[])
    assert any("squared with" in p for p in llm.check_sentence(s, rows, "Postings: 2.", set()))
    s = llm.Sentence(text="Engineering and medical work.", mentions=[])
    assert not any("from ... to" in p for p in llm.check_sentence(s, rows, "Postings: 2.", set()))
    assert "from ... to" in llm.SYNTH_SYSTEM


def test_note_name_check_is_not_too_strict():
    """Dry run, Nov 16: notes were dropped for "Coast Guard's Communications Program Division" and "U.S. Coast Guard in
    Washington" (both the posting's own names) and, by the META check, for "the data science division"."""
    text = ("Duties Help U.S. Coast Guard, COMMUNICATIONS PROGRAM DIVISION -CG-683 in WASHINGTON, District of Columbia. "
            "Leads the data science division. Requirements Help")
    q = "U.S. Coast Guard, COMMUNICATIONS PROGRAM DIVISION -CG-683 in WASHINGTON, District of Columbia."
    for note in ["Supervises IT staff in the Coast Guard's Communications Program Division.",
                 "Supervises IT staff at the U.S. Coast Guard in Washington.",
                 "Leads the data science division."]:
        assert llm.note_problems(note, q, "IT Specialist", "U.S. Coast Guard", text) == [], note
    # second dry run: "Forest Service IT" (an acronym run on to a name) and "the Data, Analytics, and Information
    # Sharing (DAIS) Division" (a capitalized name, not prose about the data)
    t2 = text + " Forest Service IT staff. Data, Analytics, and Information Sharing (DAIS) Division."
    for note in ["Leads Forest Service IT infrastructure staff.",
                 "Runs the Data, Analytics, and Information Sharing (DAIS) Division."]:
        assert llm.note_problems(note, q, "IT Specialist", "Forest Service", t2) == [], note
    assert llm.note_problems("Summarizes the data provided.", q, "IT Specialist", "U.S. Coast Guard", text)
    assert llm.note_problems("Leads the data, as given.", q, "IT Specialist", "U.S. Coast Guard", text)


def test_gloss_and_repeat_count_share_one_parenthetical_and_titles_get_no_gloss():
    """Dry run, Nov 16: "WL-5 (hourly wage leader) (3 postings)" and, in the titles section, "AD-21 (pay set by the
    agency) (unexplained abbreviation; ...)" stacked parentheses again."""
    r = {"usajobsControlNumber": "1", "positionTitle": "Forklift Operator Leader", "hiringAgencyName": "Army",
         "payScale": "WL", "minimumGrade": "5", "maximumGrade": "5", "copies": 3}
    it = render.item(r)
    it.add_gloss()
    assert "WL-5 (hourly wage leader; 3 postings) · [1](" in it.line
    t = render.item({**r, "copies": 1}, " (too vague)", as_written=True)
    t.add_gloss()
    assert "WL-5 (too vague) · [1](" in t.line


def test_a_titles_section_item_does_not_use_up_a_plan_s_first_gloss():
    """Second dry run: AD and NB showed first in the titles section (no gloss there), so their later uses got none."""
    r = {"usajobsControlNumber": "1", "positionTitle": "AUSA", "hiringAgencyName": "EOUSA", "payScale": "AD",
         "minimumGrade": "21", "maximumGrade": "21"}
    t = render.item(r, " (unexplained abbreviation)", as_written=True)
    e = render.item({**r, "usajobsControlNumber": "2", "positionTitle": "Attorney"})
    run.gloss_first_use(None, [run.Part([(3, None, [t])]), run.Part([(3, None, [e])])])
    assert "(pay set by the agency)" not in t.line and "AD-21 (pay set by the agency) · [2](" in e.line


def test_a_lead_from_one_draft_and_a_top_item_from_the_other_are_both_used(monkeypatch):
    """Final dry run, Nov 16 Blink: draft 1 kept only its top item, draft 2 only its lead; the email had no lead."""
    rows = [{"title": "Program Manager (Vehicle Registration)", "agency": "Army", "department": "Department of the Army",
             "location": "Wiesbaden, Germany", "text": "Runs car registration."}]
    good_top = llm.Sentence(text="A program manager (vehicle registration) runs car registration.",
                            mentions=[llm.Mention(posting=1, field="title", words="program manager (vehicle registration)")])
    drafts = iter([llm.Synthesis(sentences=[llm.Sentence(text="Engineers went quickest!", mentions=[]), good_top]),
                   llm.Synthesis(sentences=[llm.Sentence(text="Program management work closed fastest.", mentions=[]),
                                            llm.Sentence(text="It closed. Zzyzx Closed.", mentions=[])])])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: next(drafts))
    o = llm.synthesis("short", "", "Postings: 1.", rows, set())
    assert o.lead == "Program management work closed fastest." and o.top == good_top.text and o.top_posting == 1


def test_spc_has_no_top_item():
    # Abigail, 2026-12-01: Schedule Policy/Career doesn't need a top item; every posting stays in its list.
    a = run.render.Item("1", "A, X, GS-15 · [1](u)")
    b = run.render.Item("2", "B, X, GS-15 · [2](u)")
    body = run.assemble("spc", [run.Part([(2, "In Schedule Policy/Career", [a, b])])], claude=False)
    assert "Top item" not in body
    assert "A, X, GS-15" in body and "B, X, GS-15" in body
    assert run._pick_top([run.Part([(2, "D", [a, b])])], "spc") == (None, None)
    # other topics still get one
    assert "Top item" in run.assemble("senior-tech", [run.Part([(2, "D", [a, b])])], claude=False)


def test_the_top_item_names_its_department():
    # Abigail, 2026-12-01: senior tech's top job sat above the department headings as "Office of Justice Programs"
    # alone. The top item adds hiringDepartmentName; listed items keep their department heading instead.
    from test_house_rules import post
    ojp = render.item(pd.Series(post(1, "IT Program Manager", dept="Department of Justice",
                                     agency="Office of Justice Programs")))
    other = render.item(pd.Series(post(2, "IT Specialist", dept="Department of Justice", agency="Offices, Boards and Divisions")))
    body = run.assemble("senior-tech", [run.Part([(2, "Department of Justice", [ojp, other])], top=("1", "A sentence."))],
                        claude=False)
    top = body.split("## Top item\n\n", 1)[1].split("\n\n", 1)[0]
    assert "Office of Justice Programs, Department of Justice," in top
    assert "Offices, Boards and Divisions, GS-15" in body          # a listed item: no department on its line
    # not repeated when the agency is the department or already names it; never a catch-all
    assert render.department_to_show(pd.Series(post(3, "X", dept="Department of the Air Force",
                                                    agency="Department of the Air Force"))) is None
    assert render.department_to_show(pd.Series(post(4, "X", dept="Department of Energy",
                                                    agency="Department of Energy, Office of the CIO"))) is None
    assert render.department_to_show(pd.Series(post(5, "X", dept="Other Agencies and Independent Organizations",
                                                    agency="Small Business Administration"))) is None


def test_blink_says_when_a_job_had_an_application_cap():
    # Abigail, 2026-12-01: say for each Blink job whether it had an application cap. Week of Nov 23: 894182200 and
    # 894404100 were USAJobs "Applicant Cut-Off" with "This job will close when we have received 10 / 100 applications";
    # the other nine were "Closing Date" with no cap wording on their pages.
    base = {"open_days": 1, "closed_early": True, "positionOpenDate": "2026-11-25", "positionCloseDate": "2026-12-08"}
    capped = {**base, "announcementClosingTypeDescription": "Applicant Cut-Off",
              "text": "Open date: 11/25/2026 Closed date: 11/26/2026 This job will close when we have received 10 "
                      "applications which may be sooner than the closing date."}
    assert render.how_long_open(capped) == "closed after 1 day (listed to close Dec 8; capped at 10 applications)"
    same_day = {**capped, "open_days": 0, "closed_early": False,
                "text": "This job will close when we have received 1,000 applications which may be sooner"}
    assert render.how_long_open(same_day) == "closed the day it opened (capped at 1,000 applications)"
    limit = {**base, "announcementClosingTypeDescription": "Closing Date",
             "text": "Application Limit: This vacancy is limited to the first 25 applications received."}
    assert "capped at 25 applications" in render.how_long_open(limit)
    no_number = {**base, "announcementClosingTypeDescription": "Applicant Cut-Off", "text": "Duties ..."}
    assert "capped at a number of applications the posting doesn't give" in render.how_long_open(no_number)
    plain = {**base, "announcementClosingTypeDescription": "Closing Date",
             "text": "Exceptions to the salary cap may be considered. DODI 1400.25, volume 300."}
    assert render.how_long_open(plain) == "closed after 1 day (listed to close Dec 8)"


def test_every_email_opens_with_what_it_includes(monkeypatch):
    # Abigail, 2026-12-01: a quick line at the top saying what we filter on (occupation, grade, ...).
    import re as _re
    from test_house_rules import build
    for key in run.TOPICS:
        body = build(key, monkeypatch)["body"]
        first = body.split("\n\n", 1)[0]
        assert first == run.scope_line(key, dt.date(2026, 11, 23)) and first.startswith("Jobs "), (key, first)
        assert not _re.search(r"\b20\d\d\b|(?:January|February|March|April|May|June|July|August|September|October"
                              r"|November|December) \d", first), first           # no dates (2026-12-01)
    # the numbers in the lines are the ones the code selects with
    st = run.scope_line("senior-tech", dt.date(2026, 11, 23))
    assert set(_re.findall(r"\b(\d{4})\b", st)) == sel.TECH_SERIES and "GS-15" in st
    sh = run.scope_line("short", dt.date(2026, 11, 23))
    assert f"GS-{sel.BLINK_MIN_GRADE} " in sh and "1 day or less" in sh and sel.BLINK_MAX_DAYS == 2
    assert f"fewer than {run.RARE_BELOW} times" in run.scope_line("usajobs-oddities", dt.date(2026, 11, 23))
