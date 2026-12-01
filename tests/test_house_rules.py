"""House rules on every USAJobs email (the user's, 2026-11-29): no whole title as link text (the control number is
the link), no quotation marks in list lines or leads, "## Top item" over the opening item and that item not repeated
below, no counts in subjects or headings, senior tech grouped by department, and the merged oddities email."""
import datetime as dt
import json
import re

import pandas as pd

from usajobs_weekly import llm, run

WEEK = dt.date(2026, 11, 16)
DUTIES = " Duties Help Operates the forklift in the ammunition magazine. Requirements Help x"


def post(cn, title, dept="Department of Defense", agency="Defense Logistics Agency", series="2210", lo="15", hi="15",
         close="2026-11-30", text=DUTIES, plan="GS"):
    return {"usajobsControlNumber": str(cn), "positionTitle": title, "hiringAgencyName": agency,
            "hiringDepartmentName": dept, "payScale": plan, "minimumGrade": lo, "maximumGrade": hi,
            "jobCategories": json.dumps([{"series": series}]), "positionOpeningStatus": "Accepting applications",
            "positionOpenDate": "2026-11-16", "positionCloseDate": close, "positionExpireDate": close,
            "text": text, "hiringPaths": "[]", "positionLocations": "[]", "salaryType": "Per Year",
            "minimumSalary": None}


def week():
    return pd.DataFrame([
        post(1, "IT Specialist (INFOSEC)", agency="Offices, Boards and Divisions", dept="Department of Justice"),
        post(2, "IT Specialist (SYSADMIN)", agency="Federal Bureau of Investigation", dept="Department of Justice"),
        post(3, "Chief Data Officer", agency="Defense Health Agency"),
        post(4, "Data Scientist", agency="Federal Communications Commission",
             dept="Other Agencies and Independent Organizations"),
        post(5, "Supervisory Attorney", series="0905", lo="14", hi="14", close="2026-11-17"),   # Blink
        post(6, "Cobbler", series="4300", lo="7", hi="7"),                                     # rare series
        post(7, "Cobbler Leader", series="4301", lo="8", hi="8", agency="U.S. Marine Corps", dept="Department of the Navy"),
        post(8, "Budget Analyst (Schedule Policy/Career)", series="0560", lo="13", hi="13"),
        post(9, "Program Analyst (Schedule Policy/Career)", series="0343", lo="13", hi="13"),
    ])


HISTORY = pd.DataFrame({"jobCategories": [json.dumps([{"series": "2210"}])] * 20})


def build(key, monkeypatch, use_llm=False):
    monkeypatch.setattr(run.edits, "fetch_page", lambda cn: "This is a Schedule Policy/Career position.")
    return run.build(key, WEEK, week(), HISTORY, use_llm=use_llm)


def check_rules(e):
    body = e["body"]
    for head in [x for x in body.splitlines() if x.startswith("#")]:
        assert not re.search(r"\d", head), head                       # no counts in headings
    assert not re.search(r"\(\d", e["subject"])                       # no "(34)" in the subject
    for text in re.findall(r"\[([^\]]+)\]\(https://www\.usajobs\.gov/job/", body):
        assert text.isdigit() or text == "example", text              # never a whole title in blue
    for x in body.splitlines()[:-1]:                                  # the footer is topic-mail's
        assert not re.search(r"[\"“”]", x), x                         # no quotation marks
    if e.get("slug") in run.NO_TOP:                                       # e.g. spc: no top item at all (2026-12-01)
        assert "Top item" not in body
        return
    assert "## Top item" in body
    top = body.split("## Top item\n\n", 1)[1].split("\n\n", 1)
    cn = re.search(r"\[(\d+)\]\(", top[0]).group(1)
    assert f"[{cn}]" not in top[1], "the top item is repeated below"


def test_every_topic_follows_the_house_rules(monkeypatch):
    for key in run.TOPICS:
        check_rules({**build(key, monkeypatch), "slug": key})


def test_senior_tech_groups_by_department_not_hiring_office(monkeypatch):
    b = build("senior-tech", monkeypatch)["body"]
    heads = [x[3:] for x in b.splitlines() if x.startswith("## ") and x != "## Top item"]
    assert "Offices, Boards and Divisions" not in heads and "Federal Bureau of Investigation" not in heads
    assert set(heads) <= {"Department of Justice", "Department of Defense", "Other Agencies and Independent Organizations"}
    assert "Offices, Boards and Divisions, Department of Justice, GS-15" in b   # the agency stays on the line (the
    # top item, above the headings, also names its department: 2026-12-01)


def test_claude_s_top_pick_opens_the_email_and_is_not_repeated(monkeypatch):
    monkeypatch.setattr(llm, "item_note", lambda title, agency, text, **k: f"Note on {title}.")
    monkeypatch.setattr(llm, "classify", lambda *a, **k: {})
    # digest order is email order: Department of Justice (2 jobs) first, so posting 2 is the FBI job
    monkeypatch.setattr(llm, "synthesis", lambda key, digest, counts, rows, *a, **k: llm.Opening(
        "Security and data work.", f"The top job is {rows[1]['title']}.", 2))
    e = build("senior-tech", monkeypatch, use_llm=True)
    check_rules(e)
    b = e["body"]
    assert b.split("\n\n", 1)[1].startswith("Security and data work.\n\n## Top item\n\nIT Specialist (SYSADMIN), Federal Bureau of Investigation")
    assert "The top job is IT Specialist (SYSADMIN)." in b and b.count("[2](") == 1
    assert "Note on IT Specialist (INFOSEC)." in b                # the others keep their own line


def test_oddities_is_one_email_with_three_sections(monkeypatch):
    e = build("usajobs-oddities", monkeypatch)
    assert e["topic"] == "USAJobs oddities" and e["subject"].startswith("USAJobs oddities: ")
    check_rules(e)
    body = e["body"]
    # no LLM: no titles picked, and this week's texts have no screen hits, so only the weird section shows
    assert body.index("## Top item") < body.index("## Weird jobs")
    assert "## Still Not Plain Language Job Titles" not in body and "## Worst-edited job postings" not in body
    assert e["count"] == 0          # no LLM: worst-edited is a screen-only preview, so the email never sends
    assert set(run.TOPICS) == {"senior-tech", "spc", "short", "usajobs-oddities"}


def test_oddities_sections_keep_their_own_leads(monkeypatch):
    parts = [run.Part([(3, None, [run.render.Item("1", "A, X, GS-7 · [1](u)"), run.render.Item("2", "B, X, GS-7 · [2](u)")])],
                      n=2, lead="Rare work.", head="Weird jobs"),
             run.Part([(3, None, [run.render.Item("3", "C, X, GS-7 · [3](u)")])], n=1, head="Titles"),
             run.Part([(3, "Most", []), (3, "Same", ["- x: copied into 3 postings ([example](u))"])], n=0,
                      lead="Errors.", head="Edits")]
    b = run.assemble("usajobs-oddities", parts, claude=True)
    assert b.startswith("## Top item\n\nA, X, GS-7 · [1](u)\n\n## Weird jobs\n\nRare work.\n\n- B, X, GS-7 · [2](u)")
    assert "## Titles\n\n- C, X, GS-7 · [3](u)" in b
    assert "## Edits\n\nErrors.\n\n### Same\n\n- x: copied" in b and "### Most" not in b


def test_spc_lists_the_same_job_once(monkeypatch):
    wk = pd.concat([week(), pd.DataFrame([post(10, "Budget Analyst (Schedule Policy/Career)", series="0560", lo="13", hi="13")])])
    monkeypatch.setattr(run.edits, "fetch_page", lambda cn: "x")
    e = run.build("spc", WEEK, wk.reset_index(drop=True), HISTORY, use_llm=False)
    assert e["count"] == 3 and "(2 postings)" in e["body"] and "[10](" not in e["body"]
