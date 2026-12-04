"""Rules, checks and rendering, with no network and no API key."""
import json

import pandas as pd
import pytest

from usajobs_weekly import llm, render
from usajobs_weekly import select as sel


def post(cn, title="Job", series=("0343",), plan="GS", lo="12", hi="13", status="Accepting applications",
         opened="2026-11-16", close="2026-11-30", expire="2026-11-30", text="", agency="Agency A"):
    return {"usajobsControlNumber": str(cn), "positionTitle": title, "hiringAgencyName": agency,
            "hiringDepartmentName": "Dept", "payScale": plan, "minimumGrade": lo, "maximumGrade": hi,
            "jobCategories": json.dumps([{"series": s} for s in series]), "positionOpeningStatus": status,
            "positionOpenDate": opened, "positionCloseDate": close, "positionExpireDate": expire,
            "text": text, "hiringPaths": "[]"}


def frame(*rows):
    return pd.DataFrame(list(rows))


# ── senior tech ────────────────────────────────────────────────────────────

def test_senior_tech_edges():
    df = frame(post(1, series=("2210",), lo="15", hi="15"),          # GS-15: in
               post(2, series=("2210",), lo="13", hi="14"),          # tops out at 14: out (GS-15 and up)
               post(3, series=("0343",), lo="15", hi="15"),          # not a tech series
               post(4, series=("0343", "1560"), plan="ES", lo="00", hi="00"),  # any tech series, senior plan
               post(5, series=("1550",), plan="QQ", lo="04", hi="04"),         # plan not in the crosswalk: out
               post(6, series=("2210",), lo="14", hi="15"),          # starts at 14: out (both ends must be GS-15)
               post(7, series=("2210",), lo="7", hi="15"))           # a GS-7–15 career ladder: out
    assert list(sel.senior_tech(df)["usajobsControlNumber"]) == ["1", "4"]
    assert sel.unknown_pay(df) == ["QQ-4"]


def test_senior_tech_starting_band_by_the_crosswalk():
    # NIST ZP-4 is GS-13 to 14 (low end 13): a ZP 4–5 posting starts below GS-15 (893478900, Nov 2026)
    df = frame(post(1, series=("1550",), plan="ZP", lo="4", hi="5", agency="National Institute of Standards and Technology"),
               post(2, series=("1550",), plan="ZP", lo="5", hi="5", agency="National Institute of Standards and Technology"))
    assert list(sel.senior_tech(df)["usajobsControlNumber"]) == ["2"]
    # Blink reads both ends too (2026-11-29): GS-12–14 starts below GS-14, so it is out; GS-14 is in
    df = frame(post(1, lo="12", hi="14", close="2026-11-17"), post(2, lo="14", hi="14", close="2026-11-17"))
    assert list(sel.short_window(df)["usajobsControlNumber"]) == ["2"]


def test_pay_crosswalk_real_mappings():
    rng, eq = sel.gs_range, sel.gs_equivalent
    assert rng("NH", "04") == (14, 15) and eq("NH", "04") == 14   # AcqDemo band IV is GS-14 to 15: counts at its low end
    assert rng("NH", "03") == (12, 13)
    assert eq("CN", "81") == sel.SENIOR and eq("CN", "53") == 13       # CFPB table: 81 = SES, 53 = GS-13
    assert eq("IR", "04") == 14 and rng("IR", "01") == (14, 15)        # IRS payband
    assert eq("SK", "15") == 14 and eq("SK", "16") == 15               # SEC: 15 is supervisory GS-14
    assert eq("FG", "14") == 14 and eq("IP", "00") == sel.SENIOR       # FAA FG = GS; DISL above GS-15
    # same letters, different labs: keyed by hiringAgencyName
    assert rng("ND", "5", "Naval Sea Systems Command") == (14, 15)
    assert rng("ND", "3", "Naval Facilities Engineering Systems Command") == (12, 14)
    assert eq("DB", "4", "U.S. Army Corps of Engineers") == 12 and eq("DB", "4", "Defense Health Agency") == 15
    assert eq("ZA", "4", "National Institute of Standards and Technology") == 14
    assert eq("ZA", "4", "National Oceanic and Atmospheric Administration") == 13
    assert eq("ND", "5", "Some Other Command") is None                # lab not on file: unknown, not guessed
    assert eq("ND", "5") is None


def test_straddling_bands_count_only_from_their_low_end():
    df = frame(post(1, series=("2210",), plan="NH", lo="04", hi="04", close="2026-11-17"),      # GS-14 to 15
               post(2, series=("2210",), plan="NT", lo="5", hi="5", close="2026-11-17",        # GS-13 to 14
                    agency="Naval Sea Systems Command"),
               post(3, series=("2210",), plan="DB", lo="4", hi="4", close="2026-11-17",        # GS-15
                    agency="Defense Health Agency"))
    assert list(sel.senior_tech(df)["usajobsControlNumber"]) == ["3"]
    assert list(sel.short_window(df)["usajobsControlNumber"]) == ["1", "3"]


# Wording copied from real TSA postings (888751700-style SV qualifications lines, Sep-Nov 2026).
def test_sv_counts_by_its_own_stated_equivalent():
    st = sel.sv_statement
    assert st("To qualify for the SV-K Pay Band (equivalent to GS-15), you must have one year", "K") == (15, 15)
    assert st("To qualify for the SV- H Pay Band (equivalent to GS-11/12), you must have", "H") == (11, 12)
    assert st("To qualify for the SV -I Pay Band (equivalent to GS-13), you must", "I") == (13, 13)
    assert st("SV-D pay band (equivalent to the GS-5/6) ...", "D") == (5, 6)
    assert st("To qualify for the SV-J (GS-14) position", "J") == (14, 14)
    # only the NEXT LOWER band is described (Supervisory Federal Air Marshal, SV-J): no statement for J
    assert st("experience at the SV-1801-I Pay Band (GS-13) or equivalent experience", "J") is None
    assert st("Pay scale & grade SV K Promotion potential None", "K") is None
    df = frame(post(1, plan="SV", lo="K", hi="K", series=("2210",),
                    text="To qualify for the SV-K Pay Band (equivalent to GS-15), you must have"),
               post(2, plan="SV", lo="J", hi="J", series=("2210",), text="Pay scale & grade SV J"))
    assert list(sel.senior_tech(df)["usajobsControlNumber"]) == ["1"]
    assert sel.unknown_pay(df) == ["SV-J (no GS statement in text)"]


def paid(cn, plan, lo_salary, city, state, country="United States", salary_type="Per Year", **kw):
    row = post(cn, plan=plan, lo="00", hi="00", **kw)
    row.update(minimumSalary=lo_salary, maximumSalary=lo_salary * 1.3, salaryType=salary_type,
               positionLocations=json.dumps([{"positionLocationCity": city, "positionLocationState": state,
                                              "positionLocationCountry": country}]))
    return row


def test_salary_rule_uses_bottom_of_range_and_locality():
    # 2026 GS-15 step 1: Rest of U.S. $147,945; Washington-Baltimore $169,279; base (overseas) $126,384
    assert sel.localities([{"positionLocationCity": "Washington", "positionLocationState": "District of Columbia",
                            "positionLocationCountry": "United States"}]) == ["DCB"]
    assert sel.localities([{"positionLocationCity": "Location Negotiable After Selection",
                            "positionLocationCountry": "United States"}]) == [None]
    df = frame(paid(1, "AD", 160000, "Washington", "District of Columbia", series=("2210",)),   # < DC rate: out
               paid(2, "AD", 160000, "Jena", "Louisiana", series=("2210",)),                    # >= RUS: in
               paid(3, "CT", 170000, "Washington", "District of Columbia", series=("2210",)),   # >= DC: in
               paid(4, "WG", 150000, "Jena", "Louisiana", salary_type="Per Hour", series=("2210",)),  # not Per Year
               paid(5, "AD", 148000, "Location Negotiable After Selection", None, series=("2210",)),  # unknown: RUS
               paid(6, "SV", 200000, "Jena", "Louisiana", series=("2210",)))   # SV never uses the salary rule
    assert list(sel.senior_tech(df)["usajobsControlNumber"]) == ["2", "3", "5"]
    two = [{"positionLocationCity": "Washington", "positionLocationState": "District of Columbia",
            "positionLocationCountry": "United States"},
           {"positionLocationCity": "Jena", "positionLocationState": "Louisiana", "positionLocationCountry": "United States"}]
    assert sel.step1_floor(two, 15) == 147945 and sel.step1_floor(two[:1], 15) == 169279  # lowest of its locations
    assert sel.step1_floor([{"positionLocationCity": "Wiesbaden", "positionLocationCountry": "Germany"}], 15) == 126384
    assert sel.gs_equivalent("WG", "15") is None
    assert sel.unknown_pay(df) == ["SV-0 (no GS statement in text)"]   # salary-rule plans aren't gaps; SV is


# ── short window ───────────────────────────────────────────────────────────

def test_short_window_counts_early_closure_and_skips_cancelled_and_low_grades():
    df = frame(post(1, lo="14", hi="14", close="2026-11-17"),                        # 1 day: in
               post(2, lo="14", hi="14", close="2026-11-18"),                        # 2 days: out
               post(3, lo="15", hi="15", close="2026-12-10", expire="2026-11-17"),   # closed early after 1 day
               post(4, lo="14", hi="14", close="2026-11-17", status="Job canceled"), # cancelled: out
               post(5, lo="12", hi="13", close="2026-11-17"))                        # GS-13: out (GS-14 and up)
    out = sel.short_window(df)
    assert list(out["usajobsControlNumber"]) == ["1", "3"]
    assert list(out["open_days"]) == [1, 1] and list(out["closed_early"]) == [False, True]


# ── weird jobs ─────────────────────────────────────────────────────────────

def test_weird_jobs_uses_the_rarest_series_and_the_cutoff():
    history = frame(*([post(f"h{i}", series=("0343",)) for i in range(50)]
                      + [post(f"c{i}", series=("4300",)) for i in range(3)]
                      + [post(f"d{i}", series=("5000",)) for i in range(10)]))
    counts = sel.rare_series_counts(history)
    df = frame(post(1, title="Cobbler", series=("0343", "4300")), post(2, series=("5000",)),
               post(3, series=("9999",)))
    out = sel.weird_jobs(df, counts)
    assert list(out["usajobsControlNumber"]) == ["1", "3"]       # 10 postings is not rare; never-seen is
    assert list(out["rare_series"]) == ["4300", "9999"] and list(out["prior_year_count"]) == [3, 0]


# ── Schedule Policy/Career net ─────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "This is a Schedule Policy/Career position.",
    "As a condition of employment, this role is in Schedule P/C of the excepted service.",
    "you will be serving in a position in Schedule Policy / Career",
    "This position is in Schedule Policy-Career.",
    "Sched. P/C appointment",
    "This is a policy-influencing position.",
    "of a confidential, policy-determining character",
])
def test_spc_net_catches_the_spellings_seen(text):
    assert len(sel.spc_candidates(frame(post(1, text=text)))) == 1


@pytest.mark.parametrize("text", [
    "Exercising important policy-making, policy-determining, or other executive functions",   # SES boilerplate
    "If you are currently serving in a Schedule P/C position and previously held a competitive appointment",
])
def test_the_net_also_catches_boilerplate_for_the_llm_to_rule_out(text):
    assert len(sel.spc_candidates(frame(post(1, text=text)))) == 1


def test_the_net_ignores_unrelated_text_and_the_audit_reports_new_spellings():
    df = frame(post(1, text="Develops agency policy and career development programs."),
               post(2, text="This is a Schedule PC role."))
    assert sel.spc_candidates(df).empty
    assert [cn for cn, _ in sel.spc_audit_misses(df)] == ["2"]


# ── checks on what the LLM writes ──────────────────────────────────────────

def test_quote_check_tolerates_whitespace_case_and_curly_quotes_only():
    text = "The incumbent   serves in the Department’s Office.\nThis is a Schedule Policy/Career position."
    assert llm.quote_in("this is a schedule policy/career position", text)
    assert llm.quote_in("The incumbent serves in the Department's Office.", text)
    assert not llm.quote_in("This is a Schedule Policy/Career job.", text)
    assert not llm.quote_in("Schedule", text)       # too short to prove anything


def fake_parse(result):
    def f(model_cls, system, user, effort, max_tokens=4000):
        return model_cls(**result)
    return f


def test_spc_verdict_without_a_real_quote_is_dropped(monkeypatch):
    monkeypatch.setattr(llm, "_parse", fake_parse({"verdict": "position_is_schedule_pc",
                                                   "quote": "This position is in Schedule Policy/Career.",
                                                   "what_the_job_does": "Advises."}))
    assert llm.classify_spc("T", "A", "ctx", "The job advises the Secretary.") is None
    assert llm.classify_spc("T", "A", "ctx", "This position is in Schedule Policy/Career. Advises.").verdict \
        == "position_is_schedule_pc"


def test_numbers_reads_commas_and_decimals():
    assert llm.numbers("1,037 notices, 4.5 days, GS-15") == {"1037", "4.5", "15"}


# ── rendering ──────────────────────────────────────────────────────────────

def test_lines_link_the_posting_and_escape_markdown():
    r = post(893638600, title="IT Specialist (INFOSEC) *Direct Hire*", lo="14", hi="15")
    s = render.line(r, " — open 2 days")
    # the title is plain text; only the control number is a link (never a whole title in blue)
    assert s == ("- IT Specialist (INFOSEC) \\*Direct Hire\\*, Agency A, GS-14–15 — open 2 days · "
                 "[893638600](https://www.usajobs.gov/job/893638600)")
    assert "[IT Specialist" not in s


def test_week_label_across_months():
    import datetime as dt
    assert render.week_label(dt.date(2026, 11, 30)) == "November 30 – December 6, 2026"
    assert render.week_label(dt.date(2026, 11, 16)) == "November 16–22, 2026"


def test_collapse_counts_identical_postings_and_keeps_different_grades():
    df = frame(post(1, title="Forklift Operator Leader"), post(2, title="FORKLIFT OPERATOR LEADER "),
               post(3, title="Forklift Operator Leader", lo="5", hi="5"), post(4, title="Other"))
    out = sel.collapse(df)
    assert list(out["usajobsControlNumber"]) == ["1", "3", "4"] and list(out["copies"]) == [2, 1, 1]
    assert "(2 postings)" in render.line(out.iloc[0])


def test_audit_skips_policies_then_career_but_flags_joined_forms():
    df = frame(post(1, text="rules, regulations, and policies. Career Transition Assistance Plan"),
               post(2, text="Human Capital/ Policy & Career Programs"))
    assert [cn for cn, _ in sel.spc_audit_misses(df)] == ["2"]


def test_spc_rules():
    from usajobs_weekly import select as sel
    v, s = sel.spc_verdict("Job", "Pay. Additional information Condition of Employment: As a condition of employment for "
                           "accepting this position, you will be serving in a position in Schedule Policy/Career of the "
                           "excepted service. Next.")
    assert v == "is" and s.startswith("As a condition") and s.endswith("excepted service.")
    assert sel.spc_verdict("Job", "CONDITIONS: A s a condition, you will: B e serving in a position in Schedule "
                           "Policy/Career of the excepted service.")[0] == "is"
    assert sel.spc_verdict("Job", "This position is in the Execpted Service Schedule Policy/Career.")[0] == "is"
    assert sel.spc_verdict("Budget Analyst (Schedule Policy/Career)", "x")[0] == "is"
    assert sel.spc_verdict("Job", "has been identified as potentially meeting the requirements of Schedule "
                           "Policy/Career.")[0] == "maybe"
    for no in ["current USCIS Schedule Policy/Career employees with competitive status, and USCIS CTAP eligibles.",
               "NOTE: If you are currently serving in a Schedule P/C position and previously held a competitive appointment.",
               "Schedule Policy/Career employees are at-will employees at all times.",
               "AGENCIES MAY SEPARATE SCHEDULE C APPOINTEES IF THE CONFIDENTIAL OR POLICY-DETERMINING RELATIONSHIP ENDS."]:
        assert sel.spc_verdict("Job", no)[0] is None, no


def test_expire_before_open_is_unknown_not_negative():
    import pandas as pd
    from usajobs_weekly import select as sel
    df = pd.DataFrame([
        {"positionOpenDate": "2026-11-18", "positionCloseDate": "2026-12-02", "positionExpireDate": "2026-11-17",
         "payScale": "GS", "minimumGrade": "14", "maximumGrade": "14", "positionOpeningStatus": "Job closed",
         "usajobsControlNumber": "neg"},
        {"positionOpenDate": "2026-11-18", "positionCloseDate": "2026-11-19", "positionExpireDate": "2026-11-19",
         "payScale": "GS", "minimumGrade": "14", "maximumGrade": "14", "positionOpeningStatus": "Job closed",
         "usajobsControlNumber": "ok"},
    ])
    assert sel.open_days(df).isna().tolist() == [True, False]
    assert sel.short_window(df)["usajobsControlNumber"].tolist() == ["ok"]
    assert sel.unknown_window(df)["usajobsControlNumber"].tolist() == ["neg"]


def test_cancelled_postings_excluded_from_every_topic():
    import pandas as pd
    from usajobs_weekly import select as sel
    base = {"jobCategories": '[{"series": "2210"}]', "payScale": "GS", "minimumGrade": "15", "maximumGrade": "15",
            "positionOpenDate": "2026-11-16", "positionCloseDate": "2026-11-17", "positionExpireDate": "2026-11-17",
            "positionTitle": "IT Specialist",
            "text": "As a condition of employment for accepting this position, you will be serving in a position in "
                    "Schedule Policy/Career of the excepted service."}
    df = pd.DataFrame([{**base, "usajobsControlNumber": "live", "positionOpeningStatus": "Job closed"},
                       {**base, "usajobsControlNumber": "dead", "positionOpeningStatus": "Job canceled"}])
    assert sel.senior_tech(df)["usajobsControlNumber"].tolist() == ["live"]
    assert sel.short_window(df)["usajobsControlNumber"].tolist() == ["live"]
    assert sel.weird_jobs(df, {"2210": 1})["usajobsControlNumber"].tolist() == ["live"]
    assert sel.spc_candidates(df)["usajobsControlNumber"].tolist() == ["live"]


def test_no_agency_name_and_ungraded_senior_plan_render_cleanly(monkeypatch):
    import pandas as pd
    from usajobs_weekly import data, render
    raw = pd.DataFrame([{"usajobsControlNumber": "892981600", "positionTitle": "Chief Data Officer",
                         "hiringAgencyName": None, "hiringDepartmentName": "Department of the Air Force",
                         "payScale": "ST", "minimumGrade": "00", "maximumGrade": "00"}])
    monkeypatch.setattr(data, "_PASSES", {})
    monkeypatch.setattr(data, "_pull", lambda months, jobs: {n: raw.copy() for n in jobs})
    monkeypatch.setattr(data, "month_files", lambda: ["2026_11"])
    wk = data.load_week(__import__("datetime").date(2026, 11, 16))
    line = render.line(wk.iloc[0])
    assert "nan" not in line and "Department of the Air Force, ST" in line and "ST-0" not in line


def test_blink_judges_seniority_by_the_starting_grade():
    """2026-11-29: Blink judged GS-14 and up by the top grade only, while senior tech (5588efa) reads both ends.
    In the week of Nov 16, 2026, 892993900 (SBA IT Cybersecurity Specialist, GS-13–14, open 1 day) was listed;
    it may be filled at GS-13, so it is out now, as is a GS-7–14 ladder. A straddling band that starts at GS-14
    (NH-IV) and a senior plan stay in; so does an unknown window only when both ends are GS-14 and up."""
    df = frame(post("892993900", lo="13", hi="14", opened="2026-11-17", close="2026-11-18", expire="2026-11-18"),
               post("ladder", lo="07", hi="14", close="2026-11-17"),
               post("nh4", plan="NH", lo="04", hi="04", close="2026-11-17"),
               post("ses", plan="ES", lo="00", hi="00", close="2026-11-17"),
               post("gs15", lo="15", hi="15", close="2026-11-16"))
    assert sel.short_window(df)["usajobsControlNumber"].tolist() == ["nh4", "ses", "gs15"]
    unk = frame(post("u13", lo="13", hi="14", opened="2026-11-18", close="2026-12-02", expire="2026-11-17"),
                post("u14", lo="14", hi="15", opened="2026-11-18", close="2026-12-02", expire="2026-11-17"))
    assert sel.unknown_window(unk)["usajobsControlNumber"].tolist() == ["u14"]
