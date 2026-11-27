"""Opening sentences: facts made in code, and every sentence the LLM writes checked before it is used."""
import json

import pandas as pd

from usajobs_weekly import llm, synth

ROWS = [
    {"title": "Chief Information Security Officer", "agency": "U.S. Coast Guard", "department": "Department of Homeland Security",
     "location": "Washington, District of Columbia", "text": "GS-15 Duties Help Leads the cybersecurity program. Requirements Help"},
    {"title": "Supervisory IT Specialist (SYSADMIN)", "agency": "Defense Information Systems Agency",
     "department": "Department of Defense", "location": "Fort Meade, Maryland",
     "text": "GG-14 Duties Help Runs servers. Reports to the Chief Data Officer. Requirements Help"},
]
COUNTS = "Postings: 2.\nBy kind of work: cybersecurity: 1; systems administration: 1."
WEEK_AGENCIES = {"U.S. Coast Guard", "Defense Information Systems Agency", "Federal Bureau of Investigation",
                 "Department of Homeland Security", "Department of Defense"}


def check(text, mentions=()):
    s = llm.Sentence(text=text, mentions=[llm.Mention(**m) for m in mentions])
    return llm.check_sentence(s, ROWS, COUNTS, WEEK_AGENCIES)


def test_sentences_that_pass():
    assert check("The Coast Guard is hiring a chief information security officer in Washington.") == []
    assert check("The other posting is for a supervisory IT specialist at the Defense Information Systems Agency.") == []
    assert check("Postings: 1 is cybersecurity work.") == []
    assert check("A \"Supervisory IT Specialist (SYSADMIN)\" job runs servers at Fort Meade.") == []


def test_invented_numbers_and_proportions_fail():
    assert any("numbers" in p for p in check("There are 30 cybersecurity jobs."))
    assert any("numbers" in p for p in check("There are seven cybersecurity jobs."))
    assert any("proportion" in p for p in check("Most are cybersecurity jobs."))
    # a number inside words checked against a posting is the posting's own
    assert check("One posting is graded GS-15.", [{"posting": 1, "field": "duties", "words": "GS-15"}]) == []


def test_names_not_in_the_postings_fail():
    assert any("Federal Bureau of Investigation" in p for p in check("The Federal Bureau of Investigation posted one."))
    assert any("job title" in p for p in check("There is a chief technology officer."))
    assert any("job title" in p for p in check("There is a chief AI officer."))
    # named in a posting's duties, but no posting is that job
    assert any("job title" in p for p in check("One posting is for a chief data officer."))
    # the title exists, but not at the agency the sentence names
    assert any("no chief information security officer posting" in p
               for p in check("The Defense Information Systems Agency wants a chief information security officer."))


def test_quotes_and_mentions_must_match_the_posting():
    assert any("quote" in p for p in check("One posting \"leads the agency's AI strategy\"."))
    assert any("doesn't say" in p for p in check("The Coast Guard posting is in Hawaii.",
                                                 [{"posting": 1, "field": "location", "words": "Hawaii"}]))
    assert any("isn't listed" in p for p in check("x.", [{"posting": 9, "field": "title", "words": "x"}]))


def test_style_failures():
    assert "exclamation mark" in check("The Coast Guard is hiring!")
    assert any("banned" in p for p in check("A notable posting from the Coast Guard."))
    assert any("banned" in p for p in check("You should apply to the Coast Guard."))
    assert any("own inputs" in p for p in check("The data provided shows cybersecurity work."))


def test_synthesis_regenerates_once_then_drops_what_still_fails(monkeypatch):
    bad = llm.Synthesis(sentences=[llm.Sentence(text="There are 30 cybersecurity jobs.", mentions=[]),
                                   llm.Sentence(text="The Coast Guard is hiring a chief information security officer.",
                                                mentions=[])])
    calls = []

    def fake(model_cls, system, user, effort, max_tokens=4000):
        calls.append(user)
        return bad
    monkeypatch.setattr(llm, "_parse", fake)
    logged = []
    out = llm.synthesis("senior-tech", "digest", COUNTS, ROWS, WEEK_AGENCIES, log=logged.append)
    assert len(calls) == 2 and "numbers not in the counts: 30" in calls[1]
    assert out == "The Coast Guard is hiring a chief information security officer."
    assert logged[-1]["dropped"][0]["sentence"] == "There are 30 cybersecurity jobs."


def test_synthesis_none_when_nothing_passes(monkeypatch):
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.Synthesis(
        sentences=[llm.Sentence(text="The facts provided show 30 jobs.", mentions=[])]))
    assert llm.synthesis("weird", "d", COUNTS, ROWS, WEEK_AGENCIES) is None


def test_classify_keeps_one_label_per_listed_posting(monkeypatch):
    def fake(model_cls, system, user, effort, max_tokens=4000):
        return model_cls(labels=[{"posting": 1, "kind": "cybersecurity"}, {"posting": 1, "kind": "other"},
                                 {"posting": 7, "kind": "other"}])
    monkeypatch.setattr(llm, "_parse", fake)
    labels = llm.classify("[1] A\n    Duties: x\n[2] B\n    Duties: y", ["cybersecurity", "other"], "kind")
    assert labels == {1: "cybersecurity"}


def post(cn, title, agency="Agency A", paths=("The public",), days=2, early=False, copies=1, plan="GS", hi="14"):
    return {"usajobsControlNumber": cn, "positionTitle": title, "hiringAgencyName": agency, "hiringDepartmentName": "D",
            "payScale": plan, "minimumGrade": hi, "maximumGrade": hi, "copies": copies, "open_days": days,
            "closed_early": early, "hiringPaths": json.dumps([{"hiringPath": p} for p in paths]),
            "positionLocations": json.dumps([{"positionLocationCity": "Denver", "positionLocationState": "Colorado",
                                              "positionLocationCountry": "United States"}]),
            "text": "x Remote job No Duties Help Does the work. Requirements Help y"}


def test_counts_are_made_in_code_and_add_up_with_copies():
    df = pd.DataFrame([post("1", "Nurse", paths=("Internal to an agency",), days=0, early=True, copies=3),
                       post("2", "Attorney", agency="Agency B", days=-2),
                       post("3", "Nurse Manager", paths=("Federal employees - Competitive service",), days=3)])
    counts, digest = synth.blink_facts(df, {1: "health care", 2: "legal"})
    assert "By kind of work (one label per posting): health care: 3; legal: 1; not labelled: 1." in counts
    assert "Open to the public (hiring path 'The public'): 1. Not open to the public" in counts
    assert "groups: 4. Listing the hiring path 'Internal to an agency': 3." in counts
    assert "closed the day it opened: 3" in counts and "expiration date earlier than open date: 1" in counts
    assert digest.startswith("[1] Nurse | Agency A (D) | GS-14 | Denver, Colorado | 3 identical postings")
    assert "Duties: Does the work." in digest


def test_duties_excerpt_and_locations():
    assert synth.duties("a Duties Help " + "word " * 300 + "Requirements Help b", 30).endswith(" …")
    assert synth.duties("no section here") == ""
    locs = json.dumps([{"positionLocationCity": c, "positionLocationState": None, "positionLocationCountry": "Japan"}
                       for c in ["Sasebo", "Yokosuka", "Atsugi", "Iwakuni"]])
    assert synth.locations(locs) == ["Sasebo, Japan", "Yokosuka, Japan", "Atsugi, Japan", "and 1 more locations"]


# ── worst-edited list ──────────────────────────────────────────────────────

def E(q, kind):
    return llm.EditError(quote=q, fix="fix", kind=kind)


def test_telling_errors_shown_first_and_the_rest_summarized():
    errs = [E(f"space{i}", "missing or extra space") for i in range(12)] + [
        E("under dose supervision", "wrong word"), E("[insert date]", "leftover template text"),
        E("submission..", "punctuation"), E("informaton", "misspelling")]
    shown, rest = synth.pick_errors(errs)
    assert [e.kind for e in shown[:4]] == ["wrong word", "leftover template text", "misspelling", "punctuation"]
    assert len(shown) == synth.SHOW == 5 and len(shown) + len(rest) == len(errs)
    assert synth.kind_summary(errs[:2] + errs[12:14]) == "1 wrong word, 1 leftover template text, 2 missing or extra spaces"


def test_corpus_counts_postings_not_occurrences():
    c = synth.Corpus(["a", "b", "c"], ["the probationary period period ends. period period",
                                       "Probationary  period period", "nothing"], llm.norm)
    assert c.postings_with("probationary period period") == 2
    assert c.postings_with("ab") == 0          # too short to mean anything


def test_edits_facts_name_copied_errors():
    r = pd.Series(post("9", "Clerk"))
    errs = [llm.EditError(quote="period period", fix="period", kind="grammar"),
            llm.EditError(quote="mustprovide", fix="must provide", kind="missing or extra space")]
    counts, digest = synth.edits_facts([(2, r, errs)], 5815, 1897, {"period period": 264, "mustprovide": 1})
    assert "5,815" in counts and "1,897" in counts
    assert "(copied text): 1. “period period”: 264 postings." in counts
    assert "- grammar: “period period” → period (same text in 264 postings this week)" in digest


def test_a_category_count_must_be_that_category_s_own():
    # 2 is in the counts (the total), but cybersecurity's count is 1
    assert "the count for cybersecurity is 1" in check("There are 2 cybersecurity jobs.")
    assert check("There is 1 cybersecurity job, at the Coast Guard.") == []


# ── one duty per senior tech job ───────────────────────────────────────────

PAGE = ("Summary Leads the cloud team. Duties Help As a Cloud Engineer you will: Migrates 40 mainframe applications "
        "to AWS GovCloud for the claims system. Performs other duties as assigned Requirements Help You must have "
        "experience migrating applications to AWS GovCloud for the claims system. Benefits Help ...")


def test_duty_must_be_whole_and_in_the_duties_section():
    good = "Migrates 40 mainframe applications to AWS GovCloud for the claims system."
    assert synth.duty_problem(good, PAGE) is None
    assert synth.duty_problem("Migrates 40 mainframe applications to AWS GovCloud", PAGE) == "ends mid-sentence"
    assert synth.duty_problem("applications to AWS GovCloud for the claims system.", PAGE) == "starts mid-sentence"
    assert synth.duty_problem("experience migrating applications to AWS GovCloud for the claims system.", PAGE) \
        == "not in the Duties section"   # it's in Requirements
    assert synth.duty_problem("Migrates 40 mainframe apps to AWS GovCloud for the claims system.", PAGE) \
        == "not word for word in the posting"
    assert synth.duty_problem("Migrates 40 mainframe applications.", "no sections here") == "not word for word in the posting"
    assert synth.as_posted("migrates 40 mainframe applications to aws govcloud for the claims system.", PAGE) == good


def test_pick_duties_batches_and_maps_back(monkeypatch):
    seen = []

    def fake(model_cls, system, user, effort, max_tokens=4000):
        seen.append(user)
        n = user.count("Duties:")
        return model_cls(picks=[{"posting": j, "quote": f"pick {j}"} for j in range(1, n + 1)] + [{"posting": 99, "quote": "x"}])
    monkeypatch.setattr(llm, "_parse", fake)
    items = [(f"T{i}", "" if i == 2 else f"duties {i}") for i in range(5)]
    out = llm.pick_duties(items, batch=2)
    assert len(seen) == 2 and "T2" not in "".join(seen)        # no Duties section: not sent
    assert sorted(out) == [0, 1, 3, 4] and out[3] == "pick 1"


def test_checks_found_too_strict_in_the_first_dry_run():
    assert check("Cybersecurity leads with 1 job, at the Coast Guard.") == []           # "leads" is a verb here
    assert check("One posting is in \"Fort Meade, Maryland\".") == []                    # quoted place
    assert check("The Department of Homeland Security's posting is cybersecurity work.") == []   # possessive
    # a label named in a clause with no number makes no count claim
    assert check("There is 1 cybersecurity job, plus some systems administration.") == []


def test_duty_with_its_bullet_marker_is_shown_without_it():
    page = "Duties Help Major duties: - Plans the R&D flight's research programs. - Other duties. Requirements Help You must"
    assert synth.duty_problem("- Plans the R&D flight's research programs.", "x " + page) is None
    assert synth.as_posted("- Plans the R&D flight's research programs.", "x " + page) == "Plans the R&D flight's research programs."


def test_a_retry_that_passes_whole_is_used(monkeypatch):
    drafts = iter([llm.Synthesis(sentences=[llm.Sentence(text="There are 30 jobs.", mentions=[]),
                                            llm.Sentence(text="The Coast Guard is hiring.", mentions=[])]),
                   llm.Synthesis(sentences=[llm.Sentence(text="The Coast Guard wants a chief information security officer.",
                                                         mentions=[])])])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: next(drafts))
    assert llm.synthesis("senior-tech", "d", COUNTS, ROWS, WEEK_AGENCIES) == \
        "The Coast Guard wants a chief information security officer."


def test_number_heavy_draft_is_rewritten_then_dropped(monkeypatch):
    from usajobs_weekly import llm
    heavy = llm.Synthesis(sentences=[llm.Sentence(text="There are 19 cybersecurity jobs and 14 data jobs.", mentions=[])])
    light = llm.Synthesis(sentences=[llm.Sentence(text="Cybersecurity jobs lead the list.", mentions=[])])
    monkeypatch.setattr(llm, "check_sentence", lambda *a, **k: [])
    seq = iter([heavy, light])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: next(seq))
    assert llm.synthesis("senior-tech", "", "19 14", [], set()) == "Cybersecurity jobs lead the list."
    seq2 = iter([heavy, heavy])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: next(seq2))
    assert llm.synthesis("senior-tech", "", "19 14", [], set()) is None


def test_grade_and_aircraft_designations_are_not_counted_as_numbers():
    from usajobs_weekly import llm
    assert llm.NUMBER_TOKENS.findall("a GS-14 role on the F-35 program, one of 12") == ["12"]


def test_gendered_pronoun_outside_quotes_is_rejected():
    from usajobs_weekly import llm
    assert llm.GENDERED.search("a mechanic leader is told he performs duties")
    assert not llm.GENDERED.search("the person in the job performs other duties; the shelter")


def test_openings_are_a_short_lead_and_short_bullets(monkeypatch):
    from usajobs_weekly import llm
    long_lead = "The work spans " + "cybersecurity, data, " * 10 + "and more."
    assert llm.length_problems(long_lead, 0)
    assert llm.length_problems("A data scientist at SHAPE in Brussels will lead \"robotics, autonomy, and AI programs\".", 1) == []
    assert llm.length_problems("One job; another job.", 1) == ["semicolon: one job per bullet"]
    assert llm.as_bullets(["Lead.", "One.", "Two."]) == "Lead.\n\n- One.\n- Two."
    assert llm.as_bullets(["Lead only."]) == "Lead only."


def test_length_caps():
    from usajobs_weekly import run, synth
    assert synth.SHOW == 5 and not hasattr(run, "DUTY_MAX")   # every senior tech job gets a duty quote


def test_pick_duties_asks_again_for_skipped_postings(monkeypatch):
    from usajobs_weekly import llm
    calls = []
    def fake(model, system, user, **k):
        calls.append(user)
        if len(calls) == 1:   # the batch skips the second posting
            return llm.DutyPicks(picks=[llm.DutyPick(posting=1, quote="Leads the team.")])
        return llm.DutyPicks(picks=[llm.DutyPick(posting=1, quote="Runs the network.")])
    monkeypatch.setattr(llm, "_parse", fake)
    out = llm.pick_duties([("A", "Leads the team."), ("B", "Runs the network.")])
    assert out == {0: "Leads the team.", 1: "Runs the network."} and len(calls) == 2
