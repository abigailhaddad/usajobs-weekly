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
                                                mentions=[llm.Mention(posting=1, field="title",
                                                                      words="chief information security officer")])])
    calls = []

    def fake(model_cls, system, user, effort, max_tokens=4000):
        calls.append(user)
        return bad
    monkeypatch.setattr(llm, "_parse", fake)
    logged = []
    out = llm.synthesis("senior-tech", "digest", COUNTS, ROWS, WEEK_AGENCIES, log=logged.append)
    assert len(calls) == 2 and "numbers not in the counts: 30" in calls[1]
    assert out == llm.Opening(None, "The Coast Guard is hiring a chief information security officer.", 1)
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
            "closed_early": early, "positionOpenDate": "2026-11-16", "positionCloseDate": "2026-12-01",
            "hiringPaths": json.dumps([{"hiringPath": p} for p in paths]),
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
    assert digest.startswith("[1] Nurse | Agency A (D) | GS-14 | Denver, Colorado | 3 identical postings"
                             " | closed the day it opened (listed to close Dec 1)")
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


def test_checks_found_too_strict_in_the_first_dry_run():
    assert check("Cybersecurity leads with 1 job, at the Coast Guard.") == []           # "leads" is a verb here
    assert check("One posting is in \"Fort Meade, Maryland\".") == []                    # quoted place
    assert check("The Department of Homeland Security's posting is cybersecurity work.") == []   # possessive
    # a label named in a clause with no number makes no count claim
    assert check("There is 1 cybersecurity job, plus some systems administration.") == []


def test_a_retry_that_passes_whole_is_used(monkeypatch):
    top = llm.Sentence(text="The Coast Guard wants a chief information security officer in Washington.",
                       mentions=[llm.Mention(posting=1, field="title", words="chief information security officer"),
                                 llm.Mention(posting=1, field="location", words="Washington")])
    drafts = iter([llm.Synthesis(sentences=[llm.Sentence(text="There are 30 jobs.", mentions=[]), top]),
                   llm.Synthesis(sentences=[llm.Sentence(text="Cybersecurity and systems work.", mentions=[]), top])])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: next(drafts))
    assert llm.synthesis("senior-tech", "d", COUNTS, ROWS, WEEK_AGENCIES) == llm.Opening(
        "Cybersecurity and systems work.", top.text, 1)


def test_top_item_must_name_one_posting(monkeypatch):
    two = llm.Sentence(text="The Coast Guard wants a chief information security officer.",
                       mentions=[llm.Mention(posting=1, field="title", words="chief information security officer"),
                                 llm.Mention(posting=2, field="agency", words="Defense Information Systems Agency")])
    assert llm.top_problems(two) and llm.top_problems(llm.Sentence(text="x", mentions=[]))
    lead = llm.Sentence(text="Cybersecurity and systems work.", mentions=[])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.Synthesis(sentences=[lead, two]))
    assert llm.synthesis("senior-tech", "d", COUNTS, ROWS, WEEK_AGENCIES) == llm.Opening(lead.text, None, None)


def test_number_heavy_draft_is_rewritten_then_dropped(monkeypatch):
    from usajobs_weekly import llm
    heavy = llm.Synthesis(sentences=[llm.Sentence(text="There are 19 cybersecurity jobs and 14 data jobs.", mentions=[])])
    light = llm.Synthesis(sentences=[llm.Sentence(text="Cybersecurity jobs lead the list.", mentions=[])])
    monkeypatch.setattr(llm, "check_sentence", lambda *a, **k: [])
    seq = iter([heavy, light])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: next(seq))
    assert llm.synthesis("senior-tech", "", "19 14", [], set()) == llm.Opening("Cybersecurity jobs lead the list.", None, None)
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


def test_openings_are_a_short_lead_and_a_short_top_item(monkeypatch):
    from usajobs_weekly import llm
    long_lead = "The work spans " + "cybersecurity, data, " * 10 + "and more."
    assert llm.length_problems(long_lead, 0)
    assert llm.length_problems("A data scientist at SHAPE in Brussels will lead robotics and AI programs.", 1) == []
    assert llm.length_problems("One job; another job.", 1) == ["semicolon: one job per sentence"]


def test_no_quotation_marks_in_an_opening_or_a_note(monkeypatch):
    """The user's rule: no quotes in an email's lead or list lines; plain words instead."""
    for t in ['A data scientist will lead "robotics, autonomy, and AI programs".', "It says “lead the team”."]:
        assert "quotation marks: say it in plain words" in llm.length_problems(t, 1)
    text = "Duties Help Operates the forklift in the magazine. Requirements Help"
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.ItemNote(note='Drives a "forklift".',
                                                                      quote="Operates the forklift in the magazine."))
    assert llm.item_note("Forklift Operator", "Army", text) is None
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.ItemNote(note="Drives a forklift in an ammunition store.",
                                                                      quote="Operates the forklift in the magazine."))
    assert llm.item_note("Forklift Operator", "Army", text) == "Drives a forklift in an ammunition store."


def test_length_caps():
    from usajobs_weekly import run, synth
    assert synth.SHOW == 5 and not hasattr(run, "DUTY_MAX")   # every senior tech job gets a duty quote


def test_job_note_over_25_words_gets_one_shorter_try_then_no_line(monkeypatch):
    """2026-11-29: senior tech's one-line notes ran 30-40 words, so llm.NOTE_MAX (25) was set. 2026-11-30: three notes
    (INSCOM director, CMS cybersecurity, SANDBLASTER) were dropped at 27 words. A note that fails ONLY on length now
    gets one cheap shorter try (shorten_model), checked again; if that fails too the job is listed without a line."""
    from usajobs_weekly import render
    text = "Duties Help Leads the agency's cloud migration and security. Requirements Help"
    q = "Leads the agency's cloud migration and security."
    long_note = ("Leads the agency's move of its computer systems to cloud services, sets security rules for those "
                 "systems, manages the staff who run them, and reports progress to senior agency leaders every quarter.")
    assert len(long_note.split()) > llm.NOTE_MAX

    def fake(short):
        calls = []
        def parse(model_cls, system, user, **k):
            calls.append((model_cls.__name__, k.get("model")))
            if model_cls is llm.ShortNote:   # Haiku thinks first: 400 tokens came back empty (dry run, Nov 30)
                assert k["max_tokens"] >= 2000
            return llm.ShortNote(note=short) if model_cls is llm.ShortNote else llm.ItemNote(note=long_note, quote=q)
        return parse, calls
    parse, calls = fake("Moves the agency's computer systems to cloud services and sets their security rules.")
    monkeypatch.setattr(llm, "_parse", parse)
    assert llm.item_note("IT Specialist", "Agency", text) == \
        "Moves the agency's computer systems to cloud services and sets their security rules."
    assert calls == [("ItemNote", None), ("ShortNote", llm.SHORTEN_MODEL)]      # one shorten call, on the cheap model
    assert "16" in llm.P["note_shorten"].format(max=llm.NOTE_SHORTEN_TO)
    parse, calls = fake(long_note)                     # still too long: no line, and no third call
    monkeypatch.setattr(llm, "_parse", parse)
    assert llm.item_note("IT Specialist", "Agency", text) is None and len(calls) == 2
    parse, calls = fake("Runs cloud work for Accenture.")    # shorter but names what the posting doesn't: no line
    monkeypatch.setattr(llm, "_parse", parse)
    assert llm.item_note("IT Specialist", "Agency", text) is None
    def boom(model_cls, system, user, **k):            # the shorten call fails: no line, nothing raised
        if model_cls is llm.ShortNote:
            raise RuntimeError("api down")
        return llm.ItemNote(note=long_note, quote=q)
    monkeypatch.setattr(llm, "_parse", boom)
    assert llm.item_note("IT Specialist", "Agency", text) is None
    ok = " ".join(["word"] * (llm.NOTE_MAX - 1)) + " cloud."
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.ItemNote(note=ok, quote=q))
    assert llm.item_note("IT Specialist", "Agency", text) == ok          # exactly 25 words: kept
    r = {"usajobsControlNumber": "1", "positionTitle": "IT Specialist", "hiringAgencyName": "Agency",
         "payScale": "GS", "minimumGrade": "15", "maximumGrade": "15"}
    assert render.bullet(render.item(r, "", None)) == [f"- {render.item(r).line}"]   # listed, no note line
    assert "at most 25 words" in llm.NOTE_SYSTEM


def test_only_a_length_failure_gets_the_shorter_try(monkeypatch):
    text = "Duties Help Leads the agency's cloud migration and security. Requirements Help"
    long_bad = "Runs " + "cloud " * 30 + "work for Accenture."         # too long AND a name the posting lacks
    calls = []
    def parse(model_cls, system, user, **k):
        calls.append(model_cls.__name__)
        return llm.ItemNote(note=long_bad, quote="Leads the agency's cloud migration and security.")
    monkeypatch.setattr(llm, "_parse", parse)
    logged = []
    assert llm.item_note("IT Specialist", "Agency", text, log=logged.append) is None
    assert calls == ["ItemNote", "ItemNote"]          # written again once with the problems; never shortened
    assert "Accenture" in str(logged[0]["tries"][0]["problems"])
