"""The worst-edited screen: each kind is found, templates are separated, false alarms are left out."""
import pandas as pd

from usajobs_weekly import edits, llm

FILLER = ("The applicant must provide information about the position and the government requirements. "
          "Please submit all required documents including your resume and transcripts with the application. ")


def week(texts: dict) -> pd.DataFrame:
    grade = {"payScale": "GS", "minimumGrade": "12", "maximumGrade": "12"}
    rows = [{"usajobsControlNumber": str(i), "hiringAgencyName": "Agency A", "positionTitle": f"Job {i}",
             "text": FILLER * 3, **grade} for i in range(40)]  # enough postings that ordinary words count as common
    for cn, t in texts.items():
        rows.append({"usajobsControlNumber": cn, "hiringAgencyName": "Agency B", "positionTitle": f"Job {cn}",
                     "text": FILLER + t + " end of text.", **grade})
    return pd.DataFrame(rows)


def kinds(h, cn):
    return set(h.loc[h["usajobsControlNumber"] == cn, "kind"])


def test_each_kind_found():
    h = edits.hits(week({
        "m": "Review the informaton carefully.",            # misspelling of a common word
        "r": "You mustprovide the documents.",              # run-together
        "d": "Submit the the resume.",                      # doubled word
        "s": "See the position.Please apply today.",        # missing space
        "p": "Start date: [insert date] for this job.",     # placeholder
        "g": "Smith &amp; Jones � office.",             # garbled
    }))
    assert "misspelling" in kinds(h, "m")
    assert "run-together" in kinds(h, "r")
    assert "doubled word" in kinds(h, "d")
    assert "missing space" in kinds(h, "s")
    assert "placeholder" in kinds(h, "p")
    assert "garbled" in kinds(h, "g")


def test_false_alarms_left_out():
    h = edits.hits(week({
        "x": "Under [Title 18, U.S.C., Section 1001] you must. Visit www.opm.gov today. "
             "He said that that was fine. The rotation is coastwise.",
    }))
    assert h.loc[h["usajobsControlNumber"] == "x", "match"].tolist() == []


def test_template_errors_are_separate():
    shared = "Upon completion of your probationary period period, your employment continues."
    h = edits.hits(week({"t1": shared, "t2": shared, "t3": shared, "own": "Submit the the resume."}))
    t = h[h["match"] == "period period"]
    assert len(t) == 3 and t["template"].all()
    assert not h.loc[h["usajobsControlNumber"] == "own", "template"].any()
    wk = week({"t1": shared, "t2": shared, "t3": shared, "own": "Submit the the resume."})
    c = edits.candidates(wk, h)
    assert set(c["usajobsControlNumber"]) == {"t1", "t2", "t3", "own"}  # copied errors count like any other
    assert edits.template_errors(wk, h).iloc[0]["postings"] == 3


def test_the_same_job_posted_twice_takes_one_slot():
    """Worst-edited folds identical postings (select.collapse), like every other topic: two copies of one job
    used to fill two of the top slots."""
    wk = week({"a1": "Submit the the resume and the informaton.", "a2": "Submit the the resume and the informaton.",
               "b": "See the position.Please apply."})
    wk.loc[wk["usajobsControlNumber"] == "a2", "positionTitle"] = "JOB A1 "   # same job: title case and spacing aside
    c = edits.candidates(wk, edits.hits(wk), n=2)
    assert c["usajobsControlNumber"].tolist() == ["a1", "b"] and c["copies"].tolist() == [2, 1]


def test_last_word_skipped_as_possibly_cut_off():
    wk = week({})
    wk.loc[len(wk)] = {"usajobsControlNumber": "cut", "hiringAgencyName": "A", "positionTitle": "J",
                       "text": FILLER + "for more informaton"}
    h = edits.hits(wk)
    assert kinds(h, "cut") == set()


def test_copyedit_drops_quotes_not_in_posting(monkeypatch):
    text = "You must work under dose supervision of the foreman."
    fake = llm.Copyedit(errors=[
        llm.EditError(quote="under dose supervision", fix="under close supervision", kind="wrong word"),
        llm.EditError(quote="under dose supervison", fix="x", kind="misspelling"),         # not in posting
        llm.EditError(quote="of the foreman", fix="of the foreman", kind="grammar"),         # no change
        llm.EditError(quote="Under dose supervision", fix="under close supervision", kind="wrong word"),  # repeat
    ])
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: fake)
    out = llm.copyedit("Job", "Agency", text)
    assert [e.quote for e in out] == ["under dose supervision"]


def test_template_misspellings_and_punctuation_found():
    shared = "If selected, you mustprovide the forms by the date of submission.. Thank you."
    h = edits.hits(week({f"t{i}": shared for i in range(3)}))
    m = h[h["usajobsControlNumber"] == "t0"]
    assert {"run-together", "punctuation"} <= set(m["kind"])
    assert m["template"].all()


def test_page_text_joins_inline_tags_and_spaces_blocks():
    raw = "<p>documentation,</b><i>if</i> <i>applicabl</i>e, DD-214</p><p>Next</p><script>x.y</script>"
    assert edits.page_text(raw) == " documentation,if applicable, DD-214 Next "


def test_fragment_from_formatting_not_flagged():
    h = edits.hits(week({"f": "Preference documentation, if applicabl e, DD-214 copy."}))
    assert "misspelling" not in kinds(h, "f")


def test_email_and_url_parts_ignored():
    h = edits.hits(week({"e": "Email morgan.hogeland@va.gov or see youtu.be/abc for the video."}))
    assert h.loc[h["usajobsControlNumber"] == "e", "match"].tolist() == []


def test_gov_words_loaded():
    assert {"materiel", "worksite", "designee"} <= edits.dictionary()


def test_spc_note_about_the_passage_is_blanked(monkeypatch):
    text = "As a condition of employment for accepting this position, you will be serving in Schedule Policy/Career."
    j = llm.SPCJudgment(verdict="position_is_schedule_pc", quote=text,
                        what_the_job_does="The passage does not describe the duties.")
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: j)
    out = llm.classify_spc("Job", "Agency", text, text)
    assert out is not None and out.what_the_job_does == ""

