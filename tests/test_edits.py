"""The worst-edited screen: each kind is found, templates are separated, false alarms are left out."""
import pandas as pd

from usajobs_weekly import edits, llm

FILLER = ("The applicant must provide information about the position and the government requirements. "
          "Please submit all required documents including your resume and transcripts with the application. ")


def week(texts: dict) -> pd.DataFrame:
    rows = [{"usajobsControlNumber": str(i), "hiringAgencyName": "Agency A", "positionTitle": "Job", "text": FILLER * 3}
            for i in range(40)]  # enough postings that ordinary words count as common
    for cn, t in texts.items():
        rows.append({"usajobsControlNumber": cn, "hiringAgencyName": "Agency B", "positionTitle": "Job",
                     "text": FILLER + t + " end of text."})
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
    assert c["usajobsControlNumber"].tolist() == ["own"]  # template-only postings don't rank
    assert edits.template_errors(wk, h).iloc[0]["postings"] == 3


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


def test_meta_prose_rejected(monkeypatch):
    bad = "This week 5 postings were listed. The facts provided do not include figures from recent weeks."
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.Intro(paragraph=bad))
    assert llm.intro("X", "X: 5 this week.") is None
    good = "This week 5 postings were listed."
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: llm.Intro(paragraph=good))
    assert llm.intro("X", "X: 5 this week.") == good


def test_spc_note_about_the_passage_is_blanked(monkeypatch):
    text = "As a condition of employment for accepting this position, you will be serving in Schedule Policy/Career."
    j = llm.SPCJudgment(verdict="position_is_schedule_pc", quote=text,
                        what_the_job_does="The passage does not describe the duties.")
    monkeypatch.setattr(llm, "_parse", lambda *a, **k: j)
    out = llm.classify_spc("Job", "Agency", text, text)
    assert out is not None and out.what_the_job_does == ""


def test_postings_containing_counts_template_quotes():
    texts = edits.normalized_texts(pd.DataFrame({"text": ["a  Religions;\nspiritual b", "religions; spiritual", "x", None]}))
    assert edits.postings_containing(texts, "religions; spiritual") == 2
    assert edits.postings_containing(texts, "") == 0
