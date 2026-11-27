"""How each topic's list is made. Shown on the topic's page on data-stories.abigailhaddad.com (from the
methods/<slug>.md files `python -m usajobs_weekly.methods` writes), not in every email: each email ends with
one line linking there. Keep these in step with select.py, edits.py and run.py; tests/test_methods.py checks
the committed files match this module.
"""
from __future__ import annotations

import sys
from pathlib import Path

SITE = "https://data-stories.abigailhaddad.com"

COMMON = ("Test postings agencies put up on USAJobs while setting up their hiring systems (\"This is a test "
          "announcement. Please do not apply.\", \"Testing USA Hire batteries\") are left out. "
          "Every posting is checked against its live usajobs.gov page before an email is saved or sent: "
          "cancelled or removed postings are taken out, and a renamed posting is listed under its current title. "
          "If more than 1 in 10 pages can't be checked, the email isn't sent. Cancelled postings are never "
          "included. The opening paragraph is written by Claude and checked in code before use: every name, "
          "place and quote must appear in the postings, any number must be one the code computed, and a "
          "sentence that fails is dropped. Data: the USAJobs Historical API and announcement pages, mirrored at "
          "huggingface.co/datasets/abigailhaddad/usajobs-scraping. Code: github.com/abigailhaddad/usajobs-weekly.")

PAY = ("Other pay systems: a grade or band counts only if its lowest GS equivalent reaches the cutoff (an "
       "AcqDemo NH-04 band, GS-14 to GS-15, counts as GS-14), from a crosswalk citing the official document for "
       "each plan (DoD acquisition and laboratory demonstration projects, NNSA, Commerce/NIST, FAA, IRS, NGA, "
       "CFPB, SEC, the courts and others; laboratories are matched by agency, since the same band letters mean "
       "different grades at different labs). TSA SV postings count by the GS equivalent the posting itself "
       "states. Pay systems with no grade equivalence (wage grades, VA Title 38, non-appropriated funds, "
       "administratively determined pay and others) count only if the bottom of the advertised annual salary "
       "is at least the 2026 GS step-1 rate for the cutoff grade in the posting's locality pay area (the "
       "lowest such rate when several locations are listed; Rest of U.S. when the location can't be placed). "
       "Postings on plans with no crosswalk entry and no stated equivalent aren't included.")

METHODS = {
    "senior-tech": (
        "Postings opened this week at GS-15 and up (top of the advertised grade range), the equivalent in "
        "another pay system, or a senior pay plan (ES, SL, ST, IE, EX), in series 2210 (IT), 1550 (computer "
        "science), 0854 (computer engineering), 1560 (data science) or 1515 (operations research). " + PAY + " "
        "Identical postings (same title, agency and grade) are listed once, with the number of copies. Under "
        "each of the first 15 jobs is one duty Claude picked from the posting's Duties section, quoted word for "
        "word and checked in code against that section."),
    "short": (
        "Postings opened this week at GS-14 and up (or the equivalent in another pay system), any hiring path, "
        "open for applications 1 day or less (closing the day it opened or the next day), counting from the open date to the posted close date or, when "
        "USAJobs shows an earlier expiration, that date (an earlier expiration is how an early closure shows "
        "up). Postings whose USAJobs expiration date is before their open date are left out: they closed "
        "early, but when is unknown. " + PAY),
    "weird": (
        "Postings opened this week in an occupational series that was posted fewer than 10 times in the 365 "
        "days before the week. The line under each job is written by Claude from the posting's duties and "
        "must come with a supporting quote found in the posting."),
    "edits": (
        "A code screen finds misspellings, run-together words, doubled words, missing spaces, leftover template "
        "text, broken punctuation and garbled characters, and ranks the week's postings by how many it finds, "
        "counting errors copied from shared templates too, since they are errors in each posting. Claude "
        "copyedits the top 10 for clear errors only, leaving out judgment calls such as comma splices, style "
        "choices and variant spellings. Every error shown is quoted word for word from the posting and found "
        "on the live usajobs.gov page, both checked in code. Each posting's count is every error Claude found; "
        "up to 5 are shown, wrong words, garbled text, leftover template text and grammar first, and the rest "
        "are counted. The last section lists the errors found in the most postings that week."),
    "titles": (
        "Code collects the week's distinct job titles (ignoring capitalization and spacing; cancelled postings "
        "left out). Claude picks the least plain ones (unexplained abbreviations, internal codes, all-caps "
        "abbreviations, jargon, titles too vague to say what the job is) and, for each, writes a plain title of "
        "at most 8 words from that posting's Duties section. Code checks the title is a real posting title "
        "and that the plain title comes with a quote found word for word in the Duties section; a pick that "
        "fails is left out. Each title links to one posting that uses it, where the agency's contact is listed."),
    "spc": (
        "Every posting that mentions Schedule Policy/Career in any spelling (P/C, Policy/Career, "
        "policy-influencing) is checked against the wording agencies use to place a position in it (\"you will "
        "be serving in a position in Schedule Policy/Career\", \"this is a Schedule Policy/Career position\", "
        "the job title) or to say it may be. These rules were written from every distinct sentence the search "
        "matched over 8 weeks (Sep 28 – Nov 22, 2026). Lines about who may apply, explanations of the schedule, "
        "Schedule C notices and SES boilerplate are left out. No LLM is used. The sentence shown is quoted from "
        "the posting and checked against the live usajobs.gov page when the email is built; a posting whose "
        "sentence has since been removed is left out."),
}


def footer(slug: str) -> str:
    return f"How this list is made, and past editions: {SITE}/{slug}/#how"


def text(slug: str) -> str:
    return METHODS[slug] + "\n\n" + COMMON + "\n"


def write(root: Path) -> list[Path]:
    out = []
    for slug in METHODS:
        p = root / "methods" / f"{slug}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text(slug), encoding="utf-8")
        out.append(p)
    return out


if __name__ == "__main__":
    for p in write(Path(sys.argv[1] if len(sys.argv) > 1 else ".")):
        print(p)
