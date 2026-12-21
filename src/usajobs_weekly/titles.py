"""Worst job titles: the week's least plain-language titles, each with a plainer version.

Code dedupes the week's titles (case and spacing ignored), so one LLM call sees every distinct title.
Claude picks the least plain ones and says why; then, for each, writes a plain title from that posting's
Duties section with a supporting quote. Code checks the picked title is a real posting title and the quote
is word for word in that posting's Duties section; anything that fails is dropped.
"""
from __future__ import annotations

import re

import pandas as pd

SHOW = 10      # titles in the email
ASK = 18       # picked by Claude, so a few can fail the checks and still leave SHOW


def norm_title(t) -> str:
    return re.sub(r"\s+", " ", str(t or "")).strip().lower()


def distinct_titles(wk: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct title (case/spacing ignored): the title as most often written, how many postings
    use it, and the first such posting (for the link, agency and duties)."""
    d = wk[~wk["positionOpeningStatus"].eq("Job canceled")].copy()
    d["_k"] = d["positionTitle"].map(norm_title)
    d = d[d["_k"] != ""]
    as_written = d.groupby("_k")["positionTitle"].agg(lambda s: s.value_counts().index[0])
    first = d.drop_duplicates("_k").set_index("_k")
    out = first.assign(positionTitle=as_written, copies=d.groupby("_k").size()).reset_index()
    return out.sort_values("_k").reset_index(drop=True)


# ── All-caps titles, shown in title case (every list but the plain-language titles section) ──────────────────────
# The user (2026-11-30): "SUPV IT SPECIALIST (PLCYPLN)", "IT PROGRAM MANAGER", "DIRECTOR OF STAFF" read as shouting in
# senior tech and Schedule Policy/Career. Only a title with no lowercase letter at all is changed. A word stays in
# capitals when it is an acronym or code: in KEEP_CAPS, has a digit, has no vowel (PLCYPLN), is a Roman numeral, or
# isn't an English word and is short (HR, SAPR) or a short word in parentheses that doesn't end like an English word
# (MCCS, but not NEUROPSYCHOLOGY). Checked by eye on a sample of the 1,193 distinct all-caps titles of Nov 16-29, 2026.
KEEP_CAPS = {"it", "ai", "us", "usa", "hr", "ic", "cio", "cto", "ciso", "cfo", "coo", "sap", "va", "dod", "gs", "md",
             "rn", "lpn", "eeo", "ems", "hvac", "sme", "nco", "dir", "ops", "tsa", "faa", "nasa", "fbi", "cbp", "ice",
             # OPM's 2210 specialty codes, written in parentheses after the title
             "plcypln", "infosec", "sysanalysis", "appsw", "os", "network", "datamgt", "inet", "sysadmin", "custspt",
             "entarch", "projmgt"}
SPELL_OUT = {"supv", "supvy", "asst", "assoc", "spec", "mgr", "admin", "tech", "coord", "sr", "jr"}  # abbreviations
SMALL = {"of", "and", "the", "for", "in", "to", "a", "an", "on", "at", "with", "or", "by", "as"}
ENGLISH_END = re.compile(r"(?:ology|ics|line|tion|ment|ing|ist|er|al)$")
ROMAN = re.compile(r"(?i)^(?:i{1,3}|iv|v|vi{1,3}|ix|x)$")


def _word(w: str, first: bool, in_parens: bool, words: set[str]) -> str:
    low = w.lower()
    bare = low.strip(".")
    if not re.search(r"[a-z]", low):
        return w
    if bare in SPELL_OUT:
        return low[:1].upper() + low[1:]
    if (bare in KEEP_CAPS or re.search(r"\d", w) or not re.search(r"[aeiou]", bare) or ROMAN.match(bare)
            or (bare not in words and (len(bare) <= 4 or (in_parens and len(bare) <= 8 and not ENGLISH_END.search(bare))))):
        return w
    if bare in SMALL and not first:
        return low
    return low[:1].upper() + low[1:]


POSTING_NUMBER = re.compile(r"\s*#\s*\d+\s*$")   # "Multimedia Specialist #5472": the Senate's own posting number


def display_title(t) -> str:
    """An all-caps title in title case, keeping acronyms and codes in capitals; any other title as written. A
    posting number at the end ("Multimedia Specialist #5472", the Senate's, Dec 7 week) is left off: the control
    number on the line is the link to the posting."""
    s = POSTING_NUMBER.sub("", str(t or "")) or str(t or "")
    if re.search(r"[a-z]", s) or not re.search(r"[A-Z]", s):
        return s
    from .edits import dictionary
    words = dictionary()
    out, depth, first = [], 0, True
    for piece in re.split(r"([A-Za-z0-9][A-Za-z0-9.&'\-]*)", s):
        if piece and re.match(r"[A-Za-z0-9]", piece):
            if re.search(r"\d", piece):          # a model or code (UH-72A, NF-02, GS-0830-12): as written
                out.append(piece)
            else:
                out.append("-".join(_word(w, first and i == 0, depth > 0, words) for i, w in enumerate(piece.split("-"))))
            first = False
        else:
            depth += piece.count("(") - piece.count(")")
            out.append(piece)
    return "".join(out)
