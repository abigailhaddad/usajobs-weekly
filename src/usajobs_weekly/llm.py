"""The two places an LLM helps, each with a check in code before anything it writes is used.

1. Schedule Policy/Career: the regex net (select.SPC_NET) finds every posting that mentions it in any
   spelling; Claude reads each one in context and says whether the job itself is Schedule P/C. Its
   verdict must come with a quote that appears word for word in the posting, or the posting is dropped.
2. Narrative: a short intro per topic and one line per item where a line helps (what a rare job is,
   what a Schedule P/C job does). Every number in the intro must be one the code computed; a one-line
   item note must come with a supporting quote from that posting. Anything that fails is left out, and
   the email goes without it.

Model: claude-opus-5-5 with structured outputs; low effort for the per-posting classification.
"""
from __future__ import annotations

import re
from typing import Literal

import anthropic
from pydantic import BaseModel

MODEL = "claude-opus-5-5"
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

_client = None


def client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def norm(s: str) -> str:
    s = (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in(quote: str, text: str, min_len: int = 20) -> bool:
    q = norm(quote).strip(' ."\'…')
    return len(q) >= min_len and q in norm(text)


def _parse(model_cls, system: str, user: str, effort: str, max_tokens: int = 4000):
    r = client().beta.messages.parse(
        model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort}, output_format=model_cls, **FALLBACK)
    if r.stop_reason == "refusal" or r.parsed_output is None:
        raise RuntimeError(f"no usable answer (stop_reason={r.stop_reason})")
    return r.parsed_output


# ── Schedule Policy/Career ────────────────────────────────────────────────

class SPCJudgment(BaseModel):
    verdict: Literal["position_is_schedule_pc", "position_may_be_schedule_pc", "eligibility_line",
                     "ses_or_duty_boilerplate", "schedule_c", "other"]
    quote: str
    what_the_job_does: str


SPC_SYSTEM = """You classify federal job announcements from USAJobs.

Schedule Policy/Career (also written Schedule P/C, Policy/Career, "policy-influencing") is an excepted-service
category created in 2025-2026 for positions of a confidential, policy-determining, policy-making or
policy-advocating character. Employees in it serve at will.

Decide whether THIS posting's position is itself in Schedule Policy/Career:
- position_is_schedule_pc: the announcement says this position is (or will be) in Schedule Policy/Career.
- position_may_be_schedule_pc: it says the position may or potentially will be, or only under a condition.
- eligibility_line: the words appear only in who may apply or what documents to submit (e.g. "if you are
  currently serving in a Schedule P/C position").
- ses_or_duty_boilerplate: the words describe executive functions or duties ("policy-making,
  policy-determining, or other executive functions", "makes policy determinations").
- schedule_c: the position is filled under the Schedule C authority (political appointees).
- other.

quote: copy the single sentence from the announcement that decides it, character for character.
what_the_job_does: one plain sentence on what the person in the job does, from the announcement's duties.
No adjectives of your own. If the announcement doesn't describe the duties, leave it empty. Never write
about the announcement, passages or text themselves."""


def classify_spc(title: str, agency: str, context: str, full_text: str) -> SPCJudgment | None:
    """Claude's verdict, or None when its quote is not in the posting (then the posting is left out)."""
    j = _parse(SPCJudgment, SPC_SYSTEM,
               f"Title: {title}\nAgency: {agency}\n\nPassages where the terms appear:\n{context}"
               f"\n\nFull announcement (for the duties):\n{full_text[:12000]}",
               effort="low", max_tokens=2000)
    if not quote_in(j.quote, full_text):
        return None
    if META.search(j.what_the_job_does or ""):
        j.what_the_job_does = ""
    return j


# ── Narrative ─────────────────────────────────────────────────────────────

class Intro(BaseModel):
    paragraph: str


INTRO_SYSTEM = """You write the opening of one section of a weekly email about federal job postings on USAJobs.

Two to three plain sentences. Say what stands out this week, compared with recent weeks when earlier
weeks are given (if none are given, don't mention other weeks at all). Use only the facts given, and
never refer to "the facts", the data you were given, or what is missing from it. Use only numbers that appear in the facts, written the same way. No adjectives like
"striking" or "notable", no advice to the reader, no exclamation marks, no closing summary."""


# Prose about the model's own inputs ("the facts provided", "the passage does not describe") is dropped.
META = re.compile(r"\b(?:facts?|passages?|provided|announcement (?:text|passages)|does not (?:describe|say|include)|"
                  r"cannot be compared|no (?:figures|data)|not (?:given|available))\b", re.I)


def numbers(s: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}


def intro(topic: str, facts: str) -> str | None:
    """A short intro, or None if it uses a number the facts don't contain."""
    p = _parse(Intro, INTRO_SYSTEM, f"Section: {topic}\n\nFacts:\n{facts}", effort="medium").paragraph.strip()
    return p if numbers(p) <= numbers(facts) and not META.search(p) else None


class ItemNote(BaseModel):
    note: str
    quote: str


NOTE_SYSTEM = """You write one short plain sentence about a single federal job posting, for readers who
have never heard of the job. Say what the person in the job actually does, from the announcement's own
duties text. No adjectives of your own, no jokes. Also give the sentence from the announcement your note
rests on, copied character for character, in quote."""


def item_note(title: str, agency: str, text: str) -> str | None:
    n = _parse(ItemNote, NOTE_SYSTEM, f"Title: {title}\nAgency: {agency}\n\nAnnouncement:\n{text[:12000]}",
               effort="low", max_tokens=1500)
    return n.note.strip() if quote_in(n.quote, text) and not META.search(n.note) else None


# ── Copyediting (worst-edited postings) ───────────────────────────────────

class EditError(BaseModel):
    quote: str          # the erroneous text with a few words around it, copied exactly
    fix: str            # the corrected text, or a short note ("sentence ends there") when nothing can replace it
    kind: Literal["misspelling", "wrong word", "grammar", "punctuation", "missing or extra space",
                  "missing or garbled text", "leftover template text"]


class Copyedit(BaseModel):
    errors: list[EditError]


COPYEDIT_SYSTEM = """You copyedit one federal job announcement from USAJobs and list its clear errors.

Count only clear errors: misspellings, wrong words ("under dose supervision" for "close"), grammar errors
("this position may requires"), broken punctuation ("submission.."), missing or extra spaces
("mustprovide", "position.Please"), sentences cut off or garbled, and template text left in ("[insert date]").

Leave out judgment calls: comma splices, style choices, variant spellings, capitalization of job titles
or programs, legal or HR terms of art, abbreviations, and anything that might be intentional. When in
doubt, leave it out. Each error once, even if it repeats.

The text was extracted from the web page, which can add a space where formatting changes inside a word
("applicabl e" was "applicable" with part in italics). Never count a space inside a word as an error.

quote: copy the error with a few words on each side, exactly as it appears, character for character,
including the mistake. fix: the corrected words, or a short note when nothing can replace it."""


def copyedit(title: str, agency: str, text: str) -> list[EditError]:
    """Clear errors whose quote is found word for word in the posting; any other is dropped."""
    r = _parse(Copyedit, COPYEDIT_SYSTEM, f"Title: {title}\nAgency: {agency}\n\nAnnouncement:\n{text[:40000]}",
               effort="medium", max_tokens=8000)
    seen, out = set(), []
    for e in r.errors:
        k = norm(e.quote)
        if k in seen or norm(e.fix) == k or not quote_in(e.quote, text, min_len=6):
            continue
        seen.add(k)
        out.append(e)
    return out
