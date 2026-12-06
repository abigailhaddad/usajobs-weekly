"""The email subject (2026-12-01): the topic's name and a short subject for the top item, with no date.

    <topic name>: VA physician posting closed after 1 day

The short subject is written by a cheap model (prompts.subject, subject_model) AFTER the top item's checks, from the
top item only: its listed line (title, agency, grade, how long it was open or how many errors) and Claude's checked
sentence about it (card()). It is checked like that sentence (problems()): every number must be in the card (dates
taken out first), every name must be in the card or the posting's own text, no date, no hype words, no quotation,
question or exclamation marks, and it must fit. The first of its three options (longest first) that passes is used.

Otherwise, and always for a topic with no Claude-written text (spc) or a --no-llm run, the subject is the top item's
title and agency (fallback()), or the title alone, or the title's head; never a cut with an ellipsis or one that ends
mid-phrase. An email with no top item gets the topic's name alone. A failed call (not options the checks turn down)
is also recorded in llm.CHECK (an API failure), which holds the topic's send (2026-12-05 rule).
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from . import llm
from .render import TEXT

SUBJECT_MAX_CHARS = 70   # most inboxes show 60-70 characters on a phone (as federal-ja-documents)

# A date: a month name or its abbreviation followed by a day, a month and year, or a bare year. Month names are also
# banned on their own (prompt: no month), except "May" capitalized at no day ("May" the verb is lowercase).
_MONTHS = ("January|February|March|April|June|July|August|September|October|November|December|"
           "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec")
DATE = re.compile(r"\b(?:(?:" + _MONTHS + r"|May)\.?\s+\d{1,2}(?:,\s*\d{4})?|(?:" + _MONTHS + r")\b|(?:19|20)\d\d\b)")
WEEK = re.compile(r"\bweek of\b", re.I)

# Words a shortened subject should not end on ("... at the" reads as broken); as federal-ja-documents render.py.
DANGLING = frozenset({"a", "an", "and", "or", "of", "the", "for", "on", "in", "to", "at", "by", "with", "under",
                      "after", "from", "as", "its", "their", "while", "amid", "up"})


CALL = None   # the model call (llm._parse when None); tests/conftest.py sets one that fails, so no test calls the API


class Options(BaseModel):
    options: list[str]


def _plain(s) -> str:
    """Markdown escapes (render.esc) taken back out, whitespace collapsed."""
    return " ".join(re.sub(r"\\([*_\[\]`])", r"\1", str(s or "")).split())


def prefix(name: str) -> str:
    """The subject up to the written part (the topic's name and ': ')."""
    return TEXT["subject"].format(name=name, top="")


def room(name: str) -> int:
    """Characters left for the written part once the topic's name is in place."""
    return SUBJECT_MAX_CHARS - len(prefix(name))


def cut(s: str, n: int) -> str:
    """s cut at a word boundary to at most n characters, with no ellipsis and no dangling small word or punctuation at
    the cut. A first word longer than n is cut as is (never happens with real titles)."""
    s = " ".join(s.split())
    if len(s) <= n:
        return s
    words = s[:n + 1].rsplit(" ", 1)[0].split() if " " in s[:n + 1] else [s[:n]]
    while len(words) > 1 and (words[-1].lower().strip(",;:") in DANGLING or words[-1] in {"—", "-", "–"}):
        words.pop()
    return " ".join(words).rstrip(",;:—–-( ")


def card(it, sentence: str | None) -> str:
    """What the subject model sees, and what its numbers are checked against: the top item's listed line, field by
    field, and Claude's checked sentence about it (or the item's own note)."""
    f = it.fields or {}
    lines = [f"Job title: {_plain(f.get('title'))}", f"Agency: {_plain(f.get('agency'))}",
             f"Grade: {_plain(f.get('grade'))}"]
    extra = _plain(f.get("extra")).lstrip("—– ").strip()
    if extra:
        lines.append(f"Detail: {extra}")
    if f.get("n_copies", 1) > 1:
        lines.append(f"Copies: {f['n_copies']} postings")
    words = _plain(sentence) if sentence else _plain(it.note)
    if words:
        lines.append(f"About it: {words}")
    lines += [f"Error: {_plain(x)}" for x in it.sub]
    return "\n".join(lines)


HEAD = re.compile(r"\s*(?:\(|,|\s[-–—/]\s)")   # where a title's head ends: "Chief Nurse" in "Chief Nurse (Community Care) ..."


def fallback(it, n: int) -> str:
    """The top item's title and agency, else its title, else the title's head (before its first parenthesis, comma or
    dash) with the agency, else the head alone, at most n characters. A head still too long keeps its last words (the
    job: "Sanctions Licensing Analyst"), never a cut that ends mid-phrase ("Chief Nurse (Community Care) Detail Not")."""
    f = it.fields or {}
    title, agency = _plain(f.get("title")), _plain(f.get("agency"))
    head = HEAD.split(title, 1)[0].strip() or title
    for s in (TEXT["subject_fallback"].format(title=title, agency=agency), title,
              TEXT["subject_fallback"].format(title=head, agency=agency), head):
        if s and len(s) <= n:
            return s
    words = head.split()
    while len(words) > 1 and len(" ".join(words)) > n:
        words.pop(0)
    while len(words) > 1 and words[0].lower() in DANGLING:
        words.pop(0)
    return cut(" ".join(words), n)


COPIES = re.compile(r"(?i)\b(?:(?:two|three|four|several|multiple|\d+)\s+(?:postings|copies|announcements)|in (?:two|\d+) "
                    r"copies|posted twice|twice posted|duplicate postings?)\b")


def problems(text: str, card_text: str, posting_text: str, n: int) -> list[str]:
    """Problems with a model-written subject (empty list = fine)."""
    t = " ".join(text.split())
    out = []
    if len(t) > n:
        out.append(f"longer than {n} characters ({len(t)})")
    if DATE.search(t) or WEEK.search(t):
        out.append(f"a date: {(DATE.search(t) or WEEK.search(t)).group(0)}")
    # 2026-12-01 preview: "DOJ IT program manager posted in two copies" led with the listing's "(2 postings)" note
    # instead of what the job is (an IT program manager for the agency's foundation-model products)
    if COPIES.search(t):
        out.append(f"posting count: {COPIES.search(t).group(0)}")
    if re.search(r"[!?]", t):
        out.append("question or exclamation mark")
    if llm.QUOTE_MARK.search(t):
        out.append("quotation marks")
    if llm.HYPE.search(t) or llm.GENDERED.search(t) or llm.META.search(t):
        out.append(f"banned word: {(llm.HYPE.search(t) or llm.GENDERED.search(t) or llm.META.search(t)).group(0)}")
    allowed = llm.numbers(DATE.sub(" ", card_text))   # "listed to close Dec 5": the 5 is not a fact to reuse
    extra = (llm.numbers(t) | llm.spelled_numbers(t)) - allowed
    if extra:
        out.append(f"numbers not in the top item: {', '.join(sorted(extra))}")
    hay = card_text + " | " + posting_text
    missing = llm.names_missing(t, hay, first_acronym=True)
    # The first word is capitalized anyway, so names_missing skips it; here it must be in the top item or be a small
    # word ("Army physician ..." for a VA job is turned down).
    first = re.match(r"[A-Za-z][\w&'/\-]*", t)
    if first and first.group(0)[0].isupper() and first.group(0).lower() not in llm.GENERIC \
            and not llm._has(first.group(0), hay) and first.group(0) not in missing:
        missing.insert(0, first.group(0))
    if missing:
        out.append(f"names not in the top item: {', '.join(missing)}")
    return out


def options(card_text: str, name: str, call=None) -> list[str]:
    """One cheap call: up to three short subjects, longest first, without the prefix."""
    call = call or CALL or llm._parse
    n = room(name)
    system = llm.P["subject"].format(prefix=prefix(name), max=n, words=max(3, n // 7), short=max(20, n * 2 // 3))
    r = call(Options, system, f"TOP ITEM\n{card_text}", effort="low", max_tokens=1500,
             model=llm.CONFIG["subject_model"])
    out = []
    for o in (r.options if r else [])[:3]:
        o = " ".join(str(o or "").split())
        o = o[len(prefix(name)):].strip() if o.startswith(prefix(name).strip()) else o
        out.append(o.rstrip("."))
    return out


def choose(opts: list[str], card_text: str, posting_text: str, n: int) -> tuple[str | None, list[dict]]:
    """(the first option that passes problems(), or None; the options turned down, with reasons)."""
    turned_down = []
    for o in opts:
        if not o:
            continue
        p = problems(o, card_text, posting_text, n)
        if not p:
            return o, turned_down
        turned_down.append({"value": o, "reason": "; ".join(p)})
    return None, turned_down


def make(name: str, top, sentence: str | None, posting_text: str, write: bool, call=None, log=None) -> str:
    """The subject. top: the email's top item (render.Item) or None; write: ask the model (a topic with Claude-written
    text, and the LLM on); any failure of the call falls back to the item's title and agency."""
    if top is None:
        return name
    n = room(name)
    written, report = None, {"topic": name}
    if write:
        c = card(top, sentence)
        try:
            opts = options(c, name, call)
            written, turned_down = choose(opts, c, posting_text, n)
            report.update(subject_options=opts, subject_chosen=written, subject_turned_down=turned_down)
        except llm.CapReached:   # the spending limit stops the run (run.main), not a fallback subject
            raise
        except Exception as exc:   # the draft falls back to the title; the failure holds the send (llm.CHECK)
            report["subject_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            llm.failed("subject", exc)
    s = TEXT["subject"].format(name=name, top=written or fallback(top, n))
    if log:
        log(report | {"subject": s, "subject_fallback": written is None})
    return s
