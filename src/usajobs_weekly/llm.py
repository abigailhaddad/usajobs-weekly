"""Where an LLM helps, each with a check in code before anything it writes is used.

1. Schedule Policy/Career verdicts (classify_spc; run.py now decides these by rule and doesn't call it).
2. Opening per topic (synthesis): a short lead and one top item. Every sentence is checked
   in code: numbers must be counts synth.py computed (category counts come from classify's per-posting
   labels, counted in code); every title, agency or place named must be found in the postings; every
   quote must be word for word from a posting; no prose about its own inputs, no hype words, no advice,
   no exclamation marks. A failing draft is regenerated once; sentences that still fail are dropped.
3. One line per weird job (item_note), with a supporting quote from that posting.
4. Copyediting the worst-edited postings (copyedit): every error quoted word for word from the posting.

Model, prompts and label sets: prompts.yaml. Structured outputs; low effort for the per-posting classification.

Spend limit (Abigail, Dec 1, 2026): a run (every topic in one usajobs-weekly command) may spend at most
cap_usd_per_run (prompts.yaml; --cap for one run). Before each call, _parse estimates its worst case (the prompt at 3
characters a token, plus max_tokens of output) and refuses if that could take the run past the limit; after it, the
real cost from the response's usage is added up. Either way CapReached is raised: run.main builds every topic before
it writes or sends any, so it stops before anything is drafted, sent, posted or saved, and exits 4; the workflow step
fails and the notify job opens an issue. No partial email.

What holds a topic's send (rule revised 2026-12-05, topic-mail 0.6.0): a call that fails after the client's retries
(an outage, an overload, a key out of credit), a missing key, a whole source that can't be read. Most calls raise out
of _parse and stop the run before anything is sent; the ones that fall back instead (the note-shortening retry here,
the subject in subject.py) record the failure with failed(), in CHECK, the topic_mail.LLMCheck of the topic being
built (run.build sets it), and run.main passes it to send(), which saves a draft instead of sending.
What doesn't hold: one posting that breaks on the usajobs.gov side (its live page won't fetch: item_failed) or one
posting the model refuses or gives no usable answer for (NoUsableAnswer, recorded with refused()). Those postings are
left out or listed without a line, as before, and logged in the run's llm_checks (LLMCheck.notes). They hold only
when more than half of the postings the topic tried to read fail (items() is the denominator, set by each topic).
A note the pipeline's own checks reject is not a failure.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal, NamedTuple

import yaml

from pydantic import BaseModel, create_model

CONFIG = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text(encoding="utf-8"))
P = CONFIG["prompts"]
MODEL = CONFIG["model"]
SHORTEN_MODEL = CONFIG["shorten_model"]
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
# USD per million tokens (input, output) by model (prompts.yaml price_per_mtok)
PRICES = {m: (float(v[0]), float(v[1])) for m, v in CONFIG["price_per_mtok"].items()}
CAP_USD = float(CONFIG["cap_usd_per_run"])
CHARS_PER_TOKEN = 3   # for the up-front estimate; English prose runs about 4, so 3 overestimates the input


class CapReached(RuntimeError):
    """The run's Claude spending limit (cap_usd_per_run, or --cap) was reached, or the next call could pass it."""


def price(model: str) -> tuple[float, float]:
    """A model with no price stops the run before the call: its cost could not be counted against the limit."""
    if model not in PRICES:
        raise CapReached(f"no price for model {model!r} in prompts.yaml price_per_mtok, so its cost can't be counted")
    return PRICES[model]


class Ledger:
    """What this run's Claude calls cost so far, against its limit. run.main starts a new one for each run."""

    def __init__(self, cap: float = CAP_USD):
        self.cap, self.usd, self.calls, self.tokens_in, self.tokens_out = float(cap), 0.0, 0, 0, 0

    def check(self, model: str, chars: int, max_tokens: int, what: str) -> None:
        """Refuse up front: raise if the call's worst case could take the run past the cap."""
        pin, pout = price(model)
        est = (math.ceil(chars / CHARS_PER_TOKEN) * pin + max_tokens * pout) / 1e6
        if self.usd + est > self.cap:
            raise CapReached(f"{what}: the next call (worst case ${est:.3f}) could take Claude spend from "
                             f"${self.usd:.3f} past the run's limit ${self.cap:.2f}")

    def add(self, model: str, usage, what: str) -> None:
        """Add what a call really cost (cache reads and writes at the full input price); raise past the cap."""
        pin, pout = price(model)
        tin = sum(int(getattr(usage, k, 0) or 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                            "cache_creation_input_tokens"))
        tout = int(getattr(usage, "output_tokens", 0) or 0)
        self.usd += (tin * pin + tout * pout) / 1e6
        self.calls += 1
        self.tokens_in += tin
        self.tokens_out += tout
        if self.usd > self.cap:
            raise CapReached(f"{what}: Claude spend ${self.usd:.3f} passed the run's limit ${self.cap:.2f} "
                             f"after {self.calls} calls")

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.tokens_in, "output_tokens": self.tokens_out,
                "usd": round(self.usd, 4), "cap_usd": self.cap}


LEDGER = Ledger()
CHECK = None   # the topic being built's topic_mail.LLMCheck (run.build sets it); None outside a run


def failed(what: str, exc) -> None:
    """Record an API call that failed after its retries and that the caller falls back from, so the topic's send is
    held (CHECK; no-op outside a run)."""
    if CHECK is not None:
        CHECK.failed(what, exc)


def item_failed(what: str, why) -> None:
    """One posting that broke on the usajobs.gov side (its live page won't fetch): logged; holds only past half of
    items() (no-op outside a run)."""
    if CHECK is not None:
        CHECK.item_failed(what, why)


def refused(what: str, why) -> None:
    """One posting the model refused or gave no usable answer for: counts as an item failure, not an API failure."""
    if CHECK is not None:
        CHECK.refused(what, str(why))


def items(n: int) -> None:
    """Add n postings the topic being built tried to read: the denominator for item_failed and refused."""
    if CHECK is not None:
        CHECK.items(n)


class NoUsableAnswer(RuntimeError):
    """The call worked but the model refused, or returned nothing that parses. For one posting that is a refusal
    (refused()); a call that covers a whole topic (synthesis, classify, bad_titles) still stops the run."""

_client = None


def client():
    global _client
    if _client is None:
        from topic_mail import anthropic_client   # retries overloads and rate limits for minutes (waits 2 to 120 s)
        _client = anthropic_client()
    return _client


def norm(s: str) -> str:
    s = (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in(quote: str, text: str, min_len: int = 20) -> bool:
    q = norm(quote).strip(' ."\'…')
    return len(q) >= min_len and q in norm(text)


def _parse(model_cls, system: str, user: str, effort: str, max_tokens: int = 4000, model: str | None = None):
    m, what = model or MODEL, model_cls.__name__
    LEDGER.check(m, len(system) + len(user), max_tokens, what)   # CapReached: no call
    # Server-side fallback is for the main model; Haiku has none, so the cheap shorten call goes without it.
    r = client().beta.messages.parse(
        model=m, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort}, output_format=model_cls, **({} if model else FALLBACK))
    LEDGER.add(m, r.usage, what)                                 # CapReached once the run's total passes the limit
    if r.stop_reason == "refusal" or r.parsed_output is None:
        raise NoUsableAnswer(f"no usable answer (stop_reason={r.stop_reason})")
    if CHECK is not None:
        CHECK.ok()
    return r.parsed_output


# ── Schedule Policy/Career ────────────────────────────────────────────────

class SPCJudgment(BaseModel):
    verdict: Literal["position_is_schedule_pc", "position_may_be_schedule_pc", "eligibility_line",
                     "ses_or_duty_boilerplate", "schedule_c", "other"]
    quote: str
    what_the_job_does: str


SPC_SYSTEM = P["spc_unused"]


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

# Prose about the model's own inputs ("the facts provided", "the passage does not describe") is dropped.
META = re.compile(r"\b(?:facts?|passages?|provided|announcement (?:text|passages)|does not (?:describe|say|include)|"
                  r"cannot be compared|no (?:figures|data)|not (?:given|available)|digest|"
                  r"the (?-i:data)(?!\s+(?:science|scientists?|analytics|strategy|division|branch|office|management|"
                  r"engineering|architecture|platform|systems?|governance|teams?)))\b", re.I)


def numbers(s: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}


_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
          "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
NUMBER_WORDS = {w: str(i) for i, w in enumerate(_WORDS)} | {"thirty": "30", "forty": "40", "fifty": "50",
                                                              "dozen": "12", "dozens": "12+", "hundred": "100"}
NUMBER_WORD = re.compile(r"\b(?:" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b", re.I)
# Proportions are counts too, and the code can't check them: "most", "half", "nearly all", "every", "none".
PROPORTION = re.compile(r"\b(?:most|majority|minority|half|a third|a quarter|two-thirds|nearly all|almost all|"
                        r"every|none|no other)\b", re.I)


def spelled_numbers(s: str) -> set[str]:
    """Digits for number words, except "one", which reads as "a" ("one posting asks for")."""
    return {NUMBER_WORDS[w.lower()] for w in NUMBER_WORD.findall(s) if w.lower() != "one"}


# ── Labels for counting (category counts come from code, never from prose) ──

def classify(postings: str, kinds: list[str], what: str) -> dict[int, str]:
    """{posting number: label} for a numbered digest, each label from `kinds`. Numbers that aren't in the
    digest and repeats are ignored; a posting left out is counted as "not labelled" by synth."""
    K = Literal[tuple(kinds)]
    Label = create_model("Label", posting=(int, ...), kind=(K, ...))
    Labels = create_model("Labels", labels=(list[Label], ...))
    n = len(re.findall(r"^\[(\d+)\]", postings, re.M))
    r = _parse(Labels, CLASSIFY_SYSTEM.format(what=what, kinds="\n".join(f"- {k}" for k in kinds)),
               f"Postings:\n{postings}", effort="low", max_tokens=8000)
    out = {}
    for x in r.labels:
        if 1 <= x.posting <= n and x.posting not in out:
            out[x.posting] = x.kind
    return out


CLASSIFY_SYSTEM = P["classify"]


# ── Opening sentences ─────────────────────────────────────────────────────

class Mention(BaseModel):
    posting: int
    field: Literal["title", "agency", "location", "duties"]
    words: str


class Sentence(BaseModel):
    text: str
    mentions: list[Mention]


class Synthesis(BaseModel):
    sentences: list[Sentence]


SYNTH_SYSTEM = P["opening"]

VOICE = P["voice"]
VOICES = {k: VOICE + (" " + x if x else "") for k, x in P["voice_extra"].items()}

GUIDES = dict(P["guides"])

MAX_NUMBERS = 1
# Digits only: the sentence checks already reject spelled-out numbers that aren't in the counts.
NUMBER_TOKENS = re.compile(r"(?<![\w.\-])\d[\d,]*(?:\.\d+)?(?![\w])")  # not "GS-14" or "F-35"

GENDERED = re.compile(r"\b(?:he|she|him|her|his|hers|himself|herself)\b", re.I)

HYPE = re.compile(r"\b(?:striking(?:ly)?|notabl[ey]|remarkabl[ey]|interesting(?:ly)?|fascinating|surprising(?:ly)?|"
                  r"impressive|intriguing|stunning|incredibl[ey]|amazing|dramatic(?:ally)?|exciting|standout|"
                  r"eye-catching|crucial|vital|unprecedented|delv(?:e|es|ing)|tapestry|pivotal|robust|seamless(?:ly)?|"
                  r"leverag(?:e|es|ed|ing)|underscor(?:e|es|ed|ing)|testament|transformative|game-changer|"
                  r"cutting-edge|holistic|synergy|empower(?:s|ed|ing)?|unlock(?:s|ed|ing)?|showcas(?:e|es|ed|ing)|"
                  r"highlighting|paving the way|you|your|should|worth|consider|don't miss|squared with)\b",
                  re.I)
# A span "from X to Y" across names (agencies, places): filler that says nothing about the jobs (the user, 2026-11-30:
# "from the Veterans Health Administration to the National Nuclear Security Administration").
SPAN = re.compile(r"\bfrom\s+(?:the\s+)?[A-Z][\w.'&\-]*(?:\s+(?:of|and|the|for|on|[A-Z][\w.'&\-]*))*\s+to\s+(?:the\s+)?[A-Z]")
QUOTED = re.compile(r"[\"“]([^\"”]+)[\"”]")
CAPS = re.compile(r"[A-Z][\w&'./\-]*(?:\s+(?:(?:of|and|the|for|&|on|in|de)\s+)*[A-Z][\w&'./\-]*)*")
CONNECTORS = {"of", "and", "the", "for", "&", "on", "in", "de"}   # the lowercase words CAPS lets inside a name
ALWAYS_OK = {"usajobs", "gs", "january", "february", "march", "april", "may", "june", "july", "august",
             "september", "october", "november", "december"}


# Job titles written in lowercase ("a chief data officer") escape the proper-name check, so any phrase ending in
# one of these nouns must be found in the postings' titles, all but its generic leading words.
ROLE = re.compile(r"\b(?:officers?|directors?|chiefs?|managers?|specialists?|engineers?|analysts?|architects?|"
                  r"scientists?|administrators?|developers?|advis[oe]rs?|planners?|technologists?|"
                  r"operators?|technicians?|investigators?|inspectors?|attorneys?|counsel|assistants?|"
                  r"coordinators?|supervisors?|leaders?|repairers?|workers?|mechanics?|pathologists?|"
                  r"physicians?|nurses?|psychologists?|auditors?|accountants?|economists?|statisticians?|"
                  r"curators?|historians?|geologists?|biologists?|chemists?|physicists?|pilots?|sandblasters?|"
                  r"electricians?|translators?|interpreters?|instructors?|educators?|librarians?|archivists?|"
                  r"designers?|testers?|programmers?|executives?|deputy|deputies)\b", re.I)
GENERIC = {"a", "an", "the", "and", "or", "of", "for", "in", "at", "to", "with", "as", "its", "their", "his", "her",
           "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "several", "some", "other",
           "another", "more", "many", "few", "new", "senior", "single", "each", "both", "these", "those", "this",
           "that", "same", "own", "also", "who", "which", "is", "are", "was", "were", "be", "by", "on", "from"}


LEADS_IN = {"include", "includes", "wants", "seeks", "needs", "lists", "like", "such", "than", "plus", "among",
            "has", "have", "had", "hire", "hires", "post", "posts", "fill", "fills", "add", "adds", "name", "names"}


def _role_ok(words: list[str], titles: str) -> str | None:
    """words: up to 4 words then the role noun. Finds the longest ending that is in a title (singular or plural);
    the word just before it must be one that can't be part of a title ("a", "two", "includes", "hiring"), or the
    phrase could be a title no posting has ("chief AI officer" when the titles only have "officer")."""
    for i in range(len(words)):
        suffix = words[i:]
        forms = {" ".join(suffix), " ".join(suffix[:-1] + [re.sub(r"(?<=[a-z])s$", "", suffix[-1])])}
        found = [f for f in forms if _has(f, titles)]
        if found:
            prev = words[i - 1].lower() if i else ""
            ok = (not prev or prev in GENERIC or prev in LEADS_IN or prev.isdigit()
                  or (prev.islower() and prev.endswith(("ing", "ed")) and not _has(prev, titles)))
            return found[0] if ok else None
    return None


def short_names(name: str) -> set[str]:
    """"U.S. Coast Guard" -> {"U.S. Coast Guard", "Coast Guard"}; "Department of the Navy" -> also "Navy"."""
    out = {name}
    for pre in ("U.S. ", "US ", "United States ", "Department of the ", "Department of "):
        if name.startswith(pre) and len(name) - len(pre) >= 4:
            out.add(name[len(pre):])
    return out


def _has(phrase: str, text: str) -> bool:
    """Whole-word, case-insensitive containment after normalizing quotes and whitespace."""
    p = norm(phrase).strip(' ."\'…,;:()')
    return bool(p) and re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", norm(text)) is not None


def check_sentence(s: Sentence, rows: list[dict], counts: str, agencies_in_week: set[str],
                   extra_quotes: tuple[str, ...] = ()) -> list[str]:
    """Problems with one sentence; empty means it may be used. rows: the topic's postings, digest order,
    each with title, agency, department, location, text."""
    t = s.text.strip()
    problems = []
    if "!" in t:
        problems.append("exclamation mark")
    if META.search(t):
        problems.append("refers to its own inputs")
    if SPAN.search(t):
        problems.append(f"a from ... to ... span instead of saying what the jobs are: {SPAN.search(t).group(0)}")
    quotes = QUOTED.findall(t)
    allq = " | ".join(" | ".join((r["title"], r["agency"], r["department"], r["location"], r["text"])) for r in rows)
    for q in quotes:
        if not (_has(q, allq) or any(norm(q).strip(' .,') == norm(x).strip(' .,') for x in extra_quotes)):
            problems.append(f"quote not in the postings: {q}")
    bare = QUOTED.sub(" ", t)
    if HYPE.search(bare):
        problems.append(f"banned word: {HYPE.search(bare).group(0)}")
    if GENDERED.search(bare):   # outside quotes: nothing tells us who will hold the job
        problems.append(f"gendered pronoun for an applicant or employee: {GENDERED.search(bare).group(0)}")
    covered = []
    for m in s.mentions:
        if not 1 <= m.posting <= len(rows):
            problems.append(f"mention of posting {m.posting}, which isn't listed")
            continue
        r = rows[m.posting - 1]
        field = {"title": r["title"], "agency": r["agency"] + " | " + r["department"],
                 "location": r["location"], "duties": r["text"]}[m.field]
        if not _has(m.words, t):
            problems.append(f"mention not in the sentence: {m.words}")
        elif not _has(m.words, field):
            problems.append(f"{m.field} of posting {m.posting} doesn't say: {m.words}")
        else:
            covered.append(m.words)
    # Numbers must be counts from code, or sit inside words checked against a posting.
    rest = bare
    for w in covered:
        rest = re.sub(re.escape(w), " ", rest, flags=re.I)
    extra = (numbers(rest) | spelled_numbers(rest)) - numbers(counts)
    # A labelled count ("cybersecurity: 17", "U.S. Coast Guard: 4") named in a clause that has a number must
    # come with its own number. Kind labels also match by a distinctive word ("cybersecurity" for "IT and
    # cybersecurity"). A clause naming a label with no number makes no count claim.
    pairs = [(name.strip(), n, [name.strip()])
             for name, n in re.findall(r"(?:^|[:;.] )([A-Za-z][^:;.\n]{2,80}?): ([\d,]+)\b", counts, re.M)]
    kinds = re.search(r"^By kind of work[^:]*: (.*)$", counts, re.M)
    for name, n in re.findall(r"([^:;]+): ([\d,]+)", kinds.group(1) if kinds else ""):
        name = name.strip()
        pairs.append((name, n, [w for w in re.findall(r"[a-z]{5,}", name.lower()) if w not in GENERIC] or [name]))
    for clause in re.split(r"[;,]\s|\.\s", rest):
        said = numbers(clause) | spelled_numbers(clause)
        if not said:
            continue
        for name, n, keys in pairs:
            msg = f"the count for {name} is {n}"
            if name.lower() not in ("other", "not labelled", "postings") and any(_has(k, clause) for k in keys) \
                    and n.replace(",", "") not in said and msg not in problems:
                problems.append(msg)
    if PROPORTION.search(rest):
        problems.append(f"proportion the code doesn't compute: {PROPORTION.search(rest).group(0)}")
    if extra:
        problems.append(f"numbers not in the counts: {', '.join(sorted(extra))}")
    # Any agency named must be the agency of a posting in this topic, not just any agency.
    mine = {norm(r["agency"]) for r in rows} | {norm(r["department"]) for r in rows}
    for a in agencies_in_week:
        if _has(a, rest) and not any(_has(a, x) for x in mine):
            problems.append(f"agency with no posting here: {a}")
    # Every other proper name or acronym must be found in these postings.
    corpus = " ".join(" ".join((r["title"], r["agency"], r["department"], r["location"], r["text"])) for r in rows)
    corpus += " | " + " | ".join(extra_quotes)   # edits: the corrections shown in the list
    for m in CAPS.finditer(rest):
        ph = re.sub(r"['’]s$", "", m.group(0).strip(".'"))
        words = ph.split()
        if m.start() == len(rest) - len(rest.lstrip()):     # first word of the sentence may just be capitalized
            words = words[1:]
        ph = " ".join(words).strip(".'")
        if ph and norm(ph) not in ALWAYS_OK and not _has(ph, corpus):
            problems.append(f"name not found in these postings: {ph}")
    titles = " | ".join(r["title"] for r in rows)   # a role must be a posting's title, not just named in its duties
    toks, roles = list(re.finditer(r"[A-Za-z][\w&'/\-]*", rest)), []
    for j, tk in enumerate(toks):
        if ROLE.fullmatch(tk.group(0)):
            nxt = toks[j + 1] if j + 1 < len(toks) else None
            if nxt and rest[tk.end():nxt.start()] == " " and nxt.group(0).lower() not in GENERIC:
                continue  # a modifier ("chief" in "chief data officer"); the noun at the end is checked
            words = [x.group(0) for x in toks[max(0, j - 4): j + 1]]
            role = _role_ok(words, titles)
            if not role:
                problems.append(f"job title not found in these postings: {' '.join(words)}")
            else:
                roles.append(role)
    # One agency and a title in the same sentence: some posting must be that title at that agency.
    named = {a for r in rows for x in (r["agency"], r["department"]) if x for a in short_names(x) if _has(a, rest)}
    named = {a for a in named if not any(a != b and _has(a, b) for b in named)}   # "Navy" inside "Department of the Navy"
    if len(named) == 1:
        a = next(iter(named))
        for role in roles:
            if not any(_has(role, r["title"]) and (_has(a, r["agency"]) or _has(a, r["department"])) for r in rows):
                problems.append(f"no {role} posting at {a}")
    return problems


LEAD_MAX, BULLET_MAX = 22, 32   # words; a little slack over what the prompt asks


def length_problems(t: str, i: int) -> list[str]:
    """The user found paragraphs a wall of text: a short lead, then a short top item."""
    out, n = [], len(t.split())
    limit = LEAD_MAX if i == 0 else BULLET_MAX
    if n > limit:
        out.append(f"too long for a {'lead line' if i == 0 else 'top item'} ({n} words; at most {limit})")
    if QUOTE_MARK.search(t):     # the user's rule: no quotes in an email's lead or list lines, plain words instead
        out.append("quotation marks: say it in plain words")
    if ";" in t:
        out.append("semicolon: one job per sentence")
    return out


QUOTE_MARK = re.compile(r"[\"“”]")


class Opening(NamedTuple):
    """What synthesis returns: the lead line, the top item's sentence, and the top item's posting (its digest
    number, from 1). Any part may be None when it failed the checks."""
    lead: str | None
    top: str | None
    top_posting: int | None


# How long a posting was open, as the list line writes it (text closed_same_day, closed_after, open_for). The top item
# sits above that line, so it never repeats it: Claude once stitched that phrase into the middle of its sentence
# (the Dec 1, 2026 Army National Guard top item; tests/test_edition_summaries.py has the text), and no check read the
# sentence as a sentence.
WINDOW = re.compile(r"\bclosed (?:the (?:same )?day it opened|same day|after \d+ days?|within \d+ days?|early)\b"
                    r"|\b(?:was |were )?open(?:ed)? (?:for )?(?:only )?(?:\d+|one|two) days?\b", re.I)


def top_problems(s: Sentence) -> list[str]:
    """The top item is about one posting: it needs a mention, and every mention names that posting; and it doesn't
    say how long the posting was open (the line above it does)."""
    ps = {m.posting for m in s.mentions}
    out = [] if len(ps) == 1 else ["top item must name exactly one posting in its mentions"]
    if WINDOW.search(s.text):
        out.append(f"says how long the posting was open ({WINDOW.search(s.text).group(0)}); the list line above it does")
    return out


def synthesis(key: str, digest: str, counts: str, rows: list[dict], agencies_in_week: set[str],
              extra_quotes: tuple[str, ...] = (), log=None) -> Opening | None:
    """A lead line and one top item (a sentence about one posting), every sentence checked in code. A draft with any
    failing sentence is regenerated once with the problems listed; failing sentences of the final draft are dropped
    (and logged). None if nothing passes."""
    user = f"Section: {key}\n\nCounts:\n{counts}\n\nPostings:\n{digest}"
    best, report, merged = None, [], {}
    for attempt in (1, 2):
        r = _parse(Synthesis, SYNTH_SYSTEM.format(guide=GUIDES[key], voice=VOICES[key]), user, effort="medium", max_tokens=4000)
        sents = r.sentences[:2]
        checked = [(s, check_sentence(s, rows, counts, agencies_in_week, extra_quotes) + length_problems(s.text, i)
                    + (top_problems(s) if i == 1 else [])) for i, s in enumerate(sents)]
        ok = {i: s for i, (s, p) in enumerate(checked) if not p}
        bad = [{"sentence": s.text, "problems": p} for s, p in checked if p]
        if len(sents) < 2:
            bad.append({"sentence": "(none)", "problems": ["write two sentences: the lead, then the top item"]})
        n_nums = len(NUMBER_TOKENS.findall(" ".join(s.text for s in ok.values())))
        if n_nums > MAX_NUMBERS:     # the user asked for fewer numbers: more than one sends the draft back
            bad.append({"sentence": " ".join(s.text for s in ok.values()),
                        "problems": [f"{n_nums} numbers; use at most {MAX_NUMBERS}"]})
            ok = {}                  # a number-heavy draft is never used, even in part
        report.append({"topic": key, "attempt": attempt, "kept": [s.text for s in ok.values()], "dropped": bad})
        if best is None or len(ok) > len(best):
            best = ok
        merged.update(ok)            # each position's latest passing sentence, across both drafts
        if not bad:
            break
        user += ("\n\nAn earlier draft had sentences that failed these checks; write it again without them:\n"
                 + "\n".join(f"- {b['sentence']} ({'; '.join(b['problems'])})" for b in bad))
    # A lead that passed in one draft and a top item that passed in the other are both used (dry run, Nov 16: the
    # first draft kept only its top item, the second only its lead, and the email went out with no lead). Each
    # sentence was checked on its own; the number limit is checked again on the pair.
    if len(merged) > len(best or {}) and len(NUMBER_TOKENS.findall(" ".join(s.text for s in merged.values()))) <= MAX_NUMBERS:
        best = merged
        report.append({"topic": key, "combined": [s.text for s in merged.values()]})
    if log:
        for x in report:
            log(x)
    if not best:
        return None
    top = best.get(1)
    return Opening(best[0].text.strip() if 0 in best else None, top.text.strip() if top else None,
                   top.mentions[0].posting if top else None)


class ItemNote(BaseModel):
    note: str
    quote: str


class ShortNote(BaseModel):
    note: str


NOTE_SYSTEM = P["job_note"]
NOTE_MAX = 25   # words, as the prompt asks; like the other topics' one-line "what it does"
NOTE_SHORTEN_TO = 16   # what a too-long note's one retry asks for: well under NOTE_MAX (Haiku can't count words)
TOO_LONG = "longer than"


def _department_form(ph: str, corpus: str) -> bool:
    """"Interior Department" for "Department of the Interior", "Energy Department" for "Department of Energy"."""
    m = re.fullmatch(r"(.+?) Department", ph)
    return bool(m) and any(_has(f"Department of {x}{m.group(1)}", corpus) for x in ("", "the "))


def _name_ok(ph: str, corpus: str) -> bool:
    """A name from a note is in the posting: as written, without a possessive ("Army's Pacific" as "Army Pacific"), as
    "X Department", or as "X's Y" where X and Y are each in the posting and Y is itself a name of two words or more
    ("Coast Guard's Communications Program Division"). A one-word Y must come with X as the posting writes them:
    "Air Force's Central" is not Air Forces Central."""
    if _has(ph, corpus) or _has(ph.replace("'s ", " ").replace("’s ", " "), corpus) or _department_form(ph, corpus):
        return True
    m = re.fullmatch(r"(.+?)['’]s (.+)", ph)
    return bool(m) and len(m.group(2).split()) >= 2 and _name_ok(m.group(1), corpus) and _name_ok(m.group(2), corpus)


def names_missing(t: str, corpus: str, first_acronym: bool = False) -> list[str]:
    """Each name in t (a capitalized phrase) that corpus doesn't have as written (_name_ok). The first word of t may
    just be capitalized, so it is skipped, unless first_acronym and it is an acronym ("VA physician ...": the
    subject line, 2026-12-01). Used for job notes and the subject line."""
    out = []
    for m in CAPS.finditer(t):
        words = m.group(0).strip(".'").split()
        if m.start() == len(t) - len(t.lstrip()) and words and not (first_acronym and re.fullmatch(r"[A-Z&]{2,}", words[0])):
            words = words[1:]
        # skipping the first word can leave a connector in front ("Leads the Command and Control" -> "the Command and
        # Control"), which the posting need not have: DISA's "Chief, Command and Control (C2) and Intel Division"
        # (895754700, senior-tech Dec 7 week) lost its note over the "the"
        while words and words[0].lower() in CONNECTORS:
            words = words[1:]
        ph = re.sub(r"['’]s$", "", " ".join(words).strip(".'"))
        # a place joined on ("U.S. Coast Guard in Washington"): each side is its own name
        for part in re.split(r"\s+(?:in|on)\s+", ph):
            if not part or norm(part) in ALWAYS_OK or _name_ok(part, corpus):
                continue
            # an acronym run on to a name ("Forest Service IT"): the acronym and the rest are each checked
            words = part.split()
            caps = [w for w in words if re.fullmatch(r"[A-Z&]{2,}", w)]
            rest = " ".join(w for w in words if w not in caps)
            if caps and all(_has(w, corpus) for w in caps) and (not rest or _name_ok(rest, corpus)):
                continue
            out.append(part)
    return out


def note_problems(note: str, quote: str, title: str, agency: str, text: str) -> list[str]:
    """Problems with a one-line job note; empty means it may be used. Every name in it (a capitalized phrase after the
    first word) must be in the posting as written: a note once called Air Forces Central (AFCENT) "the Air Force's
    Central command" (2026-11-30)."""
    t = note.strip()
    out = []
    if not quote_in(quote, text):
        out.append("its supporting quote is not in the posting")
    if META.search(t):
        out.append("refers to its own inputs")
    if QUOTE_MARK.search(t):
        out.append("quotation marks")
    out += [f"name not in the posting as written: {x}" for x in names_missing(t, f"{title} | {agency} | {text}")]
    if len(t.split()) > NOTE_MAX:
        out.append(f"{TOO_LONG} {NOTE_MAX} words ({len(t.split())})")
    return out


def only_too_long(problems: list[str]) -> bool:
    return bool(problems) and all(p.startswith(TOO_LONG) for p in problems)


def shorten_note(note: str) -> str:
    """One cheap call (shorten_model) for a note whose only problem is its length; the caller checks the result."""
    s = _parse(ShortNote, P["note_shorten"].format(max=NOTE_SHORTEN_TO), note, effort="low", max_tokens=4000,
               model=SHORTEN_MODEL)
    return " ".join(s.note.split())


def item_note(title: str, agency: str, text: str, log=None) -> str | None:
    """One plain line on what the job does, or None when it fails a check (note_problems: its quote isn't in the
    posting, it talks about its inputs, it has quotation marks, it names something the posting doesn't, or it runs
    over NOTE_MAX words). A note that fails ONLY on length gets one cheap shorter try (shorten_note), checked again;
    a note that fails anything else is written again once with the problems listed. None means the job is still
    listed, just without the line."""
    user = f"Title: {title}\nAgency: {agency}\n\nAnnouncement:\n{text[:12000]}"
    tries = []
    for attempt in (1, 2):
        try:
            n = _parse(ItemNote, NOTE_SYSTEM, user, effort="low", max_tokens=1500)
        except NoUsableAnswer as exc:   # one posting the model refused: listed without a line, logged
            refused(f"note for {title}", exc)
            tries.append({"no_usable_answer": str(exc)})
            break
        problems = note_problems(n.note, n.quote, title, agency, text)
        tries.append({"note": n.note, "problems": problems})
        if not problems:
            return n.note.strip()
        if only_too_long(problems):
            try:
                short = shorten_note(n.note)
            except CapReached:   # the spending limit stops the run (run.main)
                raise
            except NoUsableAnswer as exc:   # one refusal: the job is listed without a line; logged, holds only past half
                tries.append({"shorten": f"no usable answer: {exc}"})
                refused(f"shorten note for {title}", exc)
                break
            except Exception as exc:   # the job is listed without a line in the draft; an API failure holds the send
                tries.append({"shorten": f"not tried: {type(exc).__name__}"})
                failed(f"shorten note for {title}", exc)
                break
            p2 = note_problems(short, n.quote, title, agency, text)
            tries.append({"shorter": short, "problems": p2})
            if not p2:
                return short
            break
        if attempt == 1:
            user += ("\n\nAn earlier note failed these checks; write it again without them:\n- "
                     + n.note + " (" + "; ".join(problems) + ")")
    if log:
        log({"note_dropped": title, "tries": tries})
    return None


# ── Worst job titles ──────────────────────────────────────────────────────

TITLE_KINDS = CONFIG["labels"]["titles"]


class BadTitle(BaseModel):
    n: int                  # the title's number in the list
    kind: Literal[tuple(TITLE_KINDS)]


class BadTitles(BaseModel):
    titles: list[BadTitle]


BAD_TITLES_SYSTEM = P["bad_titles"]


class PlainTitle(BaseModel):
    plain: str
    quote: str


PLAIN_TITLE_SYSTEM = P["plain_title"]


def bad_titles(titles: list[str], k: int) -> list[BadTitle]:
    listing = "\n".join(f"{i}. {t}" for i, t in enumerate(titles))
    r = _parse(BadTitles, BAD_TITLES_SYSTEM.format(k=k), listing, effort="medium", max_tokens=4000)
    seen, out = set(), []
    for b in r.titles:
        if 0 <= b.n < len(titles) and b.n not in seen:     # a number that isn't in the list is dropped
            seen.add(b.n)
            out.append(b)
    return out


def plain_title(title: str, duties: str) -> PlainTitle | None:
    """A plainer title backed by a quote found in the Duties section, or None (also when the model refuses this one)."""
    if not duties.strip():
        return None
    try:
        p = _parse(PlainTitle, PLAIN_TITLE_SYSTEM, f"Title: {title}\n\nDuties:\n{duties[:8000]}", effort="low",
                   max_tokens=800)
    except NoUsableAnswer as exc:   # one posting the model refused: left out of the titles, logged
        refused(f"plain title for {title}", exc)
        return None
    plain = p.plain.strip().rstrip(".")
    if not plain or len(plain.split()) > 8 or not quote_in(p.quote, duties, min_len=15) or META.search(plain):
        return None
    return PlainTitle(plain=plain, quote=p.quote)


# ── Copyediting (worst-edited postings) ───────────────────────────────────

class EditError(BaseModel):
    quote: str          # the erroneous text with a few words around it, copied exactly
    fix: str            # the corrected text, or a short note ("sentence ends there") when nothing can replace it
    kind: Literal[tuple(CONFIG["labels"]["copyedit"])]


class Copyedit(BaseModel):
    errors: list[EditError]


COPYEDIT_SYSTEM = P["copyedit"]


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
