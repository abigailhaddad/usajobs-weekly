"""Where an LLM helps, each with a check in code before anything it writes is used.

1. Schedule Policy/Career verdicts (classify_spc; run.py now decides these by rule and doesn't call it).
2. Opening sentences per topic (synthesis): 2-4 sentences on what the jobs are. Every sentence is checked
   in code: numbers must be counts synth.py computed (category counts come from classify's per-posting
   labels, counted in code); every title, agency or place named must be found in the postings; every
   quote must be word for word from a posting; no prose about its own inputs, no hype words, no advice,
   no exclamation marks. A failing draft is regenerated once; sentences that still fail are dropped.
3. One line per weird job (item_note), with a supporting quote from that posting.
4. Copyediting the worst-edited postings (copyedit): every error quoted word for word from the posting.

Model: claude-opus-5-5 with structured outputs; low effort for the per-posting classification.
"""
from __future__ import annotations

import re
from typing import Literal

import anthropic
from pydantic import BaseModel, create_model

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

# Prose about the model's own inputs ("the facts provided", "the passage does not describe") is dropped.
META = re.compile(r"\b(?:facts?|passages?|provided|announcement (?:text|passages)|does not (?:describe|say|include)|"
                  r"cannot be compared|no (?:figures|data)|not (?:given|available)|digest|the data)\b", re.I)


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


CLASSIFY_SYSTEM = """You label federal job postings from USAJobs by {what}. Give every posting exactly one
label, by its number, from this list, using the title and the duties:
{kinds}
Use "other" only when nothing else fits."""


# ── One duty per senior tech job ──────────────────────────────────────────

class DutyPick(BaseModel):
    posting: int
    quote: str


class DutyPicks(BaseModel):
    picks: list[DutyPick]


DUTY_SYSTEM = """For each federal job posting below, pick the one duty from its Duties section that says most
specifically what this job does: the systems, missions, scale or tools involved. Skip generic lines that could be
in any posting ("Performs other duties as assigned", "Serves as a technical expert", "Advises management").

Copy the duty character for character, as one whole sentence or bullet: never shorten, paraphrase, join or fix
it. A long bullet may be cut only at the end of one of its sentences. Give the posting number with each pick;
skip a posting whose duties are all generic."""


MUST_PICK = ("\n\nThis time there is one posting, and every job must show a duty: pick the most specific one it has, "
             "even if all its duties are fairly general. Same copying rules.")


def pick_duties(items: list[tuple[str, str]], batch: int = 15) -> dict[int, str]:
    """items: (title, Duties section). {index into items: Claude's pick}, unchecked (synth.duty_problem checks
    each). Postings with no Duties section are skipped."""
    out = {}
    duties = [d for _, d in items]
    todo = [i for i, d in enumerate(duties) if d]
    for k in range(0, len(todo), batch):
        part = todo[k:k + batch]
        user = "\n\n".join(f"[{j + 1}] {items[i][0]}\nDuties: {duties[i][:6000]}" for j, i in enumerate(part))
        r = _parse(DutyPicks, DUTY_SYSTEM, user, effort="low", max_tokens=6000)
        for p in r.picks:
            if 1 <= p.posting <= len(part) and part[p.posting - 1] not in out:
                out[part[p.posting - 1]] = p.quote.strip()
    # A batch sometimes leaves a posting out; ask again for each one on its own.
    for i in [i for i in todo if i not in out]:
        r = _parse(DutyPicks, DUTY_SYSTEM + MUST_PICK, f"[1] {items[i][0]}\nDuties: {duties[i][:6000]}",
                   effort="low", max_tokens=1500)
        if r.picks:
            out[i] = r.picks[0].quote.strip()
    return out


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


SYNTH_SYSTEM = """You write the opening of one section of a weekly email about federal job postings on USAJobs.
The full list of postings follows your paragraph, so don't say how many postings there are and don't compare
with other weeks. Say what the jobs actually are.

{guide}

Readers skim. Write 3 or 4 items in `sentences`; they are shown as a short lead line and then bullets:
- The FIRST is a lead of at most 20 words saying, in words, what kinds of work (or errors) these are.
- Each of the others is ONE bullet about ONE job (or one error), at most 30 words: title, agency and place,
  then a short quoted duty or phrase of at most 12 words. No semicolons, no stacking several jobs in one.
- Numbers: readers find lists of counts boring. Use at most ONE number in the whole paragraph, and only if it
  says something the list below doesn't; usually use none. Describe in words instead. Any number you do use
  must appear under Counts, written as digits the same way. Never count anything yourself, and don't use words
  like "most", "half", "every" or "none" (they are counts too).
- Names: give job titles, agencies and places in the postings' own words, without quotation marks, and write
  titles in lowercase (a supervisory textile technologist) except proper names and acronyms. For every title,
  agency, place or duty you name, add a mention: the posting number, the field it comes from, and the words
  exactly as they appear in your sentence (they must also appear in that field of that posting).
- Use double quotes only for a phrase copied from a posting's duties or text (or, for errors, the error
  itself), character for character. Don't quote titles, agencies or places.
- Pick the 2 or 3 most specific, concrete examples for the bullets; the lead line groups the rest.
- Never use he, she, his or her for the person in a job; write "the person", "the job" or rephrase.
- No adjectives like "striking", "notable", "interesting" or "remarkable". No advice to the reader, no
  "you", no exclamation marks, no closing summary. Never refer to the counts, the postings you were given,
  the list or the data.

Voice: {voice}"""

VOICE = ("dry and a little wry, like a colleague who reads every posting and points out the good bits. Short "
         "declarative sentences. Let the job or the error be the joke by describing it exactly (\"the Army needs "
         "forklift crews who can calculate magazine floor-load limits\"); never announce that something is funny "
         "or odd. No puns, no exclamation marks, and no mocking the people who wrote the postings or will hold the "
         "jobs.")
VOICES = {
    "senior-tech": VOICE + " Keep it light: mostly plain, with at most one wry turn.",
    "short": VOICE + " Keep it light: mostly plain, with at most one wry turn.",
    "weird": VOICE,
    "edits": VOICE + " The errors are the material; quote them and their fixes deadpan.",
}

GUIDES = {
    "senior-tech": "These are senior (GS-15 or equivalent and up, or senior pay plans) federal tech jobs. Say in words what kinds of "
                   "work they are (cybersecurity, data, cloud, AI, IT leadership and so on) without counting them. "
                   "Bullets: two or three specific roles: their title, agency and place, and what the person will "
                   "actually do, quoting a duty.",
    "short": "These are GS-14-and-up federal jobs that were open for applications 1 day or less. Say in words "
             "what kinds of jobs get windows this short and at which agencies, with one or two specific examples "
             "(title, agency, place, a quoted duty). Mention whether examples were open to the public or limited "
             "to current federal employees, without counting.",
    "weird": "These are federal jobs in rarely posted occupations. Lead: what makes this week's set odd, in "
             "words. Bullets: two or three of the oddest jobs, each with its title, agency, place and what the "
             "person actually does (a short quote). No numbers.",
    "edits": "These are the federal job postings with the most copyediting errors this week, with the errors "
             "found in each. Lead: what kinds of errors they are and where they come from (text copied into many "
             "postings, or one posting's own). Bullets: one striking or funny error each, quoted, with its fix "
             "and the job it is in.",
}

MAX_NUMBERS = 1
# Digits only: the sentence checks already reject spelled-out numbers that aren't in the counts.
NUMBER_TOKENS = re.compile(r"(?<![\w.\-])\d[\d,]*(?:\.\d+)?(?![\w])")  # not "GS-14" or "F-35"

GENDERED = re.compile(r"\b(?:he|she|him|her|his|hers|himself|herself)\b", re.I)

HYPE = re.compile(r"\b(?:striking(?:ly)?|notabl[ey]|remarkabl[ey]|interesting(?:ly)?|fascinating|surprising(?:ly)?|"
                  r"impressive|intriguing|stunning|incredibl[ey]|amazing|dramatic(?:ally)?|exciting|standout|"
                  r"eye-catching|crucial|vital|unprecedented|you|your|should|worth|consider|don't miss)\b", re.I)
QUOTED = re.compile(r"[\"“]([^\"”]+)[\"”]")
CAPS = re.compile(r"[A-Z][\w&'./\-]*(?:\s+(?:(?:of|and|the|for|&|on|in|de)\s+)*[A-Z][\w&'./\-]*)*")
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


LEAD_MAX, BULLET_MAX, QUOTE_MAX = 22, 32, 14   # words; a little slack over what the prompt asks


def length_problems(t: str, i: int) -> list[str]:
    """The user found paragraphs a wall of text: a short lead, then short bullets."""
    out, n = [], len(t.split())
    limit = LEAD_MAX if i == 0 else BULLET_MAX
    if n > limit:
        out.append(f"too long for a {'lead line' if i == 0 else 'bullet'} ({n} words; at most {limit})")
    for q in QUOTED.findall(t):
        if len(q.split()) > QUOTE_MAX:
            out.append(f"quote too long ({len(q.split())} words; at most {QUOTE_MAX})")
    if ";" in QUOTED.sub("", t):
        out.append("semicolon: one job per bullet")
    return out


def as_bullets(sentences: list[str]) -> str:
    """Lead line, blank line, then one Markdown bullet per remaining sentence."""
    lead, rest = sentences[0], sentences[1:]
    return lead + ("\n\n" + "\n".join(f"- {x}" for x in rest) if rest else "")


def synthesis(key: str, digest: str, counts: str, rows: list[dict], agencies_in_week: set[str],
              extra_quotes: tuple[str, ...] = (), log=None) -> str | None:
    """2-4 sentences on what this topic's jobs are, every sentence checked in code. A draft with any failing
    sentence is regenerated once with the problems listed; failing sentences of the final draft are dropped
    (and logged). None if nothing passes."""
    user = f"Section: {key}\n\nCounts:\n{counts}\n\nPostings:\n{digest}"
    best, report = None, []
    for attempt in (1, 2):
        r = _parse(Synthesis, SYNTH_SYSTEM.format(guide=GUIDES[key], voice=VOICES[key]), user, effort="medium", max_tokens=4000)
        checked = [(s, check_sentence(s, rows, counts, agencies_in_week, extra_quotes) + length_problems(s.text, i))
                   for i, s in enumerate(r.sentences[:4])]
        ok = [s.text.strip() for s, p in checked if not p]
        bad = [{"sentence": s.text, "problems": p} for s, p in checked if p]
        n_nums = len(NUMBER_TOKENS.findall(" ".join(ok)))
        if n_nums > MAX_NUMBERS:     # the user asked for fewer numbers: more than one sends the draft back
            bad.append({"sentence": " ".join(ok), "problems": [f"{n_nums} numbers; use at most {MAX_NUMBERS}"]})
            ok = []                  # a number-heavy draft is never used, even in part
        report.append({"topic": key, "attempt": attempt, "kept": ok, "dropped": bad})
        if not bad:          # a draft that passes whole is used whole (it was written as one paragraph)
            best = ok
            break
        if best is None or len(ok) > len(best):
            best = ok
        user += ("\n\nAn earlier draft had sentences that failed these checks; write it again without them:\n"
                 + "\n".join(f"- {b['sentence']} ({'; '.join(b['problems'])})" for b in bad))
    if log:
        for x in report:
            log(x)
    return as_bullets(best) if best else None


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


# ── Worst job titles ──────────────────────────────────────────────────────

TITLE_KINDS = ["unexplained abbreviation", "internal code", "all caps and abbreviated", "jargon", "too vague",
               "too long or stacked"]


class BadTitle(BaseModel):
    n: int                  # the title's number in the list
    kind: Literal["unexplained abbreviation", "internal code", "all caps and abbreviated", "jargon", "too vague",
                  "too long or stacked"]


class BadTitles(BaseModel):
    titles: list[BadTitle]


BAD_TITLES_SYSTEM = """You review this week's federal job titles from USAJobs for plain language: would someone
outside government understand what the job is from its title alone?

Pick the {k} least plain titles in the numbered list. Good picks: unexplained abbreviations ("SUPV IT
SPECIALIST (PLCYPLN)"), internal codes or brackets, all-caps abbreviated titles, jargon, titles too vague to
say what the job is ("Interdisciplinary"), and titles stacking several jobs. Don't pick titles that are just
long but clear, ordinary professional names (Nurse, Attorney), or standard abbreviations everyone knows (IT).
Pick different problems, not ten of the same kind. Give each title's number and the kind of problem."""


class PlainTitle(BaseModel):
    plain: str
    quote: str


PLAIN_TITLE_SYSTEM = """Write a plain-language title (at most 8 words) for one federal job, for someone outside
government, from what its Duties section says the person does. Not a joke, not an explanation, just a title.
Also give the phrase from the Duties section your title rests on, copied character for character, in quote."""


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
    """A plainer title backed by a quote found in the Duties section, or None."""
    if not duties.strip():
        return None
    p = _parse(PlainTitle, PLAIN_TITLE_SYSTEM, f"Title: {title}\n\nDuties:\n{duties[:8000]}", effort="low",
               max_tokens=800)
    plain = p.plain.strip().rstrip(".")
    if not plain or len(plain.split()) > 8 or not quote_in(p.quote, duties, min_len=15) or META.search(plain):
        return None
    return PlainTitle(plain=plain, quote=p.quote)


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
