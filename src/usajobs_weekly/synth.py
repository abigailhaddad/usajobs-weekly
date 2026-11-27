"""What the LLM reads before it writes a topic's opening sentences, all computed here in code.

Each topic gets two things:
- a digest: one numbered line per posting (title, agency, grade, location, a duties excerpt and the
  topic's own fields), so the LLM can say what the jobs are;
- counts: every number the opening is allowed to use (llm.synthesis rejects any other number).

Category counts ("14 cybersecurity jobs") are never the LLM's own: it labels each posting from a fixed
list (llm.classify) and the counts below are made from those labels.

Postings that collapse.py folded together ("(3 postings)" in the list) count once per posting, so every
count here adds up to the topic's total.
"""
from __future__ import annotations

import collections
import json
import re

import pandas as pd

from . import render

SENIOR_TECH_KINDS = [
    "cybersecurity", "software and applications", "cloud and infrastructure", "networks and telecommunications",
    "data and analytics", "artificial intelligence", "IT project and program management",
    "IT policy, planning and governance", "enterprise architecture", "systems administration",
    "customer support", "computer science and engineering research", "operations research and statistics",
    "other"]
BLINK_KINDS = [
    "IT and cybersecurity", "health care", "contracting and acquisition", "budget and finance", "human resources",
    "legal", "engineering", "science and research", "program and management analysis",
    "law enforcement and security", "intelligence", "administrative", "other"]

PUBLIC = "The public"
INTERNAL = "Internal to an agency"
SUPERVISORY = re.compile(r"\b(?:supv|supvy|supervisory|supervisor)\b", re.I)
REMOTE = re.compile(r"\bRemote job (Yes|No)\b")


def duties_section(text) -> str:
    """The Duties section of the scraped page text: after "Duties Help", before "Requirements Help" (the next
    section, conditions of employment and qualifications). Empty when either marker is missing."""
    t = str(text or "")
    a = t.find(" Duties Help ")
    b = t.find(" Requirements Help ", a + 1) if a >= 0 else -1
    return t[a + len(" Duties Help "): b].strip() if a >= 0 and b > a else ""


def duties(text, n: int = 600) -> str:
    """The start of the Duties section."""
    d = duties_section(text)
    return d if len(d) <= n else d[:n].rsplit(" ", 1)[0] + " …"


def _clean(quote: str) -> str:
    """The quote without surrounding quotation marks or a leading bullet marker ("- Supervises …")."""
    return re.sub(r"^[\-•*·]\s+", "", re.sub(r"\s+", " ", quote.strip().strip("“”\"").strip()))


def as_posted(quote: str, text) -> str:
    """The quote as the posting writes it (its own capitals and punctuation), when found directly."""
    q = _clean(quote)
    flat = re.sub(r"\s+", " ", duties_section(text))
    i = flat.lower().find(q.lower())
    return flat[i:i + len(q)] if i >= 0 else q


def duty_problem(quote: str, text) -> str | None:
    """Why a picked duty can't be shown, or None. It must be word for word in the posting (llm.quote_in,
    30 characters or more), inside the Duties section, and a whole sentence or bullet: starting with a capital
    letter after a space, and ending with punctuation or just before the next capitalized bullet."""
    from .llm import norm, quote_in
    quote = _clean(quote)
    if not quote_in(quote, str(text or ""), min_len=30):
        return "not word for word in the posting"
    sec = duties_section(text)
    if not quote_in(quote, sec, min_len=30):
        return "not in the Duties section"
    q = quote
    flat = re.sub(r"\s+", " ", sec)
    i = flat.lower().find(q.lower())
    if i < 0:  # found only after normalizing curly quotes; check the boundaries on the normalized text
        flat, q = norm(flat), norm(q)
        i = flat.find(q)
    after = flat[i + len(q):]
    first = quote[:1]
    if not (first.isupper() or first.isdigit()) or (i > 0 and not flat[i - 1].isspace()):
        return "starts mid-sentence"
    if not (q[-1] in ".;:!?)" or after == "" or re.match(r" [A-Z•\-]", after, re.I if q.islower() else 0)):
        return "ends mid-sentence"
    return None


def locations(v, n: int = 3) -> list[str]:
    if not isinstance(v, str):
        return []
    try:
        locs = json.loads(v)
    except ValueError:
        return []
    out = []
    for x in locs:
        city, state, country = (x.get(k) for k in ("positionLocationCity", "positionLocationState",
                                                   "positionLocationCountry"))
        place = ", ".join(p for p in (city, state if country in (None, "United States") else country) if p)
        if place and place not in out:
            out.append(place)
    return out if len(out) <= n else out[:n] + [f"and {len(out) - n} more locations"]


def hiring_paths(v) -> list[str]:
    if not isinstance(v, str):
        return []
    try:
        return [x.get("hiringPath") for x in json.loads(v) if isinstance(x, dict) and x.get("hiringPath")]
    except ValueError:
        return []


def remote(text) -> str | None:
    m = REMOTE.search(str(text or ""))
    return m.group(1) if m else None


def digest_line(i: int, r, extra: str = "") -> str:
    copies = int(r.get("copies") or 1)
    locs = locations(r.get("positionLocations"))
    return (f"[{i}] {r['positionTitle']} | {r['hiringAgencyName'] or r.get('hiringDepartmentName')} "
            f"({r.get('hiringDepartmentName') or ''}) | {render.grade_label(r)}"
            + (f" | {'; '.join(locs)}" if locs else "")
            + (f" | {copies} identical postings" if copies > 1 else "")
            + extra + f"\n    Duties: {duties(r.get('text')) or '(none given)'}")


def top_grade(r) -> str:
    from .select import grade
    g = grade(r.get("maximumGrade"))
    plan = r.get("payScale") or "pay plan not given"
    return f"{plan}-{g}" if g else str(plan)


def rows(df: pd.DataFrame) -> list[dict]:
    """The fields llm.check_sentence checks names against, in digest order."""
    return [{"title": str(r["positionTitle"] or ""), "agency": str(r["hiringAgencyName"] or ""),
             "department": str(r.get("hiringDepartmentName") or ""),
             "location": "; ".join(locations(r.get("positionLocations"), 10_000)),
             "text": f"{render.grade_label(r)} {top_grade(r)} {r.get('text') or ''}"} for _, r in df.iterrows()]


def _w(df: pd.DataFrame) -> pd.Series:
    return df["copies"].astype(int) if "copies" in df else pd.Series(1, index=df.index)


def _counted(series: pd.Series, weights: pd.Series, top: int | None = None) -> str:
    c = weights.groupby(series).sum().sort_values(ascending=False, kind="stable")
    c = c[c > 0]
    if top:
        c = c.head(top)
    return "; ".join(f"{k}: {int(v)}" for k, v in c.items())


def label_counts(df: pd.DataFrame, labels: dict[int, str]) -> str:
    """Counts by the LLM's label for each posting (digest numbers start at 1); unlabelled ones say so."""
    lab = pd.Series([labels.get(i + 1, "not labelled") for i in range(len(df))], index=df.index)
    return _counted(lab, _w(df))


def agency_counts(df: pd.DataFrame, top: int = 6) -> str:
    return _counted(df["hiringAgencyName"].fillna(df["hiringDepartmentName"]).fillna("not given"), _w(df), top)


def senior_tech_facts(df: pd.DataFrame, labels: dict[int, str], picks: dict | None = None) -> tuple[str, str]:
    w = _w(df)
    sup = df["positionTitle"].fillna("").str.contains(SUPERVISORY)
    rem = df["text"].map(remote)
    listed = df["positionLocations"].map(lambda v: locations(v, 10_000) or ["not given"])
    place, weight = [], []
    for locs, k in zip(listed, w):
        for loc in locs:
            place.append(loc)
            weight.append(int(k))
    counts = "\n".join([
        f"Postings: {int(w.sum())}.",
        f"By kind of work (one label per posting): {label_counts(df, labels)}.",
        f"Supervisory titles: {int(w[sup].sum())}.",
        f"By pay plan and top grade: {_counted(df.apply(top_grade, axis=1), w)}.",
        f"Agencies with the most postings: {agency_counts(df)}.",
        f"Remote jobs (the page says 'Remote job Yes'): {int(w[rem.eq('Yes')].sum())}.",
        f"Postings listing each location (a posting can list several): "
        f"{_counted(pd.Series(place), pd.Series(weight), 5)}."])
    picks = picks or {}
    lines = [digest_line(i + 1, r, (f" | kind: {labels.get(i + 1, 'not labelled')}" if labels else ""))
             + (f"\n    Duty shown in the email: “{picks[r['usajobsControlNumber']]}”"
                if r["usajobsControlNumber"] in picks else "")
             for i, (_, r) in enumerate(df.iterrows())]
    return counts, "\n".join(lines)


def blink_facts(df: pd.DataFrame, labels: dict[int, str]) -> tuple[str, str]:
    w = _w(df)
    paths = df["hiringPaths"].map(hiring_paths)
    public = paths.map(lambda p: PUBLIC in p)
    internal = paths.map(lambda p: INTERNAL in p)
    d = df["open_days"].astype(int)
    window = d.map(lambda x: "expiration date earlier than open date" if x < 0 else
                   ("closed the day it opened" if x == 0 else f"{x} day{'s' if x != 1 else ''}"))
    counts = "\n".join([
        f"Postings: {int(w.sum())}.",
        f"By kind of work (one label per posting): {label_counts(df, labels)}.",
        f"By days open: {_counted(window, w)}.",
        f"Closed before the posted closing date: {int(w[df['closed_early']].sum())}.",
        f"Open to the public (hiring path 'The public'): {int(w[public].sum())}. Not open to the public, only to "
        f"federal employees or other specific groups: {int(w[~public].sum())}. "
        f"Listing the hiring path 'Internal to an agency': {int(w[internal].sum())}.",
        f"Agencies with the most postings: {agency_counts(df)}."])
    lines = []
    for i, (_, r) in enumerate(df.iterrows()):
        x = int(r["open_days"])
        lines.append(digest_line(i + 1, r, f" | open {x} day{'s' if x != 1 else ''}"
                                 + (", closed early" if r["closed_early"] else "")
                                 + f" | hiring paths: {', '.join(hiring_paths(r['hiringPaths'])) or 'not given'}"
                                 + (f" | kind: {labels.get(i + 1, 'not labelled')}" if labels else "")))
    return counts, "\n".join(lines)


def weird_facts(df: pd.DataFrame) -> tuple[str, str]:
    w = _w(df)
    counts = "\n".join([
        f"Postings: {int(w.sum())}.",
        f"Postings in the year before, by series: "
        + "; ".join(f"series {s}: {int(n)}" for s, n in
                    df.drop_duplicates("rare_series")[["rare_series", "prior_year_count"]].values) + ".",
        f"Agencies: {agency_counts(df, top=20)}."])
    lines = [digest_line(i + 1, r, f" | series {r['rare_series']}, posted {int(r['prior_year_count'])} times "
                                   f"in the year before") for i, (_, r) in enumerate(df.iterrows())]
    return counts, "\n".join(lines)


# ── Worst-edited ──────────────────────────────────────────────────────────

# Which errors a reader sees first: the ones that show a sentence went wrong, before the routine ones.
KIND_ORDER = ["wrong word", "missing or garbled text", "leftover template text", "grammar", "misspelling",
              "punctuation", "missing or extra space"]
KIND_PLURAL = {"wrong word": "wrong words", "missing or garbled text": "missing or garbled text",
               "leftover template text": "leftover template text", "grammar": "grammar",
               "misspelling": "misspellings", "punctuation": "punctuation",
               "missing or extra space": "missing or extra spaces"}
SHOW = 8


def pick_errors(errs: list, n: int = SHOW) -> tuple[list, list]:
    """(shown, rest): up to n errors, most telling kinds first, keeping Claude's order within a kind."""
    order = sorted(range(len(errs)), key=lambda i: (KIND_ORDER.index(errs[i].kind)
                                                    if errs[i].kind in KIND_ORDER else len(KIND_ORDER), i))
    return [errs[i] for i in order[:n]], [errs[i] for i in order[n:]]


def kind_summary(errs: list) -> str:
    """"40 missing or extra spaces, 3 punctuation" in KIND_ORDER."""
    c = collections.Counter(e.kind for e in errs)
    return ", ".join(f"{c[k]} {KIND_PLURAL.get(k, k) if c[k] != 1 else k}" for k in KIND_ORDER + sorted(set(c) - set(KIND_ORDER))
                     if c[k])


class Corpus:
    """Every posting of the week, normalized once, to count how many postings contain a phrase."""

    def __init__(self, cns, texts, norm):
        self.norm = norm
        self.cns = list(cns)
        parts = [norm(str(t or "")) for t in texts]
        self.starts, pos = [], 0
        for p in parts:
            self.starts.append(pos)
            pos += len(p) + 1
        self.big = "\x00".join(parts)

    def postings_with(self, phrase: str) -> int:
        import bisect
        q = self.norm(phrase).strip(' ."\'…')
        if len(q) < 4:
            return 0
        found, i = set(), self.big.find(q)
        while i >= 0:
            found.add(bisect.bisect_right(self.starts, i) - 1)
            i = self.big.find(q, i + 1)
        return len(found)


def edits_facts(posts: list, screened: int, flagged: int, shared: dict) -> tuple[str, str]:
    """posts: (n errors, row, errors) for the postings shown; shared: {quote: postings this week with it}."""
    allerrs = [e for _, _, errs in posts for e in errs]
    many = [(e.quote.strip(), shared[e.quote]) for e in allerrs if shared.get(e.quote, 0) >= 3]
    counts = "\n".join([
        f"Postings opened this week: {screened:,}. Postings where the code screen found at least one error: "
        f"{flagged:,}.",
        f"Postings shown: {len(posts)}. Errors Claude found in them, by posting: "
        + "; ".join(f"[{i + 1}] {k}" for i, (k, _, _) in enumerate(posts)) + ".",
        f"All errors in the postings shown, by kind: {kind_summary(allerrs)}.",
        "By posting: " + " ".join(f"[{i + 1}] {kind_summary(errs)}." for i, (_, _, errs) in enumerate(posts)),
        f"Errors in the postings shown whose exact text is also in 3 or more of this week's postings (copied text): "
        f"{len(many)}" + (". " + "; ".join(f"“{q}”: {n} postings" for q, n in many) if many else "") + "."])
    lines = []
    for i, (k, r, errs) in enumerate(posts):
        lines.append(digest_line(i + 1, r, f" | {k} errors"))
        for e in errs:
            n = shared.get(e.quote, 0)
            lines.append(f"    - {e.kind}: “{e.quote.strip()}” → {e.fix.strip()}"
                         + (f" (same text in {n} postings this week)" if n > 1 else ""))
    return counts, "\n".join(lines)
