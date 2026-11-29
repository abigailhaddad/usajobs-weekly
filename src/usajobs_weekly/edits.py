"""Worst-edited postings: a code screen that ranks postings by their copyediting errors, and the errors
shared by the most postings this week.

The screen only ranks. The errors an email shows come from llm.copyedit, each quoted word for word
from the posting and checked here (llm.quote_in) before use.

Kinds the screen finds (all checked against live usajobs.gov pages on 2026-11-27, 24 of 24 present
as written, so they are in the postings, not artifacts of scraping):
- misspelling: a lowercase word one edit from a word in 10 times as many postings this week, not in the dictionary
- run-together: two common dictionary words with no space ("mustprovide")
Neither requires the word to be rare: a misspelling copied into 250 postings is a template error.
- doubled word: "the the"
- missing space after a sentence: "position.Please"
- punctuation: "submission..", "dashboards.;"
- placeholder: "[insert date]", "[Title]", "XXX", "TBD" (left-in template text)
- garbled: the Unicode replacement character, or HTML entities shown as text ("&amp;")

Errors copied from shared templates ("probationary period period" was in 264 postings over 8 weeks) count
toward each posting's total like any other: they are errors in that posting. Counting only "own" errors
would need to know every template, and a template can be in just one posting in a given week. The
`template` column (same surrounding text in TEMPLATE_MIN+ postings this week) only picks the errors for the
"same error in many postings this week" section, which is a statement about this week alone.
"""
from __future__ import annotations

import collections
import html
import re
import urllib.request
from pathlib import Path

import pandas as pd

TEMPLATE_MIN = 3          # same context in this many postings or more = template
COMMON_MIN = 25           # a word in at least this many postings this week is "common"
RATIO = 10                # a misspelling's correction is in at least this many times as many postings
CONTEXT = 25              # characters each side used to recognise the same template text

# Lowercase words, not inside email or web addresses ("morgan.hogeland@va.gov", "youtu.be") and not cut by
# an accented letter ("resumé").
_B = r"A-Za-z0-9'\-@/À-ÿ"
WORD = re.compile(rf"(?<![{_B}.])([a-z]{{5,}})(?![{_B}]|\.[A-Za-z])")
ANY_WORD = re.compile(rf"(?<![{_B}.])([a-z]{{2,}})(?![{_B}]|\.[A-Za-z])")  # for the halves of "mustprovide"
PATTERNS = {
    "doubled word": re.compile(r"\b([a-z]{2,})\s+\1\b"),
    "missing space": re.compile(r"\b[a-z]{3,}[.?!][A-Z][a-z]{2,}\b"),
    "placeholder": re.compile(r"\[(?:insert|enter|agency|name|title|grade|series|location|date|xx+)\b[^\]]{0,40}\]"
                              r"|\b(?:XXX+|TBD)\b|<<[^>]{1,40}>>|\{\{[^}]{1,40}\}\}", re.I),
    # " ," is left out: removed link text in the scraped pages leaves it behind ("agreement ,").
    "punctuation": re.compile(r"\b(?!etc\b)[a-z]{3,}(?:\.\.(?!\.)|\.[;,]|;\.|,\.)"),
    "garbled": re.compile(r"�|â€|&(?:amp;)?(?:rsquo|lsquo|ldquo|rdquo|nbsp|amp|quot|#\d{2,5});"),
}
OK_DOUBLES = {"that", "had", "is", "do"}                # "that that", "had had" can be grammatical
NOT_A_SENTENCE = re.compile(r"\.(?:gov|com|org|mil|net|edu|html?|pdf|aspx?|jsp|php|us)\b", re.I)
NOT_A_PLACEHOLDER = re.compile(r"\[title \d", re.I)    # "[Title 18, U.S.C., Section 1001]" is a citation

GOV_WORDS = Path(__file__).with_name("gov_words.txt")

_dict: set[str] | None = None


def dictionary() -> set[str]:
    """pyspellchecker's English list: modern ("healthcare", "workforce", "emails"), and the same on every
    machine. The 1934 Webster's list on macOS flagged thousands of modern words as misspellings."""
    global _dict
    if _dict is None:
        from spellchecker import SpellChecker
        _dict = set(SpellChecker(language="en").word_frequency.keys()) | gov_words()
    return _dict


def gov_words() -> set[str]:
    """Words the screen treats as spelled right: government, military, medical and trade terms that general
    word lists lack. One per line, lowercase; # starts a comment."""
    out = set()
    for ln in GOV_WORDS.read_text().splitlines():
        w = ln.split("#")[0].strip().lower()
        if w:
            out.add(w)
    return out


def _inflected(w: str, d: set[str]) -> bool:
    for suf, rep in [("ies", "y"), ("ied", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("d", ""),
                     ("ing", ""), ("ing", "e"), ("er", ""), ("ers", ""), ("ly", "")]:
        if w.endswith(suf) and w[: -len(suf)] + rep in d:
            return True
    return False


def _edits1(w: str) -> set[str]:
    letters = "abcdefghijklmnopqrstuvwxyz"
    s = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return ({a + b[1:] for a, b in s if b} | {a + b[1] + b[0] + b[2:] for a, b in s if len(b) > 1}
            | {a + c + b[1:] for a, b in s if b for c in letters} | {a + c + b for a, b in s for c in letters})


def misspellings(docfreq: collections.Counter) -> dict[str, str]:
    """{rare word: common word it is one edit from}, for this week's vocabulary."""
    d = dictionary()
    out = {}
    for w, n in docfreq.items():
        if w in d or _inflected(w, d):
            continue
        best = max(((docfreq[c], c) for c in _edits1(w)
                    if c != w and docfreq[c] >= max(COMMON_MIN, RATIO * n)), default=None)
        if best and not (w.endswith(best[1]) or best[1].endswith(w)):
            out[w] = best[1]
    return out


def run_together(docfreq: collections.Counter, allfreq: collections.Counter, texts: pd.Series) -> set[str]:
    """Non-words that split into two common words whose spaced form is in at least COMMON_MIN postings:
    "mustprovide" ("must provide"), not "referred" ("refer red" never appears). Real compounds such as
    "healthcare" are in the word list and never get this far."""
    d = dictionary()
    splits = {}
    for w in docfreq:
        if len(w) < 8 or w in d or _inflected(w, d):
            continue
        for i in range(2, len(w) - 1):
            a, b = w[:i], w[i:]
            if allfreq[a] >= COMMON_MIN and allfreq[b] >= COMMON_MIN and a in d and b in d:
                splits.setdefault(w, []).append(f"{a} {b}")
    if not splits:
        return set()
    wanted = {p for ps in splits.values() for p in ps}
    pairfreq = collections.Counter()
    for t in texts:
        words = ANY_WORD.findall(t.lower())
        pairfreq.update({p for p in map(" ".join, zip(words, words[1:])) if p in wanted})
    return {w for w, ps in splits.items() if max(pairfreq[p] for p in ps) >= COMMON_MIN}


def _fragment(t: str, m: re.Match, docfreq: collections.Counter) -> bool:
    """True when the word joins with its neighbour into a real word: "applicabl e" is <i>applicabl</i>e on the
    page, which shows "applicable"; the space comes from scraping, not the posting."""
    d = dictionary()
    after = re.match(r" ([a-z]{1,12})\b", t[m.end():])
    before = re.search(r"\b([A-Za-z]{1,12}) $", t[max(0, m.start() - 14):m.start()])
    joined = ([m.group(1) + after.group(1)] if after else []) + ([before.group(1).lower() + m.group(1)] if before else [])
    return any(j in d or _inflected(j, d) or docfreq[j] >= COMMON_MIN for j in joined)


def _vocab(texts: pd.Series, pattern: re.Pattern = WORD) -> collections.Counter:
    c = collections.Counter()
    for t in texts:
        c.update(set(pattern.findall(t)))
    return c


def hits(wk: pd.DataFrame) -> pd.DataFrame:
    """One row per error found by the screen: posting, kind, the matched text, and its context key."""
    texts = wk["text"].fillna("").astype(str)
    docfreq = _vocab(texts)
    miss, glued = misspellings(docfreq), run_together(docfreq, _vocab(texts, ANY_WORD), texts)
    rows = []
    for cn, t in zip(wk["usajobsControlNumber"], texts):
        found = []
        for m in WORD.finditer(t):
            w = m.group(1)
            if m.end() >= len(t) - 1:        # last word of the text: may be cut off, skip
                continue
            if w in miss and not _fragment(t, m, docfreq):
                found.append(("misspelling", m))
            elif w in glued:
                found.append(("run-together", m))
        for kind, p in PATTERNS.items():
            for m in p.finditer(t):
                s = m.group(0)
                if kind == "doubled word" and m.group(1).lower() in OK_DOUBLES:
                    continue
                if kind == "missing space" and NOT_A_SENTENCE.search(s):
                    continue
                if kind == "placeholder" and NOT_A_PLACEHOLDER.search(s):
                    continue
                if kind == "punctuation" and re.match(r"[a-z]+", s).group(0) not in dictionary():
                    continue  # abbreviations: "lbs.,", "appt.;"
                found.append((kind, m))
        for kind, m in found:
            ctx = re.sub(r"\s+", " ", t[max(0, m.start() - CONTEXT): m.end() + CONTEXT]).strip().lower()
            rows.append((cn, kind, m.group(0), ctx))
    h = pd.DataFrame(rows, columns=["usajobsControlNumber", "kind", "match", "context"])
    if len(h):
        h["context_postings"] = h.groupby("context")["usajobsControlNumber"].transform("nunique")
        h["template"] = h["context_postings"] >= TEMPLATE_MIN
    else:
        h["context_postings"], h["template"] = [], []
    return h


def candidates(wk: pd.DataFrame, h: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The n postings with the most distinct errors found by the screen (ties: more kinds first). The same job posted
    more than once is folded into one slot by select.collapse, as every other topic does (`copies` counts them)."""
    from .select import collapse
    live = set(wk.loc[~wk["positionOpeningStatus"].eq("Job canceled"), "usajobsControlNumber"]) \
        if "positionOpeningStatus" in wk else set(wk["usajobsControlNumber"])
    found = h[h["usajobsControlNumber"].isin(live)].drop_duplicates(["usajobsControlNumber", "match"])
    score = found.groupby("usajobsControlNumber").agg(errors=("match", "size"), kinds=("kind", "nunique"))
    ranked = wk.merge(score, left_on="usajobsControlNumber", right_index=True).sort_values(
        ["errors", "kinds"], ascending=False, kind="stable")
    return collapse(ranked).head(n)


def template_errors(wk: pd.DataFrame, h: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The n errors in the most postings this week, with how many agencies they span."""
    # astype: with no hits the column is an empty object column, which pandas would read as a column list
    t = h[h["template"].astype(bool)].merge(wk[["usajobsControlNumber", "hiringAgencyName"]], on="usajobsControlNumber")
    if t.empty:
        return pd.DataFrame(columns=["match", "kind", "postings", "agencies", "example"])
    g = t.groupby(["match", "kind"]).agg(postings=("usajobsControlNumber", "nunique"),
                                        agencies=("hiringAgencyName", "nunique"),
                                        example=("usajobsControlNumber", "first")).reset_index()
    return g.sort_values("postings", ascending=False).head(n)


# ── Final check on the live page ──────────────────────────────────────────

INLINE = re.compile(r"</?(?:i|b|em|strong|span|a|u|sup|sub|font|abbr)\b[^>]*>", re.I)


def page_text(raw: str) -> str:
    """Visible text of a usajobs.gov page as a reader sees it: inline tags vanish without a space (so
    <i>applicabl</i>e reads "applicable"), other tags become a space, scripts and styles are dropped."""
    raw = re.sub(r"<(script|style)\b.*?</\1>", " ", raw, flags=re.S | re.I)
    raw = INLINE.sub("", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw))


def fetch_page(cn: str) -> str | None:
    """The live announcement's visible text, or None when it can't be fetched or the page isn't this posting's
    announcement (a maintenance page or bot challenge would otherwise read as "the sentence is gone")."""
    from .verify import is_announcement
    req = urllib.request.Request(f"https://www.usajobs.gov/job/{cn}", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    return page_text(raw) if is_announcement(raw, cn) else None

