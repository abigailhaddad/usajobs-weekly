"""Markdown email bodies, one per topic. Lists and numbers come from code; prose from llm.py, already checked."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from pathlib import Path

import pandas as pd
import yaml
from topic_mail import footer, how_url

from .methods import REPO
from .select import grade

TEXT = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text(encoding="utf-8"))["text"]   # every word code writes


def esc(s) -> str:
    s = str(s or "").strip()
    for ch in "*_[]`":
        s = s.replace(ch, "\\" + ch)
    return s


def job_url(cn) -> str:
    return f"https://www.usajobs.gov/job/{cn}"


def grade_label(r) -> str:
    lo, hi, plan = grade(r.get("minimumGrade")), grade(r.get("maximumGrade")), r.get("payScale") or ""
    if (lo is None and hi is None) or (lo in (0, None) and hi in (0, None)):   # "ST-00": senior plans have no grade
        return str(plan)
    return f"{plan}-{lo}" if lo == hi or hi is None else f"{plan}-{lo}–{hi}"


def week_label(start: dt.date) -> str:
    end = start + dt.timedelta(days=6)
    return (f"{start:%B} {start.day}–{end.day}, {end.year}" if start.month == end.month
            else f"{start:%B} {start.day} – {end:%B} {end.day}, {end.year}")


@dataclass
class Item:
    """One listed posting: its line (title as plain text, the control number as the link), an optional note under
    it, and optional sub-bullets (worst-edited errors). Escaped already."""
    cn: str
    line: str
    note: str | None = None
    sub: list[str] = field(default_factory=list)


def item(r, extra: str = "", note: str | None = None, sub: list[str] | None = None) -> Item:
    copies = int(r.get("copies") or 1)
    cn = str(r["usajobsControlNumber"])
    text = TEXT["line"].format(title=esc(r["positionTitle"]),
                               agency=esc(r["hiringAgencyName"] or r.get("hiringDepartmentName")),
                               grade=grade_label(r), extra=extra,
                               copies=TEXT["copies"].format(copies=copies) if copies > 1 else "",
                               cn=cn, url=job_url(cn))
    return Item(cn, text, esc(note) if note else None, list(sub or []))


def bullet(it: Item) -> list[str]:
    return [f"- {it.line}" + (f"  \n  {it.note}" if it.note else "")] + [f"  - {x}" for x in it.sub]


def line(r, extra: str = "", note: str | None = None) -> str:
    return "\n".join(bullet(item(r, extra, note)))


def top_lines(it: Item, sentence: str | None = None) -> list[str]:
    """The top item: its line, then Claude's checked sentence about it (or the item's own note), then its
    sub-bullets."""
    words = esc(sentence) if sentence else it.note
    out = [it.line + (f"  \n{words}" if words else "")]
    return out + ([""] + [f"- {x}" for x in it.sub] if it.sub else [])


def body(lead: str | None, top: list[str] | None, blocks: list[tuple[int, str | None, list[str] | None]], slug: str,
         claude: bool = False) -> str:
    """The email body: the lead (if any), the top-item heading (text headings.top) over the opening item, then blocks of (heading level,
    heading or None, lines), ending in one line: topic-mail's footer, with "Written with Claude." when the email has
    any Claude-written or Claude-picked text (claude=True). What code checks is on the methods page."""
    out = [lead, ""] if lead else []
    if top:
        out += [f"## {TEXT['headings']['top']}", ""] + top + [""]
    for level, head, lines in blocks:     # lines None: the heading alone; empty: the block is left out
        if lines is None:
            out += [f"{'#' * level} {head}", ""]
        elif lines:
            out += ([f"{'#' * level} {head}", ""] if head else []) + lines + [""]
    out += [footer(how_url(slug), REPO, claude=claude)]
    return "\n".join(out)


def by_department(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Groups by hiringDepartmentName (the field, never a parent guessed from a name); a blank department falls
    back to the agency, then to text agency_not_given. Largest group first, ties alphabetical."""
    def blank(s):
        return s.isna() | s.astype(str).str.strip().isin(["", "nan", "None"])
    dept = df["hiringDepartmentName"] if "hiringDepartmentName" in df else pd.Series(None, index=df.index)
    agency = df["hiringAgencyName"].where(~blank(df["hiringAgencyName"]))
    key = dept.where(~blank(dept)).fillna(agency).fillna(TEXT["agency_not_given"])
    counts = key.value_counts()
    order = sorted(counts.index, key=lambda a: (-counts[a], a))   # ties: alphabetical, so a rerun matches
    return [(a, df[key == a].sort_values("positionTitle")) for a in order]
