"""Markdown email bodies, one per topic. Lists and numbers come from code; prose from llm.py, already checked."""
from __future__ import annotations

import datetime as dt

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


def line(r, extra: str = "", note: str | None = None) -> str:
    copies = int(r.get("copies") or 1)
    out = (f"- [{esc(r['positionTitle'])}]({job_url(r['usajobsControlNumber'])}), "
           f"{esc(r['hiringAgencyName'] or r.get('hiringDepartmentName'))}, {grade_label(r)}{extra}"
           + (TEXT["copies"].format(copies=copies) if copies > 1 else ""))
    return out + (f"  \n  {esc(note)}" if note else "")


def body(intro: str | None, sections: list[tuple[str, list[str]]], slug: str, claude: bool = False) -> str:
    """The email body, ending in one line: topic-mail's footer, with "Written with Claude." when the email has any
    Claude-written or Claude-picked text (claude=True). What code checks is on the methods page."""
    out = [intro, ""] if intro else []
    for head, lines in sections:
        if lines:
            out += [f"## {head}", ""] + lines + [""]
    out += [footer(how_url(slug), REPO, claude=claude)]
    return "\n".join(out)


def by_agency(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    key = df["hiringAgencyName"].fillna(df["hiringDepartmentName"]).fillna(TEXT["agency_not_given"])
    order = key.value_counts().index
    return [(a, df[key == a].sort_values("positionTitle")) for a in order]
