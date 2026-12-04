"""Markdown email bodies, one per topic. Lists and numbers come from code; prose from llm.py, already checked."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from pathlib import Path

import pandas as pd
import yaml
from topic_mail import footer, how_url

from .methods import REPO
from .select import GS_LIKE, SALARY_RULE_PLANS, grade, gs_range
from .titles import display_title

TEXT = yaml.safe_load(Path(__file__).with_name("prompts.yaml").read_text(encoding="utf-8"))["text"]   # every word code writes


def esc(s) -> str:
    s = str(s or "").strip()
    for ch in "*_[]`":
        s = s.replace(ch, "\\" + ch)
    return s


def job_url(cn) -> str:
    return f"https://www.usajobs.gov/job/{cn}"


def _grade_text(v):
    """A grade as shown: "04" -> 4; a letter band as written ("J" for FAA FV-J); None when blank or 0."""
    g = grade(v)
    if g is not None:
        return g or None
    s = str(v or "").strip().upper()
    return s if s and s not in ("NAN", "NONE") else None


def grade_label(r) -> str:
    lo, hi, plan = _grade_text(r.get("minimumGrade")), _grade_text(r.get("maximumGrade")), r.get("payScale") or ""
    if lo is None and hi is None:   # "ST-00": senior plans have no grade
        return str(plan)
    lo = lo if lo is not None else hi
    return f"{plan}-{lo}" if lo == hi or hi is None else f"{plan}-{lo}–{hi}"


def pay_gloss(r) -> str | None:
    """A short plain gloss for a non-GS pay plan (text pay_plans), with its GS equivalent from pay_equivalents.yaml
    when the posting's grade has one; None for GS and for plans with no gloss on file."""
    plan = str(r.get("payScale") or "").strip().upper()
    name = TEXT["pay_plans"].get(plan)
    if not name:
        return None
    rng = None
    if _grade_text(r.get("minimumGrade")) == _grade_text(r.get("maximumGrade")) and plan not in GS_LIKE:
        rng = gs_range(plan, r.get("maximumGrade"), r.get("hiringAgencyName"), r.get("text"))
    pay = r.get("minimumSalary")
    if plan in SALARY_RULE_PLANS and r.get("salaryType") == "Per Year" and pay is not None and not pd.isna(pay) and pay > 0:
        return TEXT["pay_gloss_equiv"].format(name=name, equiv=TEXT["equiv_salary"].format(pay=float(pay)))
    lo, hi = rng or (None, None)
    if lo is None or (lo <= 15 < hi):        # no equivalent on file, or a band running past GS-15: the name only
        return name
    equiv = (TEXT["equiv_senior"] if lo > 15 else TEXT["equiv_one"].format(lo=lo) if lo == hi
             else TEXT["equiv_range"].format(lo=lo, hi=hi))
    return TEXT["pay_gloss_equiv"].format(name=name, equiv=equiv)


_CAP_RES = [re.compile(r"close when we have received\s+([\d,]+)\s+applications", re.I),
            re.compile(r"limited to the first\s+([\d,]+)\s+(?:qualified\s+)?applications", re.I)]


def application_cap(r) -> str | None:
    """Blink: "capped at N applications" when the posting's closing type is USAJobs' "Applicant Cut-Off" or its text
    says it closes at N applications; None otherwise. N comes only from the posting's text, never guessed."""
    text = str(r.get("text") or "")
    n = next((int(m.group(1).replace(",", "")) for rx in _CAP_RES if (m := rx.search(text))), None)
    cut_off = "cut-off" in str(r.get("announcementClosingTypeDescription") or "").lower()
    if n:
        return TEXT["app_cap"].format(n=f"{n:,}")
    return TEXT["app_cap_no_number"] if cut_off else None


def how_long_open(r) -> str:
    """Blink: how long a posting was open (r has open_days, closed_early, positionOpenDate, positionCloseDate):
    closed the same day or closed after N days (each with the date it was listed to close), or open N days when it
    ran to its listed close. A posting that closed early is never described by a window it didn't have."""
    d, early = int(r["open_days"]), bool(r["closed_early"])
    unit = TEXT["day"] if d == 1 else TEXT["days"]
    out = (TEXT["closed_same_day"] if d == 0 else (TEXT["closed_after"] if early else TEXT["open_for"]).format(days=d, unit=unit))
    cap = application_cap(r)
    if early:
        c = pd.to_datetime(str(r["positionCloseDate"])[:10]).date()
        o = pd.to_datetime(str(r["positionOpenDate"])[:10]).date()
        listed = TEXT["listed_close"].format(date=f"{c:%b} {c.day}" + (f", {c.year}" if c.year != o.year else ""))
        out += listed[:-1] + f"; {cap})" if cap else listed       # one parenthetical: "(listed to close Dec 8; capped at 10 applications)"
    elif cap:
        out += f" ({cap})"
    return out


def week_label(start: dt.date) -> str:
    end = start + dt.timedelta(days=6)
    return (f"{start:%B} {start.day}–{end.day}, {end.year}" if start.month == end.month
            else f"{start:%B} {start.day} – {end:%B} {end.day}, {end.year}")


@dataclass
class Item:
    """One listed posting: its line (title as plain text, the control number as the link), an optional note under
    it, and optional sub-bullets (worst-edited errors). Escaped already. plan / gloss: its pay plan and that plan's
    gloss; fields: what the line was made from, so assemble() can add the gloss on the plan's first use."""
    cn: str
    line: str
    note: str | None = None
    sub: list[str] = field(default_factory=list)
    plan: str = ""
    gloss: str | None = None
    fields: dict | None = None
    dept: str | None = None          # the hiringDepartmentName to add when the item stands alone (the top item)

    def add_department(self) -> None:
        """'Agency, Department' on the line (2026-12-01: the top item sits above the department headings, so on its own
        it named only the agency, e.g. "Office of Justice Programs"). Before add_gloss, which formats from fields."""
        if not (self.fields and self.dept) or self.fields.get("with_dept"):
            return
        self.fields = {**self.fields, "agency": f"{self.fields['agency']}, {esc(self.dept)}", "with_dept": True}
        self.line = TEXT["line"].format(**self.fields)

    def add_gloss(self) -> None:
        """The gloss after the grade; a "(3 postings)" count joins it in one parenthetical, never two in a row."""
        if not (self.fields and self.gloss):
            return
        f = dict(self.fields)
        if f["copies"]:
            f["grade"] += TEXT["pay_gloss_copies"].format(gloss=esc(self.gloss), copies=f["n_copies"])
            f["copies"] = ""
        else:
            f["grade"] += TEXT["pay_gloss"].format(gloss=esc(self.gloss))
        self.line = TEXT["line"].format(**f)


def item(r, extra: str = "", note: str | None = None, sub: list[str] | None = None, as_written: bool = False,
         show_copies: bool = True) -> Item:
    """as_written: the title exactly as posted (the plain-language titles section); otherwise an all-caps title is
    shown in title case (titles.display_title). The titles section gets no pay gloss either: its parentheses are the
    title's problem, and a gloss would stack a second one."""
    copies = int(r.get("copies") or 1)
    cn = str(r["usajobsControlNumber"])
    title = r["positionTitle"] if as_written else display_title(r["positionTitle"])
    count = TEXT["copies"].format(copies=copies) if copies > 1 and show_copies else ""
    if count and extra.endswith(")"):    # "(listed to close Nov 25) (2 postings)": one parenthetical instead
        extra, count = extra[:-1] + TEXT["copies_joined"].format(copies=copies) + ")", ""
    fields = dict(title=esc(title), agency=esc(r["hiringAgencyName"] or r.get("hiringDepartmentName")),
                  grade=grade_label(r), extra=extra, copies=count,
                  cn=cn, url=job_url(cn), n_copies=copies)
    return Item(cn, TEXT["line"].format(**fields), esc(note) if note else None, list(sub or []),
                plan=str(r.get("payScale") or "").strip().upper(), gloss=None if as_written else pay_gloss(r),
                fields=fields, dept=department_to_show(r))


# hiringDepartmentName values that say nothing about the parent (the field's own catch-alls)
CATCH_ALL_DEPARTMENTS = {"Other Agencies and Independent Organizations", "Non-DOD And Other Support"}


def department_to_show(r) -> str | None:
    """The posting's hiringDepartmentName (the field itself, never a parent guessed from a name), unless it is blank,
    a catch-all, or already in the agency name ("Department of the Air Force"; "Department of Energy, Office of ...")."""
    d = " ".join(str(r.get("hiringDepartmentName") or "").split())
    agency = str(r.get("hiringAgencyName") or "")
    if not d or d in ("nan", "None") or d in CATCH_ALL_DEPARTMENTS or d.lower() in agency.lower():
        return None
    return d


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
         claude: bool = False, scope: str | None = None, intro: str | None = None) -> str:
    """The email body: the lead (if any), the top-item heading (text headings.top) over the opening item, then blocks of (heading level,
    heading or None, lines), ending in one line: topic-mail's footer, with "Written with Claude." when the email has
    any Claude-written or Claude-picked text (claude=True). What code checks is on the methods page."""
    out = ([esc(scope), ""] if scope else []) + ([intro, ""] if intro else []) + ([lead, ""] if lead else [])
    # scope: what the email includes; intro: what the topic is about (text intro.<slug>, written by hand,
    # so it is not escaped: it may carry a Markdown link to its source)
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
