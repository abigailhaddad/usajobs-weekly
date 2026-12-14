"""The rules that pick each topic's postings out of one week. Pure functions on a DataFrame.

Fields that look useful but aren't: teleworkEligible is "N" on every row and whoMayApply is always
null (checked 2026-11-27), so nothing here reads them.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd
import yaml

TECH_SERIES = {"2210", "1550", "0854", "1560", "1515"}
_PAY = yaml.safe_load((Path(__file__).with_name("pay_equivalents.yaml")).read_text())
GS_LIKE = set(_PAY["identity"]["plans"])
SENIOR_PLANS = set(_PAY["senior"]["plans"])
SENIOR = 16   # "above GS-15"


def _grade_key(g) -> str:
    s = str(g or "").strip().upper()
    return str(int(s)) if s.isdigit() else s


NO_EQUIVALENCE = set(_PAY.get("no_equivalence") or {})
UNSOURCED = set(_PAY.get("unsourced") or {})
SALARY_RULE_PLANS = (NO_EQUIVALENCE | UNSOURCED) - {"SV"}   # judged by pay, not grade (gs_step1_2026)


def _grade_table(plan: str, agency) -> dict:
    """A plan's grade table. Plans whose letters mean different bands at different agencies (DoD labs) keep
    one table per hiringAgencyName under "agencies"; an agency not listed there gets no table."""
    table = (_PAY.get("plans") or {}).get(plan) or {}
    if "agencies" in table:
        table = table["agencies"].get(str(agency or "").strip()) or {}
    return table


def _band(v) -> tuple[int, int]:
    if v == "senior":
        return SENIOR, SENIOR
    if isinstance(v, list):
        return int(v[0]), int(v[1])
    return int(v), int(v)


# TSA SV: the posting's own statement, e.g. "SV-K Pay Band (equivalent to GS-15)", "SV-D pay band (equivalent to
# the GS-5/6)", "SV-J (GS-14)". Messy spacing seen in real postings: "SV- H", "SV -I", "Pa y Band".
_GS = r"(?:FG\s*/\s*)?GS[-\s]?(\d{1,2})(?:\s*(?:/|-|to|through)\s*(?:GS[-\s]?)?(\d{1,2}))?\b"


def sv_statement(text, band) -> tuple[int, int] | None:
    """(low, high) GS grades an SV posting's text states for its own band, or None if it states none. Several
    statements: lowest low, highest high."""
    t = " ".join(str(text or "").split())
    band = _grade_key(band)
    found = []
    for m in re.finditer(rf"\bSV\s*-?\s*(?:\d{{4}}\s*-\s*)?0?{re.escape(band)}\b(?![-/]?\w)", t):
        after = t[m.end():m.end() + 70]
        a = re.match(r"\s*(?:pa\s?y\s*band|band|level|grade)?\s*[,(]?\s*(?:\(|/|,)?\s*(?:which\s+is\s+)?"
                     r"(?:equivalent|equiv\.?|equal|comparable)?\s*(?:to\s+)?(?:the\s+|a\s+)?" + _GS, after, re.I)
        if a and re.search(r"equiv|equal|compar|\(|/", after[:a.start(1)], re.I):
            found.append((int(a.group(1)), int(a.group(2) or a.group(1))))
            continue
        b = re.search(_GS + r"\s*(?:\(|/|or\s+)\s*$", t[max(0, m.start() - 40):m.start()])
        if b:
            found.append((int(b.group(1)), int(b.group(2) or b.group(1))))
    found = [(lo, hi) for lo, hi in found if 1 <= lo <= hi <= 15]
    return (min(f[0] for f in found), max(f[1] for f in found)) if found else None


def gs_range(plan, max_grade, agency=None, text=None) -> tuple[int, int] | None:
    """(low, high) GS grades this posting's top grade or band is equivalent to (16 = above GS-15), or None if
    unknown or if the plan has no grade equivalence (no_equivalence / unsourced: see salary_meets)."""
    plan = str(plan or "").strip().upper()
    if plan in GS_LIKE:
        g = grade(max_grade)
        return (g, g) if g is not None else None
    if plan in SENIOR_PLANS:
        return SENIOR, SENIOR
    if plan == "SV":
        return sv_statement(text, max_grade)
    table = _grade_table(plan, agency)
    v = {_grade_key(k): v for k, v in table.items() if k != "source"}.get(_grade_key(max_grade))
    return _band(v) if v is not None else None


def gs_equivalent(plan, max_grade, agency=None, text=None) -> int | None:
    """The LOW end of gs_range: a band counts toward a cutoff only if all of it is at or above the cutoff
    (the user's rule, 2026-11-27). NH-4 (GS-14 to 15) -> 14."""
    r = gs_range(plan, max_grade, agency, text)
    return r[0] if r else None


# ── salary rule for pay systems with no grade equivalence ─────────────────────────────────────────────────
STEP1 = {k: (int(v[0]), int(v[1])) for k, v in (_PAY.get("gs_step1_2026") or {}).items()}   # locality -> (GS-14, GS-15)


def _norm_place(s: str) -> str:
    s = str(s).lower().replace("&", "and")
    s = re.sub(r"\bsaint\b", "st", s)
    s = re.sub(r"\bste\.?\b", "ste", s)
    s = re.sub(r"\bst\.", "st", s)
    s = re.sub(r"\bft\.?\b", "fort", s)
    s = re.sub(r"\bmt\.?\b", "mount", s)
    s = re.sub(r"\bair force base\b", "afb", s)
    s = re.sub(r"[.'’]", "", s)
    s = re.sub(r"[-–/]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _load_places() -> dict[tuple[str, str], list[str]]:
    """(state name, normalized place) -> locality codes, for places outside Rest of U.S. (built 2026-11-27 from
    OPM's 2026 locality area definitions and Census 2020 place/county-subdivision-by-county code lists)."""
    with Path(__file__).with_name("gs_localities_2026.csv").open(newline="") as f:
        return {(r["state"], r["place"]): r["localities"].split() for r in csv.DictReader(f)}


_PLACES = _load_places()


def localities(locations) -> list[str | None]:
    """Locality pay area per listed location: a code from gs_step1_2026, "GS" for a duty station outside the
    U.S. (no locality pay), or None when it can't be determined (the caller uses Rest of U.S.)."""
    if isinstance(locations, str):
        try:
            locations = json.loads(locations)
        except ValueError:
            locations = []
    out = []
    for loc in locations if isinstance(locations, list) else []:
        country = str(loc.get("positionLocationCountry") or "")
        state = str(loc.get("positionLocationState") or "")
        city = str(loc.get("positionLocationCity") or "")
        if country and country != "United States":
            out.append("GS")
        elif state in ("Alaska", "Hawaii"):
            out.append("AK" if state == "Alaska" else "HI")
        else:
            hit = None
            for cand in [city] + [c for c in city.split(",") if "," in city]:
                hit = _PLACES.get((state, _norm_place(cand)))
                if hit:
                    break
            out.append(min(hit, key=lambda c: STEP1[c]) if hit else None)
    return out


def step1_floor(locations, gs: int) -> int:
    """The GS step-1 rate for grade gs (14 or 15) that a posting's bottom salary must reach: the lowest among its
    locations; Rest of U.S. for a location whose locality isn't on file (most of the country is RUS anyway)."""
    rates = [STEP1[c or "RUS"][gs - 14] for c in localities(locations)] or [STEP1["RUS"][gs - 14]]
    return min(rates)


def salary_meets(plan, salary_type, min_salary, locations, gs: int) -> bool:
    """Salary rule for no_equivalence / unsourced plans (not SV): Per Year and the BOTTOM of the advertised range
    at least the GS step-1 rate for grade gs in the posting's locality (the user's rule, 2026-11-27)."""
    if str(plan or "").strip().upper() not in SALARY_RULE_PLANS or gs not in (14, 15):
        return False
    if salary_type != "Per Year" or min_salary is None or pd.isna(min_salary):
        return False
    return float(min_salary) >= step1_floor(locations, gs)


def _col(df: pd.DataFrame, name: str):
    return df[name] if name in df else [None] * len(df)


def _agencies(df: pd.DataFrame):
    return _col(df, "hiringAgencyName")


def at_least_gs(df: pd.DataFrame, gs: int, grade_col: str = "maximumGrade") -> pd.Series:
    """GS-gs or equivalent and up: the low end of the grade equivalence, or the salary rule for plans with none.
    grade_col: the grade read, the top of the advertised range (maximumGrade) or its start (minimumGrade)."""
    out = []
    for p, g, a, t, st, lo, locs in zip(df["payScale"], df[grade_col], _agencies(df), _col(df, "text"),
                                       _col(df, "salaryType"), _col(df, "minimumSalary"),
                                       _col(df, "positionLocations")):
        eq = gs_equivalent(p, g, a, t)
        out.append(eq >= gs if eq is not None else salary_meets(p, st, lo, locs, gs))
    return pd.Series(out, index=df.index, dtype=bool)


def unknown_pay(df: pd.DataFrame) -> list[str]:
    """Plan/grade pairs seen with no GS equivalent on file (logged, so gaps in the crosswalk are visible).
    Plans judged by the salary rule are left out. For a plan keyed by agency, the agency is added, since the
    same band means different grades at different agencies; an SV posting whose text states no GS equivalent
    is logged as such."""
    out = set()
    for p, g, a, t in zip(df["payScale"], df["maximumGrade"], _agencies(df), _col(df, "text")):
        plan = str(p or "").strip().upper()
        if plan in SALARY_RULE_PLANS or gs_equivalent(p, g, a, t) is not None:
            continue
        keyed = "agencies" in ((_PAY.get("plans") or {}).get(plan) or {})
        note = f" ({a})" if keyed else " (no GS statement in text)" if plan == "SV" else ""
        out.add(f"{p}-{_grade_key(g)}" + note)
    return sorted(out)


def series(v) -> list[str]:
    """Series codes from jobCategories (a JSON string or list of {"series": "2210"})."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return []
    return [str(x.get("series")) for x in v if isinstance(x, dict) and x.get("series")]


def grade(v) -> int | None:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _day(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str[:10], errors="coerce")


def cancelled(df: pd.DataFrame) -> pd.Series:
    """Cancelled as of when the data was collected. (Later cancellations: run.check_live, on the live page.)"""
    return df["positionOpeningStatus"].eq("Job canceled")


def senior_tech(df: pd.DataFrame) -> pd.DataFrame:
    """GS-15 or equivalent and up at both ends of the advertised range (other pay plans by pay_equivalents.yaml),
    in a tech series. Not cancelled. A career ladder that tops out at GS-15 but starts lower (GS-7–15, GS-14–15)
    is out: the job may be filled at its starting grade (the user's rule, 2026-11-29)."""
    tech = df["jobCategories"].map(lambda v: bool(TECH_SERIES & set(series(v))))
    return df[tech & senior_at_start(df, 15) & ~cancelled(df)]


def open_days(df: pd.DataFrame) -> pd.Series:
    """Days a posting was actually open: to its close date, or its expire date when that is earlier.
    An expire date before the close date is how an early closure shows up (checked on 3 postings whose
    live pages said "This job announcement has closed" while the close date was still ahead)."""
    o, c, x = _day(df["positionOpenDate"]), _day(df["positionCloseDate"]), _day(df["positionExpireDate"])
    d = (pd.concat([c, x], axis=1).min(axis=1) - o).dt.days
    # An expire date before the open date can't be a real window (139 of 43,644 postings, Sep 28 –
    # Nov 22, 2026). The live pages say these closed early but not when, so the window is unknown.
    return d.where(d >= 0)


def closed_early(df: pd.DataFrame) -> pd.Series:
    return _day(df["positionExpireDate"]) < _day(df["positionCloseDate"])


BLINK_MAX_DAYS = 2    # open fewer than 2 days: 1 day or less (the user's cut, 2026-11-27)
BLINK_MIN_GRADE = 14  # GS-14 or equivalent and up


def senior_at_start(df: pd.DataFrame, gs: int) -> pd.Series:
    """GS-gs or equivalent and up at both ends of the advertised range: a range that reaches gs but starts lower
    (GS-13–14, GS-7–15) is out, since the job may be filled at its starting grade (the user's rule, 2026-11-29,
    first for senior tech, then Blink)."""
    return at_least_gs(df, gs) & at_least_gs(df, gs, "minimumGrade")


def short_window(df: pd.DataFrame, max_days: int = BLINK_MAX_DAYS, min_grade: int = BLINK_MIN_GRADE) -> pd.DataFrame:
    """Open fewer than max_days (1 day or less), GS-14 or equivalent and up at both ends of the advertised range
    (senior_at_start), not cancelled. Any hiring path."""
    d = open_days(df)
    gs = senior_at_start(df, min_grade)
    out = df[d.lt(max_days) & gs & ~cancelled(df)].copy()  # unknown windows (NaN) are out
    out["open_days"] = d[out.index].astype(int)
    out["closed_early"] = closed_early(out)
    return out


def rare_series_counts(history: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in history["jobCategories"]:
        for s in set(series(v)):
            counts[s] = counts.get(s, 0) + 1
    return counts


def weird_jobs(df: pd.DataFrame, counts: dict[str, int], below: int = 10) -> pd.DataFrame:
    """Postings in a series posted fewer than `below` times in the prior year. Not cancelled."""
    def rarest(v):
        ss = series(v)
        return min(((counts.get(s, 0), s) for s in ss), default=(None, None))
    r = df["jobCategories"].map(rarest)
    out = df[r.map(lambda t: t[0] is not None and t[0] < below) & ~cancelled(df)].copy()
    out["rare_series"] = r[out.index].map(lambda t: t[1])
    out["prior_year_count"] = r[out.index].map(lambda t: t[0])
    return out


# Schedule Policy/Career. A wide net on purpose; the LLM then reads each hit in context (llm.py), because
# the same words also appear in eligibility lines ("if you are currently serving in a Schedule P/C
# position"), SES boilerplate ("policy-making, policy-determining, or other executive functions") and
# Schedule C notices. Spellings seen in Sep-Nov 2026: "Schedule Policy/Career", "Schedule P/C",
# "policy-influencing", "confidential, policy-determining".
SPC_NET = re.compile(
    r"sched(?:ule|\.)?\s*[-:]?\s*(?:p\s*/\s*c\b|p\.\s*c\.|policy\s*(?:[/\\\-–—&+]|and|or)?\s*career)"
    r"|policy\s*/\s*career"
    r"|policy[\s\-–—]*influenc\w*"
    r"|confidential\s*,?\s*(?:or\s+)?policy[\s\-–—]*(?:determin|mak|advoc)\w*"
    r"|policy[\s\-–—]*determining",
    re.I)
# Looser still: anything here that SPC_NET misses is printed in the run log, so a new spelling is noticed.
SPC_AUDIT = re.compile(r"policy\s*[/\\&+\-–—]\s*career|sched\w*\W{0,4}p\W{0,2}c\b|schedule\s+[fg]\b", re.I)


def _norm(t) -> str:
    return re.sub(r"\s+", " ", str(t or ""))


def spc_candidates(df: pd.DataFrame, context: int = 300) -> pd.DataFrame:
    """Postings whose title or text matches SPC_NET, with the text around each match for the LLM."""
    rows = []
    df = df[~cancelled(df)]
    for i, r in df.iterrows():
        t = _norm(r["positionTitle"]) + " \n " + _norm(r["text"])
        spans = [t[max(0, m.start() - context): m.end() + context] for m in SPC_NET.finditer(t)]
        if spans:
            rows.append((i, " … ".join(spans[:4])))
    out = df.loc[[i for i, _ in rows]].copy()
    out["spc_context"] = [c for _, c in rows]
    return out


# ── Schedule Policy/Career verdicts by rule ──────────────────────────────────
# Written from every distinct sentence the net matched over 8 weeks (Sep 28 – Nov 22, 2026: 126 sentences,
# 471 matches). A posting is "is" if any IS rule matches, else "maybe" if a MAYBE rule does, else it isn't
# listed. Sentences that only mention P/C (eligibility lines like "current USCIS Schedule Policy/Career
# employees with competitive status", explanations of what P/C means, Schedule C notices, SES boilerplate)
# match no rule. A posting the net catches that no rule decides is printed in the run log for review.
_PC = r"sch(?:edule|\.)?\s*(?:policy\s*/\s*career|p\s*/\s*c)\b"
SPC_IS = [re.compile(p, re.I) for p in [
    rf"serving\s+in\s+a\s+position\s+in\s+{_PC}",                       # "you will be serving in a position in …"
    rf"assigned\s+to\s+a\s+position\s+within\s+the\s+{_PC}",
    rf"(?:this|the)\s+(?:position|role)\s+is\s+(?:in\s+(?:the\s+)?(?:execpted|excepted)\s+service\s+)?"
    rf"(?:in|designated\s+(?:under|as\s+part\s+of)|classified\s+under|covered\s+by(?:\s+the)?)\s+{_PC}",
    rf"this\s+is\s+a\s+{_PC}\s+(?:position|of\s+the\s+excepted\s+service\s+(?:position|appointment))",
    rf"excepted\s+service\s+position\s*-\s*{_PC}\s+position",           # DoWEA / PACAF header
    rf"appointed\s+under\s+{_PC}",
    rf"evaluated\s+under\s+{_PC}\s+excepted\s+service\s+appointment",
    rf"appointment\s+under\s+{_PC}\s+authority",
    rf"position\s+(?:is\s+)?in\s+the\s+(?:execpted|excepted)\s+service\s+{_PC}",  # "is in the Execpted Service Schedule Policy/Career"
]]
SPC_MAYBE = [re.compile(p, re.I) for p in [
    rf"potentially\s+meeting\s+the\s+requirements\s+of\s+{_PC}",
    rf"designation\s+will\s+be\s+updated\s+to\s+{_PC}",
    rf"designates\s+the\s+position\s+as\s+\W?{_PC}",
    r"position\s+designated\s+as\s+policy[\s\-–—]*influencing",          # P/C in substance, not by name
]]
SPC_TITLE = re.compile(rf"\(\s*{_PC}\s*\)", re.I)                         # "Supervisory Budget Analyst (Schedule Policy/Career)"


def _sentence(t: str, m: re.Match) -> str:
    a = max(t.rfind(". ", 0, m.start()) + 2, t.rfind("\n", 0, m.start()) + 1, 0)
    colon = t.rfind(": ", a, m.start())          # drop a heading run into the sentence ("Additional information …: ")
    if colon >= 0:
        a = colon + 2
    b = t.find(". ", m.end())
    return t[a: len(t) if b < 0 else b + 1].strip()


def spc_verdict(title: str, text: str) -> tuple[str | None, str]:
    """("is" | "maybe" | None, the deciding sentence, quoted from the posting)."""
    if SPC_TITLE.search(_norm(title)):
        return "is", _norm(title)
    t = _norm(text)
    for rules, v in ((SPC_IS, "is"), (SPC_MAYBE, "maybe")):
        for rx in rules:
            m = rx.search(t)
            if m:
                return v, _sentence(t, m)
    return None, ""


def spc_audit_misses(df: pd.DataFrame) -> list[tuple[str, str]]:
    """(control number, matched text) for loose-pattern hits that SPC_NET did not catch."""
    out = []
    for _, r in df.iterrows():
        t = _norm(r["positionTitle"]) + " \n " + _norm(r["text"])
        if SPC_NET.search(t):
            continue
        m = SPC_AUDIT.search(t)
        if m:
            out.append((str(r["usajobsControlNumber"]), t[max(0, m.start() - 80): m.end() + 80]))
    return out


def collapse(df: pd.DataFrame) -> pd.DataFrame:
    """One row per identical posting (same title, agency, grade range): agencies often post the same job
    several times (e.g. once per hiring path). Keeps the first and counts the rest in `copies`."""
    key = (df["positionTitle"].fillna("").str.strip().str.lower() + "|" + df["hiringAgencyName"].fillna("")
           + "|" + df["payScale"].fillna("") + df["minimumGrade"].astype(str) + "-" + df["maximumGrade"].astype(str))
    out = df.assign(_k=key).groupby("_k", sort=False, as_index=False).head(1).copy()
    out["copies"] = key.value_counts()[out["_k"]].to_numpy()
    return out.drop(columns="_k")


def unknown_window(df: pd.DataFrame, min_grade: int = BLINK_MIN_GRADE) -> pd.DataFrame:
    """GS-14+ postings (both ends, as in short_window) whose window can't be known (expire date before open date):
    left out of short_window."""
    gs = senior_at_start(df, min_grade)
    return df[open_days(df).isna() & _day(df["positionOpenDate"]).notna() & gs]


# Test postings agencies put up while setting up USA Staffing / USA Hire (checked 2026-11-27 over Sep 28 –
# Nov 22, 2026). They are public on USAJobs but aren't jobs, so no topic lists them.
_TEST_DUTIES = re.compile(r"Testing USA Hire batteries|This is a test announcement|Please do not apply\.?\s*$|^\s*test\.?\s*$", re.I)
_TEST_TITLE = re.compile(r"\bBAND TESTING\b|\bDo Not Apply\b|\bSmoke Test", re.I)   # FCC "2026.3 Release Smoke Testing - Do Not Apply" (Dec 2026)


def test_postings(df: pd.DataFrame) -> pd.Series:
    from .synth import duties_section
    duties = df["text"].map(duties_section) if "text" in df else pd.Series("", index=df.index)
    return duties.str.contains(_TEST_DUTIES) | df["positionTitle"].astype(str).str.contains(_TEST_TITLE)
