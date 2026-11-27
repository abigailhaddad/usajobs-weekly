"""Build (and optionally send) the week's USAJobs topics.

    usajobs-weekly --week 2026-11-16 --topics senior-tech,spc,weird,short,edits --mode dry-run --out out/

--mode dry-run writes the emails to --out and sends nothing; draft saves checked Buttondown drafts;
send sends. The LLM steps need ANTHROPIC_API_KEY (or an `ant auth login` profile); --no-llm skips them
and leaves the Schedule P/C list unclassified (so it is never sent that way).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import data, posts, render
from . import select as sel

TOPICS = {  # key: (Buttondown tag, subject prefix)
    "senior-tech": ("Senior tech jobs", "Senior federal tech jobs"),
    "spc": ("Schedule Policy/Career jobs", "Schedule Policy/Career postings"),
    "weird": ("Weird jobs", "Weird federal jobs"),
    "short": ("Blink-and-you-missed-it jobs", "Blink-and-you-missed-it federal jobs"),
    "edits": ("Worst-edited job postings", "Worst-edited federal job postings"),
}


def last_full_week(today: dt.date) -> dt.date:
    monday = today - dt.timedelta(days=today.weekday())
    return monday - dt.timedelta(days=7)


def facts_line(name: str, this: int, prior: list[int], extra: str = "") -> str:
    return (f"{name}: {this} this week."
            + (f" Previous weeks, most recent first: {', '.join(map(str, prior))}." if prior else "")
            + (f" {extra}" if extra else ""))


def build(key: str, week: dt.date, wk: pd.DataFrame, history: pd.DataFrame, prior: dict, use_llm: bool) -> dict | None:
    from . import llm  # imported only when building, so --help works without the SDK configured
    label = render.week_label(week)
    tag, subj = TOPICS[key]
    sections, intro, n, how, extra = [], None, 0, "", ""

    if key == "senior-tech":
        df = sel.collapse(sel.senior_tech(wk))
        n = int(df["copies"].sum())
        sections = [(a, [render.line(r) for _, r in g.iterrows()]) for a, g in render.by_agency(df)]
        top = df["hiringAgencyName"].value_counts().head(3)
        extra = "Most postings: " + "; ".join(f"{a} {c}" for a, c in top.items()) + "."
        how = ("GS-14 and up (top of the advertised grade range) or a senior pay plan (ES, SL, ST, IE, EX), in "
               "series 2210, 1550, 0854, 1560 or 1515, opened this week.")
    elif key == "short":
        df = sel.collapse(sel.short_window(wk))
        n = int(df["copies"].sum())
        lines = [render.line(r, f" — open {int(r['open_days'])} day{'s' if r['open_days'] != 1 else ''}"
                             + (", closed early" if r["closed_early"] else "")) for _, r in
                 df.sort_values(["open_days", "positionTitle"]).iterrows()]
        sections = [("Opened this week, open under 4 days", lines)]
        extra = f"{int(df['closed_early'].sum())} of them closed before their posted closing date."
        how = ("GS-13 and up, opened this week, open fewer than 4 days counting from the open date to the "
               "posted close date or, when USAJobs shows an earlier expiration, that date. Cancelled postings "
               "are left out.")
    elif key == "weird":
        df = sel.collapse(sel.weird_jobs(wk, sel.rare_series_counts(history))).sort_values("prior_year_count")
        n = int(df["copies"].sum())
        lines = []
        for _, r in df.iterrows():
            note = llm.item_note(r["positionTitle"], r["hiringAgencyName"], r["text"]) if use_llm else None
            lines.append(render.line(r, f" — series {r['rare_series']}, posted {int(r['prior_year_count'])} "
                                        f"time{'s' if r['prior_year_count'] != 1 else ''} in the year before", note))
        sections = [("Rare jobs posted this week", lines)]
        how = "Postings in an occupational series that was posted fewer than 10 times in the 365 days before this week."
    elif key == "edits":
        from . import edits
        h = edits.hits(wk)
        cands = edits.candidates(wk, h)
        posts = []
        week_norm = edits.normalized_texts(wk) if use_llm else []
        for _, r in cands.iterrows():
            if use_llm:
                page = edits.fetch_page(r["usajobsControlNumber"])
                if page is None:  # can't confirm on the live page: leave the posting out
                    print(f"edits: {r['usajobsControlNumber']} page not fetched, left out", file=sys.stderr)
                    continue
                errs = llm.copyedit(r["positionTitle"], r["hiringAgencyName"], str(r["text"]))
                live = [e for e in errs if llm.quote_in(e.quote, page, min_len=6)]
                if len(live) < len(errs):
                    print(f"edits: {r['usajobsControlNumber']} dropped {len(errs) - len(live)} not on the live page: "
                          + "; ".join(e.quote for e in errs if e not in live), file=sys.stderr)
                # An error whose quote is in 3+ of this week's postings is a template error, not this posting's own.
                errs = [e for e in live if edits.postings_containing(week_norm, e.quote) < edits.TEMPLATE_MIN]
                if len(errs) < len(live):
                    print(f"edits: {r['usajobsControlNumber']} {len(live) - len(errs)} template errors moved out", file=sys.stderr)
                shown = [f"“{e.quote.strip()}” → {e.fix.strip()}" for e in errs]
            else:  # screen only: a preview for checking, never sent (count stays 0)
                own = h[(h["usajobsControlNumber"] == r["usajobsControlNumber"]) & ~h["template"]]
                errs = own.drop_duplicates("match")["match"].tolist()
                shown = [f"“{m}” ({k})" for m, k in own.drop_duplicates("match")[["match", "kind"]].values]
            posts.append((len(errs), r, shown))
        posts = sorted(posts, key=lambda x: -x[0])[:5]
        lines = []
        for k, r, shown in posts:
            lines.append(render.line(r, f" — {k} error{'s' if k != 1 else ''}"))
            lines += [f"  - {render.esc(x)}" for x in shown[:8]] + ([f"  - …and {k - 8} more"] if k > 8 else [])
        tmpl = edits.template_errors(wk, h)
        tmpl_top, tmpl_n = (tmpl.iloc[0]["match"], int(tmpl.iloc[0]["postings"])) if len(tmpl) else ("", 0)
        tlines = [f"- “{render.esc(t.match)}”: in {t.postings} postings from {t.agencies} "
                  f"agenc{'ies' if t.agencies != 1 else 'y'}, e.g. {render.job_url(t.example)}"
                  for t in tmpl.itertuples()]
        sections = [("The most errors this week", lines), ("Copied into many postings", tlines)]
        n = len(posts) if use_llm else 0
        counts = [k for k, _, _ in posts]
        extra = (f"{len(wk):,} postings opened this week. {h.loc[~h['template'], 'usajobsControlNumber'].nunique():,} "
                 f"had at least one error of their own (not copied from a shared template). The {len(posts)} listed "
                 f"had the most: {', '.join(map(str, counts))} errors each."
                 + (f" The most-copied template error, “{tmpl_top}”, was in {tmpl_n:,} postings." if tmpl_n else ""))
        how = ("A code screen finds misspellings, run-together words, doubled words, missing spaces, leftover "
               "template text and garbled characters, and ranks postings by errors of their own (an error whose "
               "surrounding text is in 3 or more postings counts as a template error and is listed separately). "
               "Claude copyedits the top 10 for clear errors only, leaving out judgment calls; every error shown is "
               "quoted word for word from the posting and found on the live usajobs.gov page, both checked in code.")
    elif key == "spc":
        if not use_llm:
            print("spc: skipped (needs the LLM to read each candidate)", file=sys.stderr)
            return None
        cands = sel.spc_candidates(wk)
        keep, maybe, dropped = [], [], []
        for _, r in cands.iterrows():
            j = llm.classify_spc(r["positionTitle"], r["hiringAgencyName"], r["spc_context"],
                                 str(r["positionTitle"]) + " " + str(r["text"]))
            if j is None:
                dropped.append((r["usajobsControlNumber"], "quote not found in posting"))
            elif j.verdict == "position_is_schedule_pc":
                keep.append(render.line(r, "", f"{j.what_the_job_does} “{j.quote}”".strip()))
            elif j.verdict == "position_may_be_schedule_pc":
                maybe.append(render.line(r, "", f"{j.what_the_job_does} “{j.quote}”".strip()))
            else:
                dropped.append((r["usajobsControlNumber"], j.verdict))
        n = len(keep)
        sections = [("This position is in Schedule Policy/Career", keep),
                    ("May be, or only under a condition", maybe)]
        extra = f"{len(maybe)} more say the position may be in Schedule Policy/Career."
        how = ("Every posting that mentions Schedule Policy/Career in any spelling (P/C, Policy/Career, "
               "policy-influencing, confidential/policy-determining) is read by Claude, which decides whether the "
               "position itself is in it and quotes the sentence that says so; a quote that is not in the posting "
               "word for word drops the posting. Eligibility lines, SES boilerplate and Schedule C notices are left out.")
        print(json.dumps({"spc_candidates": len(cands), "kept": len(keep), "maybe": len(maybe),
                          "dropped": [str(d) for d in dropped],
                          "audit_misses": sel.spc_audit_misses(wk)}, default=str), file=sys.stderr)

    if use_llm and n:
        intro = llm.intro(subj, facts_line(subj, n, prior.get(key, []), extra))
    subject = f"{subj}: week of {label}" + (f" ({n})" if n else "")
    return {"topic": tag, "subject": subject, "body": render.body(intro, sections, how), "count": n,
            "edition": week.isoformat()}


def prior_counts(week: dt.date, keys: list[str], weeks: int = 4) -> dict:
    """Counts for the previous weeks, for the intro's comparison (senior-tech, short, weird only)."""
    out = {k: [] for k in keys}
    history = data.load_history(week - dt.timedelta(days=7 * weeks))
    for i in range(1, weeks + 1):
        w = week - dt.timedelta(days=7 * i)
        wk = data.load_week(w)
        if "senior-tech" in out:
            out["senior-tech"].append(len(sel.senior_tech(wk)))
        if "short" in out:
            out["short"].append(len(sel.short_window(wk)))
        if "weird" in out:
            out["weird"].append(len(sel.weird_jobs(wk, sel.rare_series_counts(history))))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="usajobs-weekly")
    ap.add_argument("--week", help="Monday the week starts (default: last full week)")
    ap.add_argument("--topics", default=",".join(TOPICS))
    ap.add_argument("--mode", choices=["dry-run", "draft", "send"], default="dry-run")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--preview-to", action="append", default=[])
    ap.add_argument("--example", action="store_true",
                    help="label drafts as examples (subject and edition), so they never count as that week's edition")
    a = ap.parse_args(argv)
    if a.preview_to and a.mode != "draft":
        ap.error("--preview-to needs --mode draft (a test copy of a draft, never a send)")
    week = dt.date.fromisoformat(a.week) if a.week else last_full_week(dt.date.today())
    if week.weekday() != 0:
        ap.error("--week must be a Monday")
    if not a.no_llm and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        ap.error("ANTHROPIC_API_KEY is empty; set it, or pass --no-llm")
    keys = [k.strip() for k in a.topics.split(",") if k.strip()]
    for k in keys:
        if k not in TOPICS:
            ap.error(f"unknown topic {k}; known: {', '.join(TOPICS)}")
    wk = data.load_week(week)
    history = data.load_history(week)
    prior = prior_counts(week, [k for k in keys if k not in ("spc", "edits")]) if not a.no_llm else {}
    a.out.mkdir(parents=True, exist_ok=True)
    for k in keys:
        e = build(k, week, wk, history, prior, use_llm=not a.no_llm)
        if e is None:
            continue
        (a.out / f"{week}_{k}.md").write_text(e["subject"] + "\n\n" + e["body"])
        print(json.dumps({"topic": e["topic"], "count": e["count"], "file": str(a.out / f"{week}_{k}.md")}))
        if a.mode != "dry-run" and e["count"]:
            from topic_mail import send
            subject = ("[Example] " if a.example else "") + e["subject"]
            edition = e["edition"] + ("-example" if a.example else "")
            r = send(e["topic"], subject[:250], e["body"], edition=edition, mode=a.mode,
                     preview_to=a.preview_to or None)
            print(json.dumps({"topic": e["topic"], **{x: r.get(x) for x in ("action", "id", "status")}}))
            if a.mode == "send" and not a.example and posts.was_sent(r):
                p = posts.write_post(Path("."), e["topic"], k, e["edition"], e["subject"], e["body"])
                print(json.dumps({"post": str(p)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
