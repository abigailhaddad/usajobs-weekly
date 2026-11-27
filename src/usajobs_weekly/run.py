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

from . import data, edits, posts, render, synth, verify
from . import select as sel

TOPICS = {  # key: (Buttondown tag, subject prefix)
    "senior-tech": ("Senior tech jobs", "Senior federal tech jobs"),
    "spc": ("Schedule Policy/Career jobs", "Schedule Policy/Career postings"),
    "weird": ("Weird jobs", "Weird federal jobs"),
    "short": ("Blink-and-you-missed-it jobs", "Blink-and-you-missed-it federal jobs"),
    "edits": ("Worst-edited job postings", "Worst-edited federal job postings"),
    "titles": ("Still Not Plain Language Job Titles", "Still Not Plain Language Job Titles"),
}


def last_full_week(today: dt.date) -> dt.date:
    monday = today - dt.timedelta(days=today.weekday())
    return monday - dt.timedelta(days=7)


def log(x) -> None:
    print(json.dumps(x, default=str), file=sys.stderr)


def agencies(wk: pd.DataFrame) -> set[str]:
    """Every agency and department name this week, for llm.check_sentence (named agency must be in the topic)."""
    names = set(wk["hiringAgencyName"].dropna()) | set(wk["hiringDepartmentName"].dropna())
    return {a for a in names if len(a) >= 6}




def build(key: str, week: dt.date, wk: pd.DataFrame, history: pd.DataFrame, use_llm: bool) -> dict | None:
    from . import llm  # imported only when building, so --help works without the SDK configured
    label = render.week_label(week)
    tag, subj = TOPICS[key]
    sections, intro, n = [], None, 0

    if key == "senior-tech":
        df = sel.collapse(sel.senior_tech(wk))
        n = int(df["copies"].sum())
        duty = {}  # control number -> one duty quoted from that posting's Duties section, checked in code
        if use_llm and n:
            df_quotes = df   # every job gets a duty quote (the user's call: they all need one)
            secs = [synth.duties_section(t) for t in df_quotes["text"]]
            picks = llm.pick_duties(list(zip(df_quotes["positionTitle"].astype(str), secs)))
            missing = []
            for i, (cn, t) in enumerate(zip(df_quotes["usajobsControlNumber"], df_quotes["text"])):
                why = ("no Duties section" if not secs[i] else "no pick" if i not in picks
                       else synth.duty_problem(picks[i], t))
                if why and secs[i]:      # one more try on its own: every senior tech job should get a duty
                    again = llm.pick_duties([(str(df_quotes["positionTitle"].iloc[i]), secs[i])], batch=1).get(0)
                    if again and not synth.duty_problem(again, t):
                        picks[i], why = again, None
                if why:
                    missing.append({"posting": cn, "reason": why, "pick": picks.get(i)})
                else:
                    duty[cn] = synth.as_posted(picks[i], t)
            log({"duty_quotes": {"shown": len(duty), "jobs": len(df), "asked": len(df_quotes), "missing": missing}})
        sections = [(a, [render.line(r, "", f"“{duty[r['usajobsControlNumber']]}”"
                                      if r["usajobsControlNumber"] in duty else None) for _, r in g.iterrows()])
                    for a, g in render.by_agency(df)]
        if use_llm and n:
            _, d0 = synth.senior_tech_facts(df, {})
            labels = llm.classify(d0, synth.SENIOR_TECH_KINDS, "the main kind of tech work")
            counts, digest = synth.senior_tech_facts(df, labels, duty)
            intro = llm.synthesis(key, digest, counts, synth.rows(df), agencies(wk), log=log)
    elif key == "short":
        df = sel.collapse(sel.short_window(wk))
        n = int(df["copies"].sum())
        def window(d: int) -> str:
            return "closed the day it opened" if d == 0 else f"{d}-day window"
        lines = [render.line(r, f" — {window(int(r['open_days']))}"
                             + (", closed early" if r["closed_early"] and int(r["open_days"]) > 0 else ""))
                 for _, r in
                 df.sort_values(["open_days", "positionTitle"]).iterrows()]
        sections = [("Opened this week, open 1 day or less", lines)]
        if use_llm and n:
            df = df.sort_values(["open_days", "positionTitle"])
            _, d0 = synth.blink_facts(df, {})
            labels = llm.classify(d0, synth.BLINK_KINDS, "the kind of work")
            counts, digest = synth.blink_facts(df, labels)
            intro = llm.synthesis(key, digest, counts, synth.rows(df), agencies(wk), log=log)
        unknown = sel.unknown_window(wk)
        print(json.dumps({"short_unknown_window_left_out": unknown["usajobsControlNumber"].tolist()}), file=sys.stderr)
    elif key == "weird":
        df = sel.collapse(sel.weird_jobs(wk, sel.rare_series_counts(history))).sort_values("prior_year_count")
        n = int(df["copies"].sum())
        lines = []
        for _, r in df.iterrows():
            note = llm.item_note(r["positionTitle"], r["hiringAgencyName"], r["text"]) if use_llm else None
            lines.append(render.line(r, "", note))   # how rare the series is stays on the methods page, not per job
        sections = [("Rare jobs posted this week", lines)]
        if use_llm and n:
            counts, digest = synth.weird_facts(df)
            intro = llm.synthesis(key, digest, counts, synth.rows(df), agencies(wk), log=log)
    elif key == "edits":

        h = edits.hits(wk)
        cands = edits.candidates(wk, h)
        posts = []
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
                errs = live  # an error copied from a template is still an error in this posting
                shown, rest = synth.pick_errors(errs)  # the telling kinds first; the count stays every error
                shown = [f"“{e.quote.strip()}” → {e.fix.strip()} ({e.kind})" for e in shown]
                more = f"…and {len(rest)} more" if rest else ""
            else:  # screen only: a preview for checking, never sent (count stays 0)
                own = h[h["usajobsControlNumber"] == r["usajobsControlNumber"]]
                errs = own.drop_duplicates("match")["match"].tolist()
                shown = [f"“{m}” ({k})" for m, k in own.drop_duplicates("match")[["match", "kind"]].values]
                more = f"…and {len(shown) - synth.SHOW} more" if len(shown) > synth.SHOW else ""
                shown = shown[:synth.SHOW]
            posts.append((len(errs), r, shown, more, errs))
        posts = sorted(posts, key=lambda x: -x[0])[:5]
        lines = []
        for k, r, shown, more, _ in posts:
            lines.append(render.line(r, f" — {k} error{'s' if k != 1 else ''}"))
            lines += [f"  - {render.esc(x)}" for x in shown] + ([f"  - {render.esc(more)}"] if more else [])
        tmpl = edits.template_errors(wk, h)
        tlines = [f"- “{render.esc(t.match)}”: copied into {t.postings:,} postings "
                  f"([example]({render.job_url(t.example)}))" for t in tmpl.itertuples()]
        sections = [("The most errors this week", lines), ("The same error in many postings this week", tlines)]
        n = len(posts) if use_llm else 0
        if use_llm and n:
            corpus = synth.Corpus(wk["usajobsControlNumber"], wk["text"], llm.norm)
            shared = {e.quote: corpus.postings_with(e.quote) for *_, errs in posts for e in errs}
            top = [(k, r, errs) for k, r, _, _, errs in posts]
            counts, digest = synth.edits_facts(top, len(wk), h["usajobsControlNumber"].nunique(), shared)
            rows = synth.rows(pd.DataFrame([r for _, r, _ in top]))
            intro = llm.synthesis(key, digest, counts, rows, agencies(wk),
                                  extra_quotes=tuple(e.fix for *_, errs in top for e in errs), log=log)
    elif key == "titles":
        from . import titles as tt
        d = tt.distinct_titles(wk)
        n = 0
        if use_llm and len(d):
            picks = llm.bad_titles(d["positionTitle"].tolist(), tt.ASK)
            # These come from every title in the week, not a topic list, so check them on usajobs.gov here.
            live = verify.check_all([(d.iloc[b.n]["usajobsControlNumber"], d.iloc[b.n]["positionTitle"]) for b in picks])
            lines, dropped = [], []
            for b in picks:
                r = d.iloc[b.n]
                if live[r["usajobsControlNumber"]]["state"] in ("gone", "canceled", "title_changed"):
                    dropped.append(r["usajobsControlNumber"])
                    continue
                p = llm.plain_title(r["positionTitle"], synth.duties_section(r["text"]))
                if p is None:
                    dropped.append(r["usajobsControlNumber"])
                    continue
                lines.append(render.line(r, f" ({b.kind})", f"In plain words: {p.plain}"))
                if len(lines) == tt.SHOW:
                    break
            log({"titles": {"distinct": len(d), "picked": len(picks), "shown": len(lines), "no_plain_title": dropped}})
            sections = [("This week's least plain job titles", lines)]
            n = len(lines)
    elif key == "spc":
        # Rules, no LLM: select.SPC_IS / SPC_MAYBE were written from every sentence the net matched over 8 weeks.
        cands = sel.spc_candidates(wk)
        keep, maybe, removed, undecided = [], [], [], []
        for _, r in cands.iterrows():
            v, sentence = sel.spc_verdict(r["positionTitle"], r["text"])
            if not v:
                undecided.append(r["usajobsControlNumber"])
                continue
            # The posting can be edited after it opens: check the sentence is still on the live page.
            page = edits.fetch_page(r["usajobsControlNumber"])
            title_rule = sentence == sel._norm(r["positionTitle"])
            live = None if page is None else (title_rule or llm.quote_in(sentence, page, min_len=20))
            note = f"“{sentence}”" + (" (live page not checked)" if live is None else "")
            if live is False:      # sentence edited away since posting: left out (the user doesn't want them listed)
                removed.append(r["usajobsControlNumber"])
            elif v == "is":
                keep.append(render.line(r, "", note))
            else:
                maybe.append(render.line(r, "", note))
        n = len(keep)
        sections = [("This position is in Schedule Policy/Career", keep),
                    ("May be, or only under a condition", maybe)]
        print(json.dumps({"spc_candidates": len(cands), "is": len(keep), "maybe": len(maybe), "edited_away_left_out": removed,
                          "not_listed": undecided, "audit_misses": sel.spc_audit_misses(wk)}, default=str),
              file=sys.stderr)
    subject = f"{subj}: week of {label}"
    return {"topic": tag, "subject": subject, "body": render.body(intro, sections, key, claude=use_llm and key != "spc"), "count": n,
            "edition": week.isoformat()}


def listed_postings(keys: list[str], wk: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Every posting any of these topics could list, by the same rules build() uses (code only, no LLM)."""
    parts = []
    if "senior-tech" in keys:
        parts.append(sel.senior_tech(wk))
    if "short" in keys:
        parts.append(sel.short_window(wk))
    if "weird" in keys:
        parts.append(sel.weird_jobs(wk, sel.rare_series_counts(history)))
    if "spc" in keys:
        parts.append(sel.spc_candidates(wk))
    if "edits" in keys:
        parts.append(edits.candidates(wk, edits.hits(wk)))
    # "titles" picks from every distinct title with the LLM; its postings are checked when the email is
    # built from the already-live-checked week (cancelled and removed postings are gone from `wk` by then).
    if not parts:
        return wk.iloc[0:0]
    return pd.concat(parts)[["usajobsControlNumber", "positionTitle"]].drop_duplicates("usajobsControlNumber")


def check_live(keys: list[str], wk: pd.DataFrame, history: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Check every posting the emails would list against usajobs.gov; drop gone and canceled ones, use the live
    title for renamed ones. Repeat until stable: dropping a posting can bring another into a topic."""
    results: dict[str, dict] = {}
    for _ in range(4):
        todo = listed_postings(keys, wk, history)
        todo = todo[~todo["usajobsControlNumber"].isin(results)]
        if todo.empty:
            break
        results.update(verify.check_all(list(zip(todo["usajobsControlNumber"], todo["positionTitle"]))))
        dead = {cn for cn, r in results.items() if r["state"] in ("gone", "canceled")}
        wk = wk[~wk["usajobsControlNumber"].isin(dead)].copy()
        for cn, r in results.items():
            if r["state"] == "title_changed" and r["live_title"]:
                wk.loc[wk["usajobsControlNumber"] == cn, "positionTitle"] = r["live_title"]
    summ = verify.summary(results)
    summ["removed"] = sorted(cn for cn, r in results.items() if r["state"] in ("gone", "canceled"))
    summ["renamed"] = {cn: r["live_title"] for cn, r in results.items() if r["state"] == "title_changed"}
    return wk.reset_index(drop=True), summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="usajobs-weekly")
    ap.add_argument("--week", help="Monday the week starts (default: last full week)")
    ap.add_argument("--topics", default=",".join(TOPICS))
    ap.add_argument("--mode", choices=["dry-run", "draft", "send"], default="dry-run")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--preview-to", action="append", default=[])
    ap.add_argument("--no-live-check", action="store_true",
                    help="skip checking postings against usajobs.gov (dry runs only; draft and send always check)")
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
    if a.no_live_check and a.mode != "dry-run":
        ap.error("--no-live-check is for dry runs only; drafts and sends are always checked against usajobs.gov")
    wk = data.load_week(week)
    tests = sel.test_postings(wk)
    print(json.dumps({"test_postings_left_out": wk.loc[tests, "usajobsControlNumber"].tolist()}), file=sys.stderr)
    wk = wk[~tests].reset_index(drop=True)
    history = data.load_history(week)
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.no_live_check:
        wk, live = check_live(keys, wk, history)
        (a.out / f"{week}_live-check.json").write_text(json.dumps(live, indent=2))
        print(json.dumps({"live_check": {k: v for k, v in live.items() if k != "renamed"}}), file=sys.stderr)
        if a.mode == "send" and not live["safe_to_send"]:
            print(f"NOT SENDING, saving drafts instead: {live['fetch_failed']} of {live['postings']} postings "
                  "could not be checked on usajobs.gov", file=sys.stderr)
            a.mode = "draft"
    for k in keys:
        e = build(k, week, wk, history, use_llm=not a.no_llm)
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
