"""Build (and optionally send) the week's USAJobs topics.

    usajobs-weekly --week 2026-11-16 --topics senior-tech,spc,short,usajobs-oddities --mode dry-run --out out/

--mode dry-run writes the emails to --out and sends nothing; draft saves checked Buttondown drafts;
send sends; send-saved sends the drafts already saved for the week, unchanged. The LLM steps need ANTHROPIC_API_KEY (or an `ant auth login` profile); --no-llm skips them
(no openings or notes; the oddities email is then a preview with count 0, so it is never sent that way).

Each topic gets its own topic_mail.LLMCheck (llm.CHECK while it is built), passed to send(). A send is held (draft
saved, exit 3) when one of that topic's model calls fell back after an API failure (subject, note shortening), or the
run is a send with --no-llm. Whole-run problems (the live check can't confirm the week, the data looks incomplete)
already hold every topic. One posting whose live page won't fetch (edits, titles) or that the model refuses is
logged (llm_checks notes) and doesn't hold; more than half of the postings a topic tried to read failing does.
A topic with nothing to send that had a hold-worthy problem also fails the run instead of passing quietly. Calls
that raise stop the whole run before anything is sent, as before.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from topic_mail import HELD_EXIT, HeldSend, LLMCheck, posts, quiet_exit

from . import data, edits, render, subject, synth, verify
from . import select as sel

T = render.TEXT                  # every word of the emails: the text: section of prompts.yaml
# exit code when the Claude spending limit is reached: not 3 (HELD_EXIT, a held send, which saves drafts), so the step
# and the run fail
CAP_EXIT = 4
TOPICS = T["topics"]             # key: {tag: Buttondown tag, name: readable name, the subject's start}
H = T["headings"]


def last_full_week(today: dt.date) -> dt.date:
    monday = today - dt.timedelta(days=today.weekday())
    return monday - dt.timedelta(days=7)


def unsent(keys: list[str], week: dt.date) -> list[str]:
    """The topics whose edition for this week Buttondown does not already have sent or scheduled. A second run (the
    automatic same-day retry) then builds, and spends on the model for, only the topics that still need it; send()
    would skip a sent edition anyway, after the model calls were paid for. If Buttondown can't be asked, every topic
    is kept: the build and send() proceed as before."""
    from topic_mail.core import DONE, find_edition
    out = []
    for k in keys:
        try:
            done = [e for e in find_edition(TOPICS[k]["tag"], week.isoformat()) if e.get("status") in DONE]
        except Exception as exc:   # noqa: BLE001
            print(f"could not check Buttondown for {k} ({exc}); building it", file=sys.stderr)
            done = []
        if done:
            print(f"{k}: the {week} edition is already {done[0].get('status')}; skipping it", file=sys.stderr)
        else:
            out.append(k)
    return out


def send_saved(keys: list[str], week: dt.date) -> int:
    """Send the drafts already saved in Buttondown for this week, exactly as they are, and save each as a post.
    For a week that was held and then checked by hand. Nothing is built. Every topic must have one draft (or be
    sent already) before the first one goes."""
    from topic_mail import core
    key = os.environ["BUTTONDOWN_API_KEY"]
    emails = []
    for k in keys:
        tag, edition = TOPICS[k]["tag"], week.isoformat()
        found = core.find_edition(tag, edition, key)
        done = [e for e in found if e.get("status") in core.DONE]
        drafts = [e for e in found if e.get("status") == "draft"]
        if not done and (len(found) != 1 or len(drafts) != 1):
            raise core.TopicMailError(f"{k}: expected one draft for {edition}, found "
                                      f"{[e.get('status') for e in found]}; nothing was sent")
        email = core._get(key, f"{core.API}/emails/{(done or drafts)[0]['id']}")
        if not done:
            core._check_stored(email, core.topic_tag_id(tag, key), tag, edition)
        emails.append((k, tag, edition, email, bool(done)))
    for k, tag, edition, email, already in emails:
        when = email.get("publish_date") if already else None
        if not already:
            core._write(key, "PATCH", f"{core.API}/emails/{email['id']}", {"status": "about_to_send"}, live=True)
        body = re.sub(r"\A<!--\s*buttondown-editor-mode:[^>]*-->\s*", "", email["body"])
        p = posts.write_post(Path("."), tag, k, edition, email["subject"], body, sent_at=when)
        print(json.dumps({"topic": tag, "id": email["id"], "subject": email["subject"],
                          "action": "already sent" if already else "sent", "post": str(p)}))
    return 0


def log(x) -> None:
    print(json.dumps(x, default=str), file=sys.stderr)


def agencies(wk: pd.DataFrame) -> set[str]:
    """Every agency and department name this week, for llm.check_sentence (named agency must be in the topic)."""
    names = set(wk["hiringAgencyName"].dropna()) | set(wk["hiringDepartmentName"].dropna())
    return {a for a in names if len(a) >= 6}




@dataclass
class Part:
    """One topic's (or one oddities section's) content. blocks: (heading level, heading or None, Items or lines);
    lead and top come from llm.synthesis (top: the control number Claude picked and its sentence)."""
    blocks: list[tuple[int, str | None, list]]
    n: int = 0
    lead: str | None = None
    top: tuple[str, str] | None = None
    head: str | None = None          # the section heading in a merged email
    preview: bool = False            # screen-only (no LLM): shown for checking, never sent


def _opening(o, df: pd.DataFrame) -> tuple[str | None, tuple[str, str] | None]:
    """(lead, (control number, sentence)) from llm.synthesis's Opening; df is in digest order."""
    if o is None:
        return None, None
    top = None
    if o.top and o.top_posting and 1 <= o.top_posting <= len(df):
        top = (str(df["usajobsControlNumber"].iloc[o.top_posting - 1]), o.top)
    return o.lead, top


def notes(df: pd.DataFrame, use_llm: bool, what: str) -> dict:
    """control number -> one plain line on what the job does (llm.item_note: its quote must be in the posting, plus the
    name and length checks). The same call for every topic that gives each job a line. A job whose note fails is still
    listed, without one (logged)."""
    from . import llm
    out = {}
    if use_llm and len(df):
        llm.items(len(df))      # the postings this section tries to give a line: the denominator for refusals
        for cn, t, title, ag in zip(df["usajobsControlNumber"], df["text"], df["positionTitle"], df["hiringAgencyName"]):
            x = llm.item_note(title, ag, str(t), log=log)
            if x:
                out[cn] = x
        log({what: {"shown": len(out), "jobs": len(df), "missing": sorted(set(df["usajobsControlNumber"]) - set(out))}})
    return out


def senior_tech_part(wk: pd.DataFrame, use_llm: bool) -> Part:
    from . import llm
    df = sel.collapse(sel.senior_tech(wk))
    n = int(df["copies"].sum())
    groups = render.by_department(df)
    df = pd.concat([g for _, g in groups]) if groups else df     # digest order = email order
    note = notes(df, use_llm and bool(n), "senior_tech_notes")   # control number -> one plain line on what the job does
    blocks = [(2, d, [render.item(r, "", note.get(r["usajobsControlNumber"])) for _, r in g.iterrows()])
              for d, g in groups]
    lead = top = None
    if use_llm and n:
        _, d0 = synth.senior_tech_facts(df, {})
        labels = llm.classify(d0, synth.SENIOR_TECH_KINDS, "the main kind of tech work")
        counts, digest = synth.senior_tech_facts(df, labels, note)
        lead, top = _opening(llm.synthesis("senior-tech", digest, counts, synth.rows(df), agencies(wk), log=log), df)
    return Part(blocks, n, lead, top)


def short_part(wk: pd.DataFrame, use_llm: bool) -> Part:
    from . import llm
    df = sel.collapse(sel.short_window(wk)).sort_values(["open_days", "positionTitle"])
    n = int(df["copies"].sum())
    note = notes(df, use_llm, "short_notes")
    items = [render.item(r, f" — {render.how_long_open(r)}", note.get(r["usajobsControlNumber"])) for _, r in df.iterrows()]
    lead = top = None
    if use_llm and n:
        _, d0 = synth.blink_facts(df, {})
        labels = llm.classify(d0, synth.BLINK_KINDS, "the kind of work")
        counts, digest = synth.blink_facts(df, labels)
        lead, top = _opening(llm.synthesis("short", digest, counts, synth.rows(df), agencies(wk), log=log), df)
    unknown = sel.unknown_window(wk)
    log({"short_unknown_window_left_out": unknown["usajobsControlNumber"].tolist()})
    return Part([(2, H["short"], items)], n, lead, top)


RARE_BELOW = 10   # weird jobs: an occupation (series) posted fewer than this many times in the prior year


def scope_line(key: str, week: dt.date) -> str:
    """The email's first line: what it includes, from the same constants the selection uses (text scope.<key>)."""
    return T["scope"][key].format(week=render.week_label(week), grade=sel.BLINK_MIN_GRADE if key == "short" else 15,
                                  days="1 day" if sel.BLINK_MAX_DAYS == 2 else f"{sel.BLINK_MAX_DAYS - 1} days",
                                  rare=RARE_BELOW)


def weird_part(wk: pd.DataFrame, history: pd.DataFrame, use_llm: bool) -> Part:
    from . import llm
    df = sel.collapse(sel.weird_jobs(wk, sel.rare_series_counts(history), below=RARE_BELOW)).sort_values("prior_year_count")
    if use_llm:
        llm.items(len(df))      # the postings this section tries to give a line: the denominator for refusals
    n = int(df["copies"].sum())
    items = []
    for _, r in df.iterrows():
        note = llm.item_note(r["positionTitle"], r["hiringAgencyName"], str(r["text"]), log=log) if use_llm else None
        items.append(render.item(r, "", note))   # how rare the series is stays on the methods page, not per job
    lead = top = None
    if use_llm and n:
        counts, digest = synth.weird_facts(df)
        lead, top = _opening(llm.synthesis("weird", digest, counts, synth.rows(df), agencies(wk), log=log), df)
    return Part([(3, None, items)], n, lead, top, head=H["weird"])


def edits_part(wk: pd.DataFrame, use_llm: bool) -> Part:
    from . import llm
    h = edits.hits(wk)
    cands = edits.candidates(wk, h)
    found = []
    if use_llm:
        llm.items(len(cands))   # the postings this section tries to read (page and copyedit): the denominator
    for _, r in cands.iterrows():
        if use_llm:
            page = edits.fetch_page(r["usajobsControlNumber"])
            if page is None:  # can't confirm on the live page: leave the posting out; logged, holds only past half
                log({"edits_page_not_fetched_left_out": r["usajobsControlNumber"]})
                llm.item_failed(f"live page {r['usajobsControlNumber']}", "could not be fetched; left out of the edits")
                continue
            try:
                errs = llm.copyedit(r["positionTitle"], r["hiringAgencyName"], str(r["text"]))
            except llm.NoUsableAnswer as exc:   # one posting the model refused: left out of the edits, logged
                log({"edits_no_usable_answer_left_out": r["usajobsControlNumber"]})
                llm.refused(f"copyedit {r['usajobsControlNumber']}", exc)
                continue
            live = [e for e in errs if llm.quote_in(e.quote, page, min_len=6)]
            if len(live) < len(errs):
                log({"edits_not_on_live_page": r["usajobsControlNumber"], "dropped": [e.quote for e in errs if e not in live]})
            errs = live  # an error copied from a template is still an error in this posting
            shown, rest = synth.pick_errors(errs)  # the telling kinds first; the count stays every error
            shown = [T["error"].format(error=e.quote.strip(), fix=e.fix.strip(), kind=e.kind) for e in shown]
            more = T["more_errors"].format(n=len(rest)) if rest else ""
        else:  # screen only: a preview for checking, never sent (count stays 0)
            own = h[h["usajobsControlNumber"] == r["usajobsControlNumber"]].drop_duplicates("match")
            errs = own["match"].tolist()
            shown = [T["error_screen"].format(error=m, kind=k) for m, k in own[["match", "kind"]].values]
            more = T["more_errors"].format(n=len(shown) - synth.SHOW) if len(shown) > synth.SHOW else ""
            shown = shown[:synth.SHOW]
        found.append((len(errs), r, shown, more, errs))
    found = sorted(found, key=lambda x: -x[0])[:5]
    items = [render.item(r, (T["error_one"] if k == 1 else T["error_many"]).format(n=k),
                         sub=[render.esc(x) for x in shown] + ([render.esc(more)] if more else []))
             for k, r, shown, more, _ in found]
    tmpl = edits.template_errors(wk, h)
    tlines = ["- " + T["template_error"].format(match=render.esc(t.match), postings=f"{t.postings:,}",
                                               url=render.job_url(t.example)) for t in tmpl.itertuples()]
    n = len(found) if use_llm else 0
    lead = top = None
    if use_llm and n:
        corpus = synth.Corpus(wk["usajobsControlNumber"], wk["text"], llm.norm)
        shared = {e.quote: corpus.postings_with(e.quote) for *_, errs in found for e in errs}
        top5 = [(k, r, errs) for k, r, _, _, errs in found]
        counts, digest = synth.edits_facts(top5, len(wk), h["usajobsControlNumber"].nunique(), shared)
        df = pd.DataFrame([r for _, r, _ in top5])
        o = llm.synthesis("edits", digest, counts, synth.rows(df), agencies(wk),
                          extra_quotes=tuple(e.fix for *_, errs in top5 for e in errs), log=log)
        lead, top = _opening(o, df)
    return Part([(3, H["edits_most"], items), (3, H["edits_template"], tlines)], n, lead, top, head=H["edits"],
                preview=not use_llm)


def titles_part(wk: pd.DataFrame, use_llm: bool) -> Part:
    from . import llm
    from . import titles as tt
    d = tt.distinct_titles(wk)
    items = []
    if use_llm and len(d):
        picks = llm.bad_titles(d["positionTitle"].tolist(), tt.ASK)
        # These come from every title in the week, not a topic list, so check them on usajobs.gov here.
        live = verify.check_all([(d.iloc[b.n]["usajobsControlNumber"], d.iloc[b.n]["positionTitle"]) for b in picks])
        llm.items(len(picks))   # the postings this section tries to read (live page, then plain title): the denominator
        dropped = []
        for b in picks:
            r = d.iloc[b.n]
            if live[r["usajobsControlNumber"]]["state"] in ("gone", "canceled", "title_changed", "fetch_failed"):
                dropped.append(r["usajobsControlNumber"])
                if live[r["usajobsControlNumber"]]["state"] == "fetch_failed":   # not known gone: logged, holds past half
                    llm.item_failed(f"live page {r['usajobsControlNumber']}", "could not be fetched; left out of the titles")
                continue
            p = llm.plain_title(r["positionTitle"], synth.duties_section(r["text"]))
            if p is None:
                dropped.append(r["usajobsControlNumber"])
                continue
            # The title as posted (all caps is the point here). A title several postings share: the line and the
            # plain title are about the one linked posting, and the count is how many postings use the title.
            copies = int(r["copies"])
            kind = (T["title_kind_shared"].format(kind=b.kind, copies=copies) if copies > 1
                    else T["title_kind"].format(kind=b.kind))
            plain = (T["plain_title_one"].format(cn=r["usajobsControlNumber"], plain=p.plain) if copies > 1
                     else T["plain_title"].format(plain=p.plain))
            items.append(render.item(r, kind, plain, as_written=True, show_copies=False))
            if len(items) == tt.SHOW:
                break
        log({"titles": {"distinct": len(d), "picked": len(picks), "shown": len(items), "left_out": dropped}})
    return Part([(3, None, items)], len(items), head=H["titles"])


def spc_part(wk: pd.DataFrame, use_llm: bool = False) -> Part:
    from . import llm
    # Rules, no LLM: select.SPC_IS / SPC_MAYBE were written from every sentence the net matched over 8 weeks.
    cands = sel.spc_candidates(wk)
    keep, maybe, removed, undecided, sentences = [], [], [], [], {}
    for _, r in cands.iterrows():
        v, sentence = sel.spc_verdict(r["positionTitle"], r["text"])
        if not v:
            undecided.append(r["usajobsControlNumber"])
            continue
        # The posting can be edited after it opens: check the sentence is still on the live page.
        page = edits.fetch_page(r["usajobsControlNumber"])
        title_rule = sentence == sel._norm(r["positionTitle"])
        live = None if page is None else (title_rule or llm.quote_in(sentence, page, min_len=20))
        sentences[r["usajobsControlNumber"]] = sentence     # the deciding sentence: in the run log, not the email
        r = r.astype(object)   # a copy that can take the flag below
        r["not_live_checked"] = live is None
        if live is False:      # sentence edited away since posting: left out (the user doesn't want them listed)
            removed.append(r["usajobsControlNumber"])
        elif v == "is":
            keep.append(r)
        else:
            maybe.append(r)

    def items(rows):           # the same job posted more than once is listed once, as in every topic
        if not rows:
            return [], 0
        df = sel.collapse(pd.DataFrame(rows))
        note = notes(df, use_llm, "spc_notes")
        return ([render.item(r, T["not_live_checked"] if r["not_live_checked"] else "", note.get(r["usajobsControlNumber"]))
                 for _, r in df.iterrows()],
                int(df["copies"].sum()))
    (is_items, n), (maybe_items, _) = items(keep), items(maybe)
    log({"spc_candidates": len(cands), "is": len(keep), "maybe": len(maybe), "edited_away_left_out": removed,
         "not_listed": undecided, "deciding_sentences": sentences, "audit_misses": sel.spc_audit_misses(wk)})
    return Part([(2, H["spc_is"], is_items), (2, H["spc_maybe"], maybe_items)], n)


# Topics whose email has no top item: every posting stays in its list (Abigail, 2026-12-01: Schedule Policy/Career
# doesn't need one). Their subject is then the topic's name alone (subject.make with no top).
NO_TOP = {"spc"}


def _pick_top(parts: list[Part], key: str = "") -> tuple[render.Item | None, str | None]:
    """The top item: Claude's pick (with its sentence) from the first part that has one listed, else the first item
    of the first part with any. It is taken out of its list, so it isn't repeated below. None for a NO_TOP topic."""
    if key in NO_TOP:
        return None, None
    def items(p):
        return [x for _, _, xs in p.blocks for x in xs if isinstance(x, render.Item)]
    for p in parts:
        if p.top:
            hit = next((x for x in items(p) if x.cn == p.top[0]), None)
            if hit:
                return hit, p.top[1]
    for p in parts:
        if items(p):
            return items(p)[0], None
    return None, None


def gloss_first_use(top, parts: list[Part]) -> list[str]:
    """A pay plan's gloss on its first use in the email, reading order (the top item first); returns the non-GS plans
    seen with no gloss on file (for the log)."""
    seen, missing = set(), set()
    order = ([top] if top else []) + [x for p in parts for _, _, xs in p.blocks for x in xs
                                       if isinstance(x, render.Item) and x is not top]
    for it in order:
        if not it.plan or it.plan in seen:
            continue
        if it.gloss:              # an item without one (the titles section, or no gloss on file) doesn't use it up
            seen.add(it.plan)
            it.add_gloss()
        elif it.plan != "GS" and it.plan not in T["pay_plans"]:
            missing.add(it.plan)
    return sorted(missing)


def assemble(key: str, parts: list[Part], claude: bool, scope: str | None = None) -> str:
    top, sentence = _pick_top(parts, key)
    if top is not None:
        top.add_department()          # above the department headings, the top item names its department itself
    missing = gloss_first_use(top, parts)
    if missing:
        log({"pay_plans_with_no_gloss": missing})

    def lines(xs):
        out = []
        for x in xs:
            if x is top:
                continue
            out += render.bullet(x) if isinstance(x, render.Item) else [x]
        return out
    blocks = []
    if len(parts) == 1:          # one topic: its lead opens the email
        lead = parts[0].lead
        blocks = [(lvl, h, lines(xs)) for lvl, h, xs in parts[0].blocks]
    else:                        # merged: each section keeps its own lead and items under its own heading
        lead = None
        for p in parts:
            sub = [(lvl, h, lines(xs)) for lvl, h, xs in p.blocks]
            if any(ls for _, _, ls in sub):          # a section with nothing left to list is left out, lead and all
                blocks += [(2, p.head, [p.lead] if p.lead else None)] + sub
    return render.body(lead, render.top_lines(top, sentence) if top else None, blocks, key, claude=claude, scope=scope,
                       intro=T.get("intro", {}).get(key))


def build(key: str, week: dt.date, wk: pd.DataFrame, history: pd.DataFrame, use_llm: bool) -> dict | None:
    tag, name = TOPICS[key]["tag"], TOPICS[key]["name"]
    if key == "senior-tech":
        parts = [senior_tech_part(wk, use_llm)]
    elif key == "short":
        parts = [short_part(wk, use_llm)]
    elif key == "spc":
        parts = [spc_part(wk, use_llm)]
    elif key == "usajobs-oddities":
        parts = [weird_part(wk, history, use_llm), titles_part(wk, use_llm), edits_part(wk, use_llm)]
    n = 0 if any(p.preview for p in parts) else sum(p.n for p in parts)
    claude = use_llm        # every topic has Claude-written lines now (spc: one line per job)
    body = assemble(key, parts, claude=claude, scope=scope_line(key, week))
    top, sentence = _pick_top(parts, key)     # the item the email opens with (assemble shows it under the top heading)
    text = wk.loc[wk["usajobsControlNumber"].astype(str) == top.cn, "text"] if top is not None else []
    subj = subject.make(name, top, sentence, " ".join(str(x) for x in text), write=claude, log=log)
    return {"topic": tag, "subject": subj, "body": body, "count": n, "edition": week.isoformat()}


def listed_postings(keys: list[str], wk: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Every posting any of these topics could list, by the same rules build() uses (code only, no LLM)."""
    parts = []
    if "senior-tech" in keys:
        parts.append(sel.senior_tech(wk))
    if "short" in keys:
        parts.append(sel.short_window(wk))
    if "spc" in keys:
        parts.append(sel.spc_candidates(wk))
    if "usajobs-oddities" in keys:
        parts.append(sel.weird_jobs(wk, sel.rare_series_counts(history)))
        parts.append(edits.candidates(wk, edits.hits(wk)))
    # The oddities' titles section picks from every distinct title with the LLM; its postings are checked when the email is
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
    ap.add_argument("--mode", choices=["dry-run", "draft", "send", "send-saved"], default="dry-run")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--preview-to", action="append", default=[])
    ap.add_argument("--no-live-check", action="store_true",
                    help="skip checking postings against usajobs.gov (dry runs only; draft and send always check)")
    ap.add_argument("--example", action="store_true",
                    help="label drafts as examples (subject and edition), so they never count as that week's edition")
    ap.add_argument("--cap", type=float, help="this run's Claude spending limit in USD (default: cap_usd_per_run in "
                                              "prompts.yaml)")
    a = ap.parse_args(argv)
    if a.preview_to and a.mode != "draft":
        ap.error("--preview-to needs --mode draft (a test copy of a draft, never a send)")
    week = dt.date.fromisoformat(a.week) if a.week else last_full_week(dt.date.today())
    if week.weekday() != 0:
        ap.error("--week must be a Monday")
    if a.mode != "send-saved" and not a.no_llm and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        ap.error("ANTHROPIC_API_KEY is empty; set it, or pass --no-llm")
    keys = [k.strip() for k in a.topics.split(",") if k.strip()]
    for k in keys:
        if k not in TOPICS:
            ap.error(f"unknown topic {k}; known: {', '.join(TOPICS)}")
    if a.no_live_check and a.mode != "dry-run":
        ap.error("--no-live-check is for dry runs only; drafts and sends are always checked against usajobs.gov")
    if a.mode == "send-saved":
        return send_saved(keys, week)
    if a.mode == "send" and not a.example:
        keys = unsent(keys, week)
        if not keys:
            print(f"every topic's {week} edition is already sent or scheduled; nothing built, no model calls",
                  file=sys.stderr)
            return 0
    wk = data.load_week(week)
    tests = sel.test_postings(wk)
    print(json.dumps({"test_postings_left_out": wk.loc[tests, "usajobsControlNumber"].tolist()}), file=sys.stderr)
    wk = wk[~tests].reset_index(drop=True)
    history = data.load_history(week)
    a.out.mkdir(parents=True, exist_ok=True)
    held = False   # a held send saves drafts and then fails the run, so someone notices
    thin = data.thin_days(wk, history, week)    # a weekday the mirror may not have finished collecting
    (a.out / f"{week}_completeness.json").write_text(json.dumps({"thin_days": thin, "threshold": data.THIN}, indent=2))
    problems = []   # what says the week's data may be incomplete: a quiet topic is only quiet if this is empty
    stale = data.covers_week(week)
    if stale:
        problems.append(stale)
        print(f"DATA LOOKS INCOMPLETE: {stale}", file=sys.stderr)
        if a.mode == "send":
            print("NOT SENDING, saving drafts instead: wait for the publisher's next extract, then send by hand",
                  file=sys.stderr)
            a.mode = "draft"
            held = True
    if thin:
        problems.append(f"{len(thin)} weekday(s) under {data.THIN:.0%} of the trailing median: "
                        + ", ".join(t["day"] for t in thin))
        days = "; ".join(f"{t['weekday']} {t['day']}: {t['postings']:,} postings, trailing median {t['trailing_median']:,.0f}"
                         for t in thin)
        print(f"DATA LOOKS INCOMPLETE (under {data.THIN:.0%} of the trailing weekday median): {days}", file=sys.stderr)
        if a.mode == "send":
            print("NOT SENDING, saving drafts instead: check the mirror for those days, then send by hand", file=sys.stderr)
            a.mode = "draft"
            held = True
    if not a.no_live_check:
        wk, live = check_live(keys, wk, history)
        (a.out / f"{week}_live-check.json").write_text(json.dumps(live, indent=2))
        print(json.dumps({"live_check": {k: v for k, v in live.items() if k != "renamed"}}), file=sys.stderr)
        if a.mode == "send" and not live["safe_to_send"]:
            print(f"NOT SENDING, saving drafts instead: {live['fetch_failed']} of {live['postings']} postings "
                  "could not be checked on usajobs.gov", file=sys.stderr)
            a.mode = "draft"
            held = True
        if not live["safe_to_send"]:
            problems.append(f"{live['fetch_failed']} of {live['postings']} postings could not be checked on usajobs.gov")
    # Every topic is built before any is written or sent: reaching the Claude spending limit in the last topic stops
    # the run before the first one goes out (llm.CapReached; Abigail, Dec 1, 2026).
    from . import llm
    llm.LEDGER = llm.Ledger(llm.CAP_USD if a.cap is None else a.cap)   # this run's spending, from zero
    checks = {}   # topic -> its topic_mail.LLMCheck: any problem holds that topic's send

    def build_one(k):
        llm.CHECK = checks[k] = LLMCheck(required=not a.no_llm)
        if a.no_llm and a.mode == "send":
            checks[k].failed("model", "--no-llm: no Claude-written lines")
        try:
            return build(k, week, wk, history, use_llm=not a.no_llm)
        finally:
            llm.CHECK = None
    try:
        built = [(k, build_one(k)) for k in keys]
    except llm.CapReached as exc:
        # nothing written, drafted, sent or posted; the run fails and the notify job opens an issue
        print(f"::error::SPEND CAP REACHED, nothing sent: {exc}. The limit is set well above real spend "
              f"(cap_usd_per_run in src/usajobs_weekly/prompts.yaml), so find out why the run cost that much before "
              f"rerunning (--cap raises it for one run).", file=sys.stderr)
        return CAP_EXIT
    from topic_mail import retry_waited
    log({"claude_spend": llm.LEDGER.as_dict(), "retry_waited_s": round(retry_waited(), 1), "llm_checks": {k: c.summary() | {"notes": c.notes} for k, c in checks.items()}})
    for k, e in built:
        if e is None:
            continue
        (a.out / f"{week}_{k}.md").write_text(e["subject"] + "\n\n" + e["body"])
        print(json.dumps({"topic": e["topic"], "count": e["count"], "file": str(a.out / f"{week}_{k}.md")}))
        if not e["count"]:
            # nothing to send: only quiet if the data checks and the model calls found nothing wrong (any mode)
            if quiet_exit(problems + checks[k].problems, k):
                held = True
        if a.mode != "dry-run" and e["count"]:
            from topic_mail import send
            subject = (T["example_prefix"] if a.example else "") + e["subject"]
            edition = e["edition"] + ("-example" if a.example else "")
            try:
                r = send(e["topic"], subject[:250], e["body"], edition=edition, mode=a.mode,
                         preview_to=a.preview_to or None, llm=checks[k])
            except HeldSend as exc:   # draft saved; the other topics still go, and the run fails at the end
                print(f"HELD {k}: {exc}", file=sys.stderr)
                held = True
                continue
            print(json.dumps({"topic": e["topic"], **{x: r.get(x) for x in ("action", "id", "status")}}))
            if a.mode == "send" and not a.example and posts.was_sent(r):
                subject_sent, body_sent, when = posts.sent_copy(r, e["subject"], e["body"])
                p = posts.write_post(Path("."), e["topic"], k, e["edition"], subject_sent, body_sent, sent_at=when)
                print(json.dumps({"post": str(p)}))
    if held:
        print("HELD: the scheduled send was saved as drafts (live check failed, data looks incomplete, or a model "
              "call failed or too many postings couldn't be read; see above); failing the run", file=sys.stderr)
        return HELD_EXIT
    return 0


if __name__ == "__main__":
    sys.exit(main())
