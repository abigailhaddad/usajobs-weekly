"""The pre-send live-page check, on real usajobs.gov pages saved 2026-11-27 (scripts removed)."""
from pathlib import Path

import pytest

from usajobs_weekly import verify

F = Path(__file__).parent / "fixtures"


def page(cn):
    return (F / f"live_{cn}.html").read_text()


def test_open_posting_ok():
    r = verify.classify(200, page("881632000"),
                        "Health Operation Support Team Health Service Administrator (O-6 Billet) Supervisory", "881632000")
    assert r["state"] == "ok"


def test_canceled_posting():
    assert verify.classify(200, page("878146200"), "anything", "878146200")["state"] == "canceled"


def test_closed_posting_is_still_ok():
    p = page("885083900")
    title = verify.OG_TITLE.search(p) or verify.OG_TITLE_ALT.search(p)
    assert verify.classify(200, p, title.group(1), "885083900")["state"] == "ok"


def test_gone_and_failed():
    assert verify.classify(404, "", "x")["state"] == "gone"
    assert verify.classify(200, page("999999999"), "x")["state"] == "gone"
    assert verify.classify(None, "", "x")["state"] == "fetch_failed"


def test_title_changed_ignores_case_and_punctuation():
    p = page("881632000")
    same = "HEALTH OPERATION SUPPORT TEAM HEALTH SERVICE ADMINISTRATOR O-6 BILLET SUPERVISORY"
    assert verify.classify(200, p, same, "881632000")["state"] == "ok"
    r = verify.classify(200, p, "Program Analyst", "881632000")
    assert r["state"] == "title_changed" and r["live_title"].startswith("Health Operation")


def test_only_a_real_announcement_page_counts_and_sets_the_title():
    """A 200 that isn't this posting's announcement (maintenance page, bot challenge, another job's page) is not
    verified: it never counts as ok, and its og:title never replaces the posting's title."""
    challenge = ('<title>Just a moment...</title><meta property="og:title" content="USAJOBS maintenance" />'
                 "Checking your browser before accessing usajobs.gov")
    for p, cn in [(challenge, "881632000"), (page("881632000"), "885083900"),     # another posting's page
                  (page("881632000").replace("USAJOBS - Job Announcement", "USAJOBS - Scheduled Maintenance"), "881632000")]:
        r = verify.classify(200, p, "Program Analyst", cn)
        assert r["state"] == "fetch_failed" and r["live_title"] is None and r["reason"] == "not an announcement page"
    assert not verify.is_announcement(challenge, "881632000") and verify.is_announcement(page("881632000"), "881632000")


def test_fetch_page_returns_nothing_for_a_page_that_is_not_the_announcement(monkeypatch):
    import io
    from usajobs_weekly import edits

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    for body, want in [(page("881632000"), True), ("<title>Just a moment...</title>", False)]:
        monkeypatch.setattr(edits.urllib.request, "urlopen", lambda req, timeout=30, b=body: R(b.encode()))
        assert (edits.fetch_page("881632000") is not None) == want


def test_summary_blocks_send_when_too_many_unchecked():
    ok = {str(i): {"state": "ok"} for i in range(9)}
    assert verify.summary({**ok, "x": {"state": "fetch_failed"}})["safe_to_send"]          # 1 of 10
    assert not verify.summary({**ok, "x": {"state": "fetch_failed"}, "y": {"state": "fetch_failed"}})["safe_to_send"]


def test_check_live_drops_canceled_and_renames(monkeypatch):
    import pandas as pd
    from usajobs_weekly import run
    wk = pd.DataFrame({"usajobsControlNumber": ["a", "b", "c"], "positionTitle": ["A", "B", "C"]})
    calls = []
    def listed(keys, w, h):
        calls.append(set(w["usajobsControlNumber"]))
        return w[["usajobsControlNumber", "positionTitle"]]
    monkeypatch.setattr(run, "listed_postings", listed)
    states = {"a": {"state": "ok", "live_title": "A"}, "b": {"state": "canceled", "live_title": "B"},
              "c": {"state": "title_changed", "live_title": "C, renamed"}}
    monkeypatch.setattr(run.verify, "check_all", lambda ps: {cn: states[cn] for cn, _ in ps})
    out, summ = run.check_live(["senior-tech"], wk, None)
    assert out["usajobsControlNumber"].tolist() == ["a", "c"]
    assert out.loc[out["usajobsControlNumber"] == "c", "positionTitle"].item() == "C, renamed"
    assert summ["removed"] == ["b"] and summ["safe_to_send"]


def test_no_live_check_refused_for_send():
    import pytest
    from usajobs_weekly import run
    with pytest.raises(SystemExit):
        run.main(["--week", "2026-11-16", "--mode", "send", "--no-live-check", "--no-llm"])


def _fake_week(monkeypatch, safe):
    import sys
    import types
    import pandas as pd
    from usajobs_weekly import run
    wk = pd.DataFrame({"usajobsControlNumber": ["a"], "positionTitle": ["A"]})
    monkeypatch.setattr(run.data, "load_week", lambda week: wk)
    monkeypatch.setattr(run.data, "load_history", lambda week: wk)
    monkeypatch.setattr(run.sel, "test_postings", lambda w: pd.Series([False] * len(w)))
    monkeypatch.setattr(run.data, "thin_days", lambda w, h, week: [])
    monkeypatch.setattr(run.data, "covers_week", lambda week: None)
    monkeypatch.setattr(run, "check_live", lambda keys, w, h: (w, {"safe_to_send": safe, "fetch_failed": 1, "postings": 1}))
    monkeypatch.setattr(run, "build", lambda k, week, w, h, use_llm: {
        "topic": k, "subject": "S", "body": "B", "count": 1, "edition": str(week)})
    modes = []
    import topic_mail

    def send(topic, subject, body, edition, mode, preview_to, llm=None):
        """topic_mail.send's hold, without the network: mode send with llm problems saves a draft and raises."""
        if mode == "send" and llm is not None and llm.problems:
            modes.append("draft")
            raise topic_mail.HeldSend(list(llm.problems), {"action": "draft"})
        modes.append(mode)
        return {"action": mode}
    fake = types.ModuleType("topic_mail")
    fake.send = send
    fake.retry_waited = lambda: 0.0
    monkeypatch.setitem(sys.modules, "topic_mail", fake)
    return run, modes


def test_held_send_saves_drafts_and_fails(monkeypatch, tmp_path, capsys):
    """A send turned into drafts because the live check failed still saves the drafts, then exits 3 so the
    scheduled run goes red and the notify job opens an issue."""
    run, modes = _fake_week(monkeypatch, safe=False)
    monkeypatch.chdir(tmp_path)
    rc = run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--no-llm", "--out", str(tmp_path / "out")])
    assert rc == 3 and modes == ["draft"]
    assert "HELD" in capsys.readouterr().err
    assert not (tmp_path / "posts").exists()


def test_safe_send_and_drafts_stay_green(monkeypatch, tmp_path):
    run, modes = _fake_week(monkeypatch, safe=False)
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "draft", "--no-llm", "--out", str(tmp_path / "out")]) == 0
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "dry-run", "--no-llm", "--out", str(tmp_path / "out")]) == 0
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run.posts, "was_sent", lambda r: False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")   # build is faked: no call is made
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")]) == 0
    assert modes == ["send"]


# 2026-12-05 rule (topic_mail.LLMCheck, one per topic): a failed model call or a source down holds that topic's send;
# one posting's failed fetch or refusal holds only past half of the topic's postings.
def _failing_build(run, monkeypatch, fail_in, count=1, how="api"):
    def build(k, week, w, h, use_llm):
        if k in fail_in:
            if how == "api":
                run_llm.failed("subject", RuntimeError("overloaded after retries"))
            elif how == "one_item":
                run_llm.items(10)
                run_llm.item_failed("live page 1", "HTTP 503")
            elif how == "most_items":
                run_llm.items(10)
                for i in range(6):
                    run_llm.item_failed(f"live page {i}", "HTTP 503")
            elif how == "source_down":
                run_llm.CHECK.source_down("usajobs mirror", "dataset unreadable")
        return {"topic": k, "subject": "S", "body": "B", "count": count, "edition": str(week)}
    from usajobs_weekly import llm as run_llm
    monkeypatch.setattr(run, "build", build)


def test_a_failed_call_holds_only_its_topic_and_fails_the_run(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, {"short"})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(run.posts, "was_sent", lambda r: r.get("action") == "send")
    rc = run.main(["--week", "2026-11-16", "--topics", "short,senior-tech", "--mode", "send", "--out", str(tmp_path / "out")])
    assert rc == 3 and modes == ["draft", "send"]          # short held (draft saved), senior-tech sent
    err = capsys.readouterr().err
    assert "HELD short" in err and "subject: RuntimeError: overloaded" in err
    assert not (tmp_path / "posts" / "short").exists() and (tmp_path / "posts" / "senior-tech").exists()


def test_a_quiet_topic_with_a_failed_call_fails_the_run(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, {"short"}, count=0)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    rc = run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")])
    assert rc == 3 and modes == [] and "HELD: short: the week looks quiet" in capsys.readouterr().err


def test_a_quiet_topic_without_failures_stays_green(monkeypatch, tmp_path):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, set(), count=0)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")]) == 0


def test_no_llm_send_holds(monkeypatch, tmp_path):
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--no-llm", "--out", str(tmp_path / "out")]) == 3
    assert modes == ["draft"]


def test_missing_key_refuses_to_run(monkeypatch, tmp_path):
    import pytest
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")])
    assert e.value.code == 2 and modes == []


def test_failures_still_build_drafts(monkeypatch, tmp_path):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, {"short"})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "draft", "--out", str(tmp_path / "out")]) == 0
    assert modes == ["draft"]


# ── is the week's data complete? ───────────────────────────────────────────

def _days(counts: dict) -> "pd.DataFrame":
    import pandas as pd
    return pd.DataFrame({"usajobsControlNumber": [f"{d}-{i}" for d, k in counts.items() for i in range(k)],
                         "positionOpenDate": [str(d) for d, k in counts.items() for _ in range(k)]})


def _normal(start, end, k=1000):
    import datetime as dt
    out, d = {}, start
    while d < end:
        out[d] = k if d.weekday() < 5 else 40
        d += dt.timedelta(days=1)
    return out


def test_federal_holidays_match_opm_2026():
    import datetime as dt
    from usajobs_weekly import data
    assert sorted(data.federal_holidays(2026)) == [dt.date(2026, m, d) for m, d in [
        (1, 1), (1, 19), (2, 16), (5, 25), (6, 19), (7, 3), (9, 7), (10, 12), (11, 11), (11, 26), (12, 25)]]
    assert dt.date(2027, 12, 31) in data.federal_holidays(2027)     # Jan 1, 2028 is a Saturday


def test_a_thin_weekday_is_found_but_holidays_and_black_friday_are_not():
    import datetime as dt
    from usajobs_weekly import data
    history = _days(_normal(dt.date(2026, 9, 1), dt.date(2026, 11, 9)))
    week = dt.date(2026, 11, 9)
    wk = _normal(week, week + dt.timedelta(days=7))
    wk[dt.date(2026, 11, 11)] = 122          # Veterans Day: skipped
    assert data.thin_days(_days(wk), history, week) == []
    wk[dt.date(2026, 11, 12)] = 120          # a normal Thursday with 120: the mirror missed most of it
    assert data.thin_days(_days(wk), history, week) == [
        {"day": "2026-11-12", "weekday": "Thursday", "postings": 120, "trailing_median": 1000.0}]
    tg = dt.date(2026, 11, 23)
    wk = _normal(tg, tg + dt.timedelta(days=7))
    wk[dt.date(2026, 11, 26)], wk[dt.date(2026, 11, 27)] = 1, 250     # Thanksgiving and the Friday after
    assert data.thin_days(_days(wk), _days(_normal(dt.date(2026, 9, 1), tg)), tg) == []
    wk[dt.date(2026, 11, 24)] = 0            # a weekday with nothing at all
    assert [t["day"] for t in data.thin_days(_days(wk), _days(_normal(dt.date(2026, 9, 1), tg)), tg)] == ["2026-11-24"]


def test_thin_week_holds_the_send(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.setattr(run.data, "thin_days", lambda w, h, week: [
        {"day": "2026-11-18", "weekday": "Wednesday", "postings": 120, "trailing_median": 1100.0}])
    monkeypatch.chdir(tmp_path)
    rc = run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--no-llm", "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert rc == 3 and modes == ["draft"]
    assert "Wednesday 2026-11-18: 120 postings, trailing median 1,100" in err and "HELD" in err
    assert (tmp_path / "out" / "2026-11-16_completeness.json").exists()


def test_one_item_failing_does_not_hold_the_send(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, {"short"}, how="one_item")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(run.posts, "was_sent", lambda r: r.get("action") == "send")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")]) == 0
    assert modes == ["send"]
    log = [x for x in capsys.readouterr().err.splitlines() if "llm_checks" in x]
    assert log and "live page 1: HTTP 503" in log[0]


def test_more_than_half_the_items_failing_holds_the_send(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, {"short"}, how="most_items")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")]) == 3
    assert modes == ["draft"] and "6 of 10 items failed" in capsys.readouterr().err


def test_a_source_down_holds_the_send(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    _failing_build(run, monkeypatch, {"short"}, how="source_down")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")]) == 3
    assert modes == ["draft"] and "usajobs mirror" in capsys.readouterr().err


def test_a_stale_extract_holds_a_send_as_a_draft(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.setattr(run.data, "covers_week", lambda week: "the weekly extract is as of 2026-11-20, before the week ended")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    rc = run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")])
    assert rc == 3 and modes == ["draft"] and "DATA LOOKS INCOMPLETE: the weekly extract is as of" in capsys.readouterr().err


def test_a_topic_with_no_items_is_not_quiet_when_the_extract_is_stale(monkeypatch, tmp_path, capsys):
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.setattr(run.data, "covers_week", lambda week: "the weekly extract is as of 2026-11-20, before the week ended")
    _failing_build(run, monkeypatch, set(), count=0)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    for mode in ("send", "draft", "dry-run"):
        rc = run.main(["--week", "2026-11-16", "--topics", "short", "--mode", mode, "--out", str(tmp_path / "out")])
        assert rc == 3, mode
    assert modes == [] and "the week looks quiet, but the data may not be complete" in capsys.readouterr().err


def test_a_topic_with_no_items_is_not_quiet_when_a_weekday_is_thin(monkeypatch, tmp_path):
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.setattr(run.data, "thin_days", lambda w, h, week: [
        {"day": "2026-11-18", "weekday": "Wednesday", "postings": 5, "trailing_median": 100.0}])
    _failing_build(run, monkeypatch, set(), count=0)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "draft", "--out", str(tmp_path / "out")]) == 3


def test_a_rerun_after_a_sent_edition_writes_what_buttondown_has(monkeypatch, tmp_path):
    import sys
    run, modes = _fake_week(monkeypatch, safe=True)
    sys.modules["topic_mail"].send = lambda *a, **k: {"action": "skipped: already sent", "status": "sent", "id": "x",
        "subject": "What readers got", "body": "Text that went out", "publish_date": "2026-11-24T14:00:00Z"}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--out", str(tmp_path / "out")]) == 0
    post = (tmp_path / "posts" / "short" / "2026-11-16.md").read_text()
    assert 'subject: "What readers got"' in post and "Text that went out" in post and "sent_at: 2026-11-24T14:00:00Z" in post


def test_send_saved_sends_the_drafts_as_they_are(monkeypatch, tmp_path):
    """send-saved builds nothing: it sends each week's saved draft and writes it as a post; a missing draft stops
    the run before anything goes."""
    import topic_mail
    from topic_mail import core
    from usajobs_weekly import run

    drafts = {run.TOPICS[k]["tag"]: {"id": k, "status": "draft", "subject": f"S {k}",
                                     "body": "<!-- buttondown-editor-mode: plaintext -->\nBody"}
              for k in ("short", "spc")}
    sent = []
    monkeypatch.setenv("BUTTONDOWN_API_KEY", "test")
    monkeypatch.setattr(core, "find_edition", lambda tag, edition, key: [drafts[tag]] if tag in drafts else [])
    monkeypatch.setattr(core, "_get", lambda key, url: next(d for d in drafts.values() if url.endswith(d["id"])))
    monkeypatch.setattr(core, "topic_tag_id", lambda tag, key: "tag")
    monkeypatch.setattr(core, "_check_stored", lambda *a: None)
    monkeypatch.setattr(core, "_write", lambda key, method, url, payload, live=False: sent.append((url, payload)))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(topic_mail.core.TopicMailError):
        run.main(["--week", "2026-12-21", "--topics", "short,senior-tech", "--mode", "send-saved"])
    assert not sent
    assert run.main(["--week", "2026-12-21", "--topics", "short,spc", "--mode", "send-saved"]) == 0
    assert [p for _, p in sent] == [{"status": "about_to_send"}] * 2
    post = (tmp_path / "posts" / "short" / "2026-12-21.md").read_text()
    assert "S short" in post and "buttondown-editor-mode" not in post
