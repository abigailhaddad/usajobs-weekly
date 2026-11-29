"""The pre-send live-page check, on real usajobs.gov pages saved 2026-11-27 (scripts removed)."""
from pathlib import Path

from usajobs_weekly import verify

F = Path(__file__).parent / "fixtures"


def page(cn):
    return (F / f"live_{cn}.html").read_text()


def test_open_posting_ok():
    r = verify.classify(200, page("881632000"),
                        "Health Operation Support Team Health Service Administrator (O-6 Billet) Supervisory")
    assert r["state"] == "ok"


def test_canceled_posting():
    assert verify.classify(200, page("878146200"), "anything")["state"] == "canceled"


def test_closed_posting_is_still_ok():
    p = page("885083900")
    title = verify.OG_TITLE.search(p) or verify.OG_TITLE_ALT.search(p)
    assert verify.classify(200, p, title.group(1))["state"] == "ok"


def test_gone_and_failed():
    assert verify.classify(404, "", "x")["state"] == "gone"
    assert verify.classify(200, page("999999999"), "x")["state"] == "gone"
    assert verify.classify(None, "", "x")["state"] == "fetch_failed"


def test_title_changed_ignores_case_and_punctuation():
    p = page("881632000")
    same = "HEALTH OPERATION SUPPORT TEAM HEALTH SERVICE ADMINISTRATOR O-6 BILLET SUPERVISORY"
    assert verify.classify(200, p, same)["state"] == "ok"
    r = verify.classify(200, p, "Program Analyst")
    assert r["state"] == "title_changed" and r["live_title"].startswith("Health Operation")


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
    monkeypatch.setattr(run, "check_live", lambda keys, w, h: (w, {"safe_to_send": safe, "fetch_failed": 1, "postings": 1}))
    monkeypatch.setattr(run, "build", lambda k, week, w, h, use_llm: {
        "topic": k, "subject": "S", "body": "B", "count": 1, "edition": str(week)})
    modes = []
    fake = types.ModuleType("topic_mail")
    fake.send = lambda topic, subject, body, edition, mode, preview_to: modes.append(mode) or {"action": "draft"}
    monkeypatch.setitem(sys.modules, "topic_mail", fake)
    return run, modes


def test_held_send_saves_drafts_and_fails(monkeypatch, tmp_path, capsys):
    """A send turned into drafts because the live check failed still saves the drafts, then exits 2 so the
    scheduled run goes red and the notify job opens an issue."""
    run, modes = _fake_week(monkeypatch, safe=False)
    monkeypatch.chdir(tmp_path)
    rc = run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--no-llm", "--out", str(tmp_path / "out")])
    assert rc == 2 and modes == ["draft"]
    assert "HELD" in capsys.readouterr().err
    assert not (tmp_path / "posts").exists()


def test_safe_send_and_drafts_stay_green(monkeypatch, tmp_path):
    run, modes = _fake_week(monkeypatch, safe=False)
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "draft", "--no-llm", "--out", str(tmp_path / "out")]) == 0
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "dry-run", "--no-llm", "--out", str(tmp_path / "out")]) == 0
    run, modes = _fake_week(monkeypatch, safe=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run.posts, "was_sent", lambda r: False)
    assert run.main(["--week", "2026-11-16", "--topics", "short", "--mode", "send", "--no-llm", "--out", str(tmp_path / "out")]) == 0
    assert modes == ["send"]
