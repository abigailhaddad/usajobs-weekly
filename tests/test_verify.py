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
