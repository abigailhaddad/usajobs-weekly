"""Reaching the Claude spending limit fails the run and nothing is sent (Abigail, Dec 1, 2026): no partial email, no
draft, no post, no note. Both ways of reaching it count: the worst-case estimate before a call (refused up front) and
the running tally of what the calls cost. Every topic is built before any is written or sent, so a limit reached in
the last topic still stops the first one. run.main exits CAP_EXIT (4, not the held-send 3), so the workflow step
fails and the notify job opens an issue. No test calls the API: llm.client() is a fake with fixed answers and usage."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from usajobs_weekly import llm, run, subject

TEXT = "Duties: The incumbent drives a forklift in an ammunition storage area and keeps the inventory records."


class FakeClient:
    """Stands in for anthropic.Anthropic(): every parse call returns an ItemNote and reports `tokens_out` output tokens
    (Opus 5.5 at $20 per million: 100,000 tokens = $2.00)."""

    def __init__(self, tokens_in=1_000, tokens_out=200):
        self.calls, self.tokens_in, self.tokens_out = [], tokens_in, tokens_out
        self.beta = NS(messages=NS(parse=self.parse))

    def parse(self, *, model, max_tokens, system, messages, output_format, **k):
        self.calls.append((model, output_format.__name__))
        out = llm.ItemNote(note="Drives a forklift in an ammunition storage area.",
                           quote="drives a forklift in an ammunition storage area")
        return NS(stop_reason="end_turn", parsed_output=out,
                  usage=NS(input_tokens=self.tokens_in, output_tokens=self.tokens_out, cache_read_input_tokens=0,
                           cache_creation_input_tokens=0))


@pytest.fixture
def fake(monkeypatch):
    def make(**k):
        c = FakeClient(**k)
        monkeypatch.setattr(llm, "client", lambda: c)
        return c
    return make


def note():
    return llm.item_note("Forklift Operator", "Department of the Army", TEXT)


def test_estimate_over_the_limit_refuses_before_any_call(fake, monkeypatch):
    c = fake()
    monkeypatch.setattr(llm, "LEDGER", llm.Ledger(0.02))    # a note call's worst case alone: 1,500 tokens = $0.03
    with pytest.raises(llm.CapReached, match="could take Claude spend"):
        note()
    assert c.calls == []


def test_running_tally_over_the_limit_raises(fake, monkeypatch):
    fake(tokens_out=100_000)                                 # the estimate lets the call through; it cost $2.00
    monkeypatch.setattr(llm, "LEDGER", llm.Ledger(1.0))
    with pytest.raises(llm.CapReached, match="passed the run's limit"):
        note()
    assert llm.LEDGER.usd == pytest.approx(2.004)


def test_under_the_limit_the_cost_is_counted(fake, monkeypatch):
    fake(tokens_in=1_000, tokens_out=200)
    monkeypatch.setattr(llm, "LEDGER", llm.Ledger(1.0))
    assert note() == "Drives a forklift in an ammunition storage area."
    assert llm.LEDGER.as_dict()["usd"] == pytest.approx(0.008) and llm.LEDGER.calls == 1


def test_a_model_with_no_price_is_refused_before_the_call(fake, monkeypatch):
    c = fake()
    monkeypatch.setattr(llm, "MODEL", "claude-new-model")
    with pytest.raises(llm.CapReached, match="no price"):
        note()
    assert c.calls == []


def test_the_shorter_note_retry_does_not_swallow_the_limit(fake, monkeypatch):
    # the retry's other failures leave the job without a line; the limit goes through
    fake()
    monkeypatch.setattr(llm, "note_problems", lambda *a: [f"{llm.TOO_LONG} {llm.NOTE_MAX} words (30)"])
    monkeypatch.setattr(llm, "shorten_note", lambda n: (_ for _ in ()).throw(llm.CapReached("limit")))
    with pytest.raises(llm.CapReached):
        note()


def test_the_subject_does_not_swallow_the_limit():
    # any other failure of the subject call falls back to the item's title; the limit goes through
    from test_subject import NAME, SENTENCE, TEXT as POSTING, vet_item

    def call(*a, **k):
        raise llm.CapReached("limit")
    with pytest.raises(llm.CapReached):
        subject.make(NAME, vet_item(), SENTENCE, POSTING, write=True, call=call)


@pytest.fixture
def week(monkeypatch, tmp_path):
    """run.main around a two-topic week: the first topic builds fine; the second makes `calls` real (fake-client)
    calls through llm._parse, so the limit is reached in the second topic."""
    wk = pd.DataFrame({"usajobsControlNumber": ["1"], "positionTitle": ["Forklift Operator"], "text": [TEXT],
                       "hiringAgencyName": ["Department of the Army"], "positionOpenDate": ["2026-11-24"]})
    monkeypatch.setattr(run.data, "load_week", lambda w: wk.copy())
    monkeypatch.setattr(run.data, "load_history", lambda w: wk.iloc[0:0])
    monkeypatch.setattr(run.data, "thin_days", lambda *a: [])
    monkeypatch.setattr(run, "check_live", lambda keys, wk, history: (wk, {"safe_to_send": True, "postings": 1}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    built = []

    def build(key, week_, wk_, history, use_llm):
        built.append(key)
        if key == "short":
            for _ in range(3):
                note()
        return {"topic": run.TOPICS[key]["tag"], "subject": "S", "body": "B", "count": 1, "edition": str(week_)}
    monkeypatch.setattr(run, "build", build)
    sent = []
    import topic_mail
    monkeypatch.setattr(topic_mail, "send", lambda *a, mode, **k: sent.append(mode) or {"action": mode, "status": "sent"})
    monkeypatch.setattr(run.posts, "write_post", lambda *a, **k: sent.append("post"))
    monkeypatch.chdir(tmp_path)
    args = ["--week", "2026-11-23", "--topics", "senior-tech,short", "--out", str(tmp_path / "out")]
    return args, built, sent, tmp_path


@pytest.mark.parametrize("mode", ["send", "draft"])
@pytest.mark.parametrize("tokens_out, cap", [(100_000, 1.0),     # the second topic's first call costs $2.00
                                             (1_000, 0.05)])     # $0.024 a call: the second call's worst case won't fit
def test_limit_reached_sends_nothing_saves_nothing_and_fails(fake, week, capsys, mode, tokens_out, cap):
    args, built, sent, tmp = week
    fake(tokens_out=tokens_out)
    assert run.main(args + ["--mode", mode, "--cap", str(cap)]) == run.CAP_EXIT == 4
    assert built == ["senior-tech", "short"]                  # the first topic was built...
    assert sent == []                                         # ...but nothing was drafted, sent or posted
    assert not list((tmp / "out").glob("*.md"))               # and no email was written
    assert not (tmp / "posts").exists()
    assert "::error::SPEND CAP REACHED, nothing sent" in capsys.readouterr().err


def test_under_the_limit_both_topics_go_out_and_the_spend_is_logged(fake, week, capsys):
    args, built, sent, tmp = week
    fake(tokens_in=1_000, tokens_out=200)
    assert run.main(args + ["--mode", "draft"]) == 0
    assert sent == ["draft", "draft"]
    line = next(x for x in capsys.readouterr().err.splitlines() if "claude_spend" in x)
    spend = json.loads(line)["claude_spend"]
    assert spend["calls"] == 3 and spend["usd"] == pytest.approx(0.024) and spend["cap_usd"] == llm.CAP_USD


def test_prices_and_limit():
    assert llm.PRICES["claude-opus-5-5"] == (4.0, 20.0) and llm.PRICES["claude-haiku-5-5"] == (0.10, 0.50)
    assert {llm.MODEL, llm.SHORTEN_MODEL, llm.CONFIG["subject_model"]} <= set(llm.PRICES)
    # the evidence beside cap_usd_per_run: the busiest replayed week's ceiling was $7.42 (every call at max_tokens)
    assert llm.CAP_USD >= 3 * 7.42 - 0.5
