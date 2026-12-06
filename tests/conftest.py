import pytest

from usajobs_weekly import run, subject


@pytest.fixture(autouse=True)
def no_subject_model_call(monkeypatch):
    """The workflow runs pytest with ANTHROPIC_API_KEY set: a test that builds an email with use_llm=True must not
    call the subject model for real. A test that wants the call passes its own call= to subject.options/make."""
    def fail(*a, **k):
        raise RuntimeError("no model calls in tests")
    monkeypatch.setattr(subject, "CALL", fail)


@pytest.fixture(autouse=True)
def no_buttondown_lookup(monkeypatch):
    """run.unsent asks Buttondown which editions already went out; tests that want it call run.unsent themselves
    with topic_mail.core.find_edition patched."""
    monkeypatch.setattr(run, "unsent", lambda keys, week: keys)
