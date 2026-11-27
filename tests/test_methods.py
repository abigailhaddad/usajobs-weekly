"""The methods pages the hub shows must match the code's own description (methods.py)."""
from pathlib import Path

from usajobs_weekly import methods, render
from usajobs_weekly.run import TOPICS

ROOT = Path(__file__).resolve().parents[1]


def test_every_topic_has_a_committed_methods_file_matching_the_module():
    assert set(methods.METHODS) == set(TOPICS)
    for slug in TOPICS:
        f = ROOT / "methods" / f"{slug}.md"
        assert f.read_text(encoding="utf-8") == methods.text(slug), f"run python -m usajobs_weekly.methods to update {f}"


def test_email_ends_with_one_link_line_not_the_method():
    b = render.body("Opening.", [("Jobs", ["- a job"])], "senior-tech")
    assert b.splitlines()[-1] == "*How this list is made, and past editions: https://data-stories.abigailhaddad.com/senior-tech/#how*"
    assert "Historical API" not in b and "How this list is made:" not in b


def test_claude_note_only_when_claude_wrote_something():
    with_claude = render.body("Opening.", [("Jobs", ["- a job"])], "weird", claude=True)
    without = render.body(None, [("Jobs", ["- a job"])], "spc")
    assert "Written with Claude" in with_claude and "Written with Claude" not in without
    assert with_claude.splitlines()[-1].startswith("*How this list is made")
