"""Every word the code writes into an email lives in the text: section of prompts.yaml: none of it is also typed
into the code, every key there is used, and each topic's Buttondown tag is written only there (topic_mail.checks).
The footer's words are topic-mail's (its text.yaml).

The code check scans the whole source, comments included (literals=False). topics.<key>.tag / .subject are read by
topic key in run.py, so the children of topics are not looked up by name; pay_plans.<plan> likewise by pay plan
(render.pay_gloss)."""
from pathlib import Path

from topic_mail import checks

from usajobs_weekly.render import TEXT

ROOT = Path(__file__).resolve().parents[1]
CODE = sorted((ROOT / "src").rglob("*.py"))


def test_no_text_typed_into_code():
    assert not checks.text_in_code_problems(TEXT, CODE, literals=False)


def test_every_text_key_is_used():
    assert not checks.unused_text_keys(TEXT, CODE, skip=("topics", "pay_plans"))   # pay_plans: read by plan code


def test_topic_keys_read_by_key():
    src = (ROOT / "src" / "usajobs_weekly" / "run.py").read_text(encoding="utf-8")
    for k in {k for v in TEXT["topics"].values() for k in v}:
        assert f'TOPICS[key]["{k}"]' in src or f"TOPICS[key]['{k}']" in src, k


def test_topic_tags_unique():
    tags = [t["tag"] for t in TEXT["topics"].values()]
    assert len(set(tags)) == len(tags)
