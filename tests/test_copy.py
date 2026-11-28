"""Every word the code writes into an email lives in the text: section of prompts.yaml: none of it is also typed
into the code, every key there is used, and each topic's Buttondown tag is written only there."""
import re
from pathlib import Path

from usajobs_weekly.render import TEXT

ROOT = Path(__file__).resolve().parents[1]
CODE = {p: p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py")}
ALL_CODE = "\n".join(CODE.values())


def _leaves(d, path=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, path + (k,))
        else:
            yield path + (k,), v


def test_no_text_typed_into_code():
    for key, value in _leaves(TEXT):
        head = value[:40]
        for p, text in CODE.items():
            assert head not in text, f"{p.name} repeats prompts.yaml text.{'.'.join(key)}: {head!r}"


def test_every_text_key_is_used():
    for key, _ in _leaves(TEXT):
        if key[0] == "topics":       # topics.<key>.tag / .subject are read by topic key in run.py
            assert re.search(rf"""TOPICS\[key\]\[["']{key[-1]}["']\]""", ALL_CODE), key
        else:
            assert re.search(rf"""\[["']{key[-1]}["']""", ALL_CODE), key


def test_topic_tags_unique():
    tags = [t["tag"] for t in TEXT["topics"].values()]
    assert len(set(tags)) == len(tags)
