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


def test_email_ends_with_one_short_footer_line():
    b = render.body("Opening.", [("Jobs", ["- a job"])], "senior-tech", claude=True)
    assert b.splitlines()[-1] == ("Written with Claude. [How this is made](https://data-stories.abigailhaddad.com/senior-tech/#how)"
                                 " · [Code](https://github.com/abigailhaddad/usajobs-weekly)")
    assert "past editions" not in b and "checked in code" not in b and "*" not in b.splitlines()[-2:][0]
    assert b.count("Claude") == 1                                        # no separate Claude note line


def test_code_only_footer_says_nothing_about_claude():
    b = render.body(None, [("Jobs", ["- a job"])], "spc")
    assert b.splitlines()[-1] == ("[How this is made](https://data-stories.abigailhaddad.com/spc/#how)"
                                 " · [Code](https://github.com/abigailhaddad/usajobs-weekly)")
    assert "Claude" not in b


def _rule_literals() -> set[str]:
    """Strings that live in the rules files: regex patterns, quoted phrases and list entries in select.py,
    edits.py and prompts.yaml. None of them belongs on a methods page (link to the file instead)."""
    import re
    import yaml
    out = set()
    for f in ["select.py", "edits.py", "titles.py", "verify.py"]:
        src = (ROOT / "src" / "usajobs_weekly" / f).read_text(encoding="utf-8")
        for m in re.findall(r'r?"([^"\n]{8,})"', src):
            out |= {m} | {part.strip("^$()?: ") for part in m.split("|")}   # each alternative of a regex too
    cfg = yaml.safe_load((ROOT / "src" / "usajobs_weekly" / "prompts.yaml").read_text(encoding="utf-8"))
    out |= {k for ks in cfg["labels"].values() for k in ks if len(k) >= 8}
    return {x for x in out if len(x) >= 10 and not x.endswith((".py", ".yaml")) and re.search(r"[\s\\(\[|?*+]", x)}


def test_methods_pages_hard_code_nothing_that_drifts():
    """No model id, dollar amount, number, or term copied from the rules files: the page links to them."""
    import re
    literals = _rule_literals()
    for slug in TOPICS:
        md = methods.text(slug)
        prose = re.sub(r"\]\([^)]*\)", "]", md)          # link targets aside
        assert "claude-" not in md.lower(), slug
        assert not re.search(r"\$\s?\d", prose), slug
        assert not re.search(r"\d", prose), f"{slug}: a number belongs in the linked file, not the page"
        names = " ".join(" ".join(v.values()) for v in TOPICS.values()).lower()   # a topic's own name may appear
        hits = [x for x in literals if x.lower() in prose.lower() and x.lower() not in names]
        assert not hits, f"{slug}: copied from the rules: {hits}"


def test_methods_page_shape_one_sentence_then_linked_bullets():
    for slug in TOPICS:
        first, rest = methods.text(slug).split("\n\n", 1)
        assert "\n" not in first
        for b in rest.strip().splitlines():
            assert b.startswith("- ") and "](https://" in b, (slug, b)
