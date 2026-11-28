"""How each topic's list is made. Shown on the topic's page on data-stories.abigailhaddad.com (from the
methods/<slug>.md files `python -m usajobs_weekly.methods` writes), not in every email: each email ends with
one line linking there. tests/test_methods.py checks the committed files match this module.

One sentence, then one bullet per step, each linking to the file that holds that step's rules. Nothing here
states a value that lives in code (a grade cutoff, a count, a model, a term): the linked files are the source,
so the page can't drift from them.
"""
from __future__ import annotations

import sys
from pathlib import Path

SITE = "https://data-stories.abigailhaddad.com"
REPO = "https://github.com/abigailhaddad/usajobs-weekly"   # the one place the repo URL is written
CODE = REPO + "/blob/main/src/usajobs_weekly/"
DATA = "- Data: [USAJobs postings, mirrored on Hugging Face](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)"
LIVE = f"- Live check: every posting against its usajobs.gov page before sending ([verify.py]({CODE}verify.py))"
PROMPTS = f"[prompts.yaml]({CODE}prompts.yaml)"
CLAUDE_CHECKS = f"- Checks on Claude's text: names, numbers and quotes against the postings ([llm.py]({CODE}llm.py), [synth.py]({CODE}synth.py))"


def _page(first: str, *bullets: str) -> str:
    return first + "\n\n" + "\n".join(bullets) + "\n"


METHODS = {
    "senior-tech": _page(
        "Senior federal tech job postings opened on USAJobs each week.",
        DATA,
        f"- Selection: grade, series and pay rules in [select.py]({CODE}select.py), other pay plans by [pay_equivalents.yaml]({CODE}pay_equivalents.yaml)",
        f"- Claude: picks one duty per job and writes the opening ({PROMPTS})",
        CLAUDE_CHECKS, LIVE),
    "short": _page(
        "Higher-grade federal job postings on USAJobs that were open for applications only briefly.",
        DATA,
        f"- Selection: window and grade rules in [select.py]({CODE}select.py), other pay plans by [pay_equivalents.yaml]({CODE}pay_equivalents.yaml)",
        f"- Claude: writes the opening ({PROMPTS})",
        CLAUDE_CHECKS, LIVE),
    "weird": _page(
        "Federal job postings on USAJobs in occupations that are rarely posted.",
        DATA,
        f"- Selection: rare-series rule in [select.py]({CODE}select.py)",
        f"- Claude: writes the opening and one line per job ({PROMPTS})",
        CLAUDE_CHECKS, LIVE),
    "edits": _page(
        "The week's federal job postings on USAJobs with the most copyediting errors.",
        DATA,
        f"- Screen: the code error screen that ranks postings, in [edits.py]({CODE}edits.py)",
        f"- Claude: copyedits the top postings and writes the opening ({PROMPTS})",
        CLAUDE_CHECKS, LIVE),
    "titles": _page(
        "The week's least plain-language federal job titles on USAJobs, each with a plainer version.",
        DATA,
        f"- Selection: the week's distinct titles, in [titles.py]({CODE}titles.py)",
        f"- Claude: picks the least plain titles and writes a plain title from each job's duties ({PROMPTS})",
        CLAUDE_CHECKS, LIVE),
    "spc": _page(
        "Federal job postings on USAJobs placed in Schedule Policy/Career. No AI is used.",
        DATA,
        f"- Selection: the search terms and wording rules in [select.py]({CODE}select.py)",
        LIVE),
}


def footer(slug: str) -> str:
    from .render import TEXT
    return TEXT["footer"].format(site=SITE, slug=slug, repo=REPO)


def text(slug: str) -> str:
    return METHODS[slug]


def write(root: Path) -> list[Path]:
    out = []
    for slug in METHODS:
        p = root / "methods" / f"{slug}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text(slug), encoding="utf-8")
        out.append(p)
    return out


if __name__ == "__main__":
    for p in write(Path(sys.argv[1] if len(sys.argv) > 1 else ".")):
        print(p)
