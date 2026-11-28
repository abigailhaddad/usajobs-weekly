"""README.md stays short enough not to go out of date: no model ids, dollar amounts or numbers in its prose
(counts, dates, thresholds, schedules belong in the files it links to), and it links the data and the website."""
import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"
MUST_LINK = ["https://huggingface.co/datasets/abigailhaddad/usajobs-scraping", "https://data-stories.abigailhaddad.com/"]


def _prose(md: str) -> str:
    md = re.sub(r"```.*?```", " ", md, flags=re.S)               # code blocks
    md = re.sub(r"^(?: {4}|\t).*$", " ", md, flags=re.M)         # indented code
    md = re.sub(r"`[^`]*`", " ", md)                             # inline code
    md = re.sub(r"\]\([^)]*\)", "]", md)                         # link targets
    return "\n".join(ln for ln in md.splitlines() if not re.match(r"\s*(?:MIT|Copyright)\b", ln))


def test_readme_hard_codes_nothing_that_drifts():
    md = README.read_text(encoding="utf-8")
    assert "claude-" not in md.lower()
    prose = _prose(md)
    assert not re.search(r"\$\s?\d", prose)
    assert not re.search(r"\d", prose), [ln for ln in prose.splitlines() if re.search(r"\d", ln)]


def test_readme_links_the_data_and_the_website():
    md = README.read_text(encoding="utf-8")
    for url in MUST_LINK:
        assert f"]({url}" in md, url


def test_readme_relative_links_point_at_files_that_exist():
    md = README.read_text(encoding="utf-8")
    for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", md):
        assert (README.parent / target).exists(), target
