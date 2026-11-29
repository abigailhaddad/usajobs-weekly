"""README.md stays short enough not to go out of date (topic_mail.checks.readme_problems): no model ids, dollar
amounts or numbers in its prose (counts, dates, thresholds, schedules belong in the files it links to), it links the
data and the website, and every relative link points at a file that exists."""
from pathlib import Path

from topic_mail import checks

README = Path(__file__).resolve().parents[1] / "README.md"
MUST_LINK = ["https://huggingface.co/datasets/abigailhaddad/usajobs-scraping", "https://data-stories.abigailhaddad.com/"]


def test_readme():
    assert not checks.readme_problems(README, must_link=MUST_LINK)
