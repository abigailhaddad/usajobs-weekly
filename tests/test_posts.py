"""Posts for the Federal Data Stories site (written by topic_mail.posts) meet the hub's contract: each topic's folder
is its key, and topic is that topic's Buttondown tag."""
from pathlib import Path

from topic_mail import checks, posts

from usajobs_weekly.run import TOPICS

ROOT = Path(__file__).resolve().parents[1]
TAGS = {k: v["tag"] for k, v in TOPICS.items()}


def test_committed_posts():
    assert not checks.post_problems(ROOT, TAGS)


def test_post_written_like_run(tmp_path):
    body = 'Line with "quotes" and a colon: here\n\n- item\n'
    posts.write_post(tmp_path, TAGS["senior-tech"], "senior-tech", "2026-11-16",
                     'Subject: "x" — week of November 16–22, 2026 (86)', body, sent_at="2026-11-23T15:00:00Z")
    assert not checks.post_problems(tmp_path, TAGS)
    assert posts.read_post(tmp_path / "posts" / "senior-tech" / "2026-11-16.md")[1] == body
