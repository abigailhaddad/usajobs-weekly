"""Posts for the Federal Data Stories site: path, front matter, body kept exactly."""
import yaml

from usajobs_weekly import posts


def test_write_post_front_matter_and_body(tmp_path):
    body = 'Line with "quotes" and a colon: here\n\n- item\n'
    p = posts.write_post(tmp_path, "Senior tech jobs", "senior-tech", "2026-11-16",
                         'Subject: "x" — week of November 16–22, 2026 (86)', body, sent_at="2026-11-23T15:00:00Z")
    assert p == tmp_path / "posts" / "senior-tech" / "2026-11-16.md"
    text = p.read_text(encoding="utf-8")
    _, front, rest = text.split("---\n", 2)
    meta = yaml.safe_load(front)
    assert meta["topic"] == "Senior tech jobs" and meta["slug"] == "senior-tech"
    assert str(meta["week"]) == "2026-11-16"
    assert meta["subject"] == 'Subject: "x" — week of November 16–22, 2026 (86)'
    assert rest == body


def test_was_sent():
    assert posts.was_sent({"status": "about_to_send"})
    assert posts.was_sent({"status": "scheduled"})
    assert posts.was_sent({"action": "skipped: already sent or scheduled", "status": "sent"})
    assert not posts.was_sent({"status": "draft", "action": "created draft"})
    assert not posts.was_sent({"action": "dry-run: nothing written", "status": None})
