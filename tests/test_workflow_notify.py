"""The weekly workflow's send step and failure notice come from topic-mail at the pinned commit: the send-mode action
(a held send exits 3 and fails the step) and the notify workflow, which opens an issue when the run fails or is
cancelled, but only for scheduled runs and real dispatches, never for example or dry-run dispatches."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF = yaml.safe_load((ROOT / ".github" / "workflows" / "weekly.yml").read_text())
PIN = "3d09370"   # the pip pin (short)
SHA = "3d09370028740339283578e4c96206193b0f730a"   # uses: lines need the full SHA


def test_send_step_uses_send_mode():
    step = next(s for s in WF["jobs"]["week"]["steps"] if s.get("name") == "Build the week")
    assert step["uses"] == f"abigailhaddad/topic-mail/.github/actions/send-mode@{SHA}"
    w = step["with"]
    assert w["example"] == "${{ inputs.example }}" and w["mode"] == "${{ inputs.mode }}"
    assert w["send-enabled"] == "${{ vars.SEND_ENABLED }}" and w["preview-to"] == "${{ secrets.PREVIEW_TO }}"
    assert "${{" not in w["run"]   # inputs reach the command through env
    assert step["env"] == {"TOPICS": "${{ inputs.topics }}", "WEEK": "${{ inputs.week }}"}


def test_notify_job_on_failure():
    job = WF["jobs"]["notify"]
    assert job["needs"] == "week" and job["if"] == "always()"
    assert job["uses"] == f"abigailhaddad/topic-mail/.github/workflows/notify.yml@{SHA}"
    assert job["permissions"] == {"issues": "write"}
    assert job["with"] == {"result": "${{ needs.week.result }}", "title": "USAJobs weekly topics run failed",
                           "example": "${{ inputs.example == true }}", "mode": "${{ inputs.mode || '' }}"}
    assert WF["permissions"]["contents"] == "write"   # the week job keeps its permission


def test_topic_mail_pinned():
    assert f"topic-mail@{PIN}" in (ROOT / "pyproject.toml").read_text()
