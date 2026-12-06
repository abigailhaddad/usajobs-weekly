"""The weekly workflow's send step and failure notice come from topic-mail at the pinned commit: the send-mode action
(a held send exits 3 and fails the step) and the notify workflow, which opens an issue when the run fails or is
cancelled, but only for scheduled runs and real dispatches, never for example or dry-run dispatches."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF = yaml.safe_load((ROOT / ".github" / "workflows" / "weekly.yml").read_text())
PIN = "1533528"   # the pip pin (short)
SHA = "15335284bae4b61bf3212f8d4fb349de39259eed"   # uses: lines need the full SHA


def test_send_step_uses_send_mode():
    step = next(s for s in WF["jobs"]["week"]["steps"] if s.get("name") == "Build the week")
    assert step["uses"] == f"abigailhaddad/topic-mail/.github/actions/send-mode@{SHA}"
    w = step["with"]
    assert w["example"] == "${{ inputs.example }}" and w["mode"] == "${{ inputs.mode }}"
    assert w["send-enabled"] == "${{ vars.SEND_ENABLED }}" and w["preview-to"] == "${{ secrets.PREVIEW_TO }}"
    assert "${{" not in w["run"]   # inputs reach the command through env
    assert step["env"] == {"TOPICS": "${{ inputs.topics }}", "SCHEDULED": "${{ inputs.scheduled }}", "WEEK": "${{ inputs.week }}"}


def test_notify_job_on_failure():
    job = WF["jobs"]["notify"]
    assert job["needs"] == "week" and job["if"] == "always()"
    assert job["uses"] == f"abigailhaddad/topic-mail/.github/workflows/notify.yml@{SHA}"
    assert job["permissions"] == {"issues": "write"}
    assert job["with"] == {"result": "${{ needs.week.result }}", "title": "USAJobs weekly topics run failed",
                           "example": "${{ inputs.example == true }}", "mode": "${{ inputs.mode || '' }}",
                           "scheduled": "${{ inputs.scheduled == true }}"}
    assert WF["permissions"]["contents"] == "write"   # the week job keeps its permission


def test_topic_mail_pinned():
    assert f"topic-mail@{PIN}" in (ROOT / "pyproject.toml").read_text()


def test_a_scheduled_dispatch_acts_as_the_scheduled_run():
    # The newsletter-cron Worker (abigailhaddad/topic-mail cron-trigger/) starts the Tuesday run with a dispatch,
    # scheduled: true, because GitHub's schedule fired hours late or not at all. Like the scheduled run it passes no
    # --topics (the CLI's own list), send-mode gives it the scheduled run's arguments, and notify treats it as real.
    assert WF[True]["workflow_dispatch"]["inputs"]["scheduled"] == {
        "description": "Act as the scheduled run (used by the newsletter-cron Worker)", "type": "boolean", "default": False}
    step = next(s for s in WF["jobs"]["week"]["steps"] if s.get("name") == "Build the week")
    assert step["with"]["scheduled"] == "${{ inputs.scheduled }}"
    assert 'if [ "$GITHUB_EVENT_NAME" != "schedule" ] && [ "$SCHEDULED" != "true" ]; then set -- --topics "$TOPICS" "$@"; fi' \
        in step["with"]["run"]
    text = (ROOT / ".github" / "workflows" / "weekly.yml").read_text()
    assert "event_name" not in text and "github.event.schedule" not in text and text.count("GITHUB_EVENT_NAME") == 1


def test_scheduled_dispatch_passes_no_topics(tmp_path):
    # run the step's shell line with each event: a scheduled run and a scheduled dispatch call the CLI the same way
    import subprocess
    step = next(s for s in WF["jobs"]["week"]["steps"] if s.get("name") == "Build the week")
    line = step["with"]["run"].splitlines()[0]
    def args(event, scheduled):
        env = {"GITHUB_EVENT_NAME": event, "SCHEDULED": scheduled, "TOPICS": "a,b", "PATH": "/usr/bin:/bin"}
        return subprocess.run(["bash", "-c", line + '; printf "<%s>" "$@"', "x", "--mode", "send"], env=env,
                              capture_output=True, text=True, check=True).stdout
    assert args("schedule", "") == args("workflow_dispatch", "true") == "<--mode><send>"
    assert args("workflow_dispatch", "false") == "<--topics><a,b><--mode><send>"


def test_only_the_worker_schedules_the_run():
    # GitHub's schedule fired hours late or not at all; the newsletter-cron Worker's dispatch is the only scheduled run,
    # so a GitHub schedule would only add a late second run.
    assert set(WF[True]) == {"workflow_dispatch"}


def test_a_manual_run_waits_for_a_scheduled_one():
    assert WF["concurrency"] == {"group": "${{ github.workflow }}", "cancel-in-progress": False}
