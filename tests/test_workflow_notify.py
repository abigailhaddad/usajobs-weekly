"""The weekly workflow opens an issue when the run fails or is cancelled (a held send exits 2, so it counts),
but only for scheduled runs and real dispatches, never for example or dry-run dispatches."""
from pathlib import Path

import yaml

WF = yaml.safe_load((Path(__file__).resolve().parents[1] / ".github" / "workflows" / "weekly.yml").read_text())


def test_notify_job_on_failure():
    job = WF["jobs"]["notify"]
    assert job["needs"] == "week"
    cond = job["if"]
    for s in ("always()", "needs.week.result == 'failure'", "needs.week.result == 'cancelled'",
              "github.event_name == 'schedule'", "!inputs.example", "inputs.mode != 'dry-run'"):
        assert s in cond
    assert job["permissions"] == {"issues": "write"}
    run = job["steps"][0]["run"]
    assert "gh issue comment" in run and "gh issue create" in run
    assert WF["permissions"]["contents"] == "write"   # the week job keeps its permission
