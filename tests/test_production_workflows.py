"""deploy-production's manual run is a dry run that can't touch, record or promote production.

    pytest -q tests/test_production_workflows.py

A dry run runs from any branch, so these are the properties that make that safe: it uses the `vcl` environment (the
`production` one allows main only), always reserves a new instance instead of the live one, skips recording production
and the whole `record` job (tag, promote, publish), and ends its instance. Changing the workflows without keeping these
should fail here, not on a live run.
"""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"


def load(name: str) -> dict:
    wf = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))  # PyYAML reads the key `on` as True
    return wf


def step(job: dict, name_start: str) -> dict:
    return next(s for s in job["steps"] if s.get("name", "").startswith(name_start))


def test_a_manual_deploy_is_a_dry_run_by_default():
    inputs = load("deploy-production.yml")["on"]["workflow_dispatch"]["inputs"]
    assert inputs["dry_run"]["type"] == "boolean" and inputs["dry_run"]["default"] is True


def test_a_dry_run_skips_the_record_job():
    jobs = load("deploy-production.yml")["jobs"]
    assert "inputs.dry_run" in jobs["record"]["if"] and jobs["record"]["if"].strip().startswith("${{ !(")
    assert "inputs.dry_run" in str(jobs["rollout"]["with"]["dry_run"])


def test_a_push_to_main_is_never_a_dry_run():
    wf = load("deploy-production.yml")
    for expression in (wf["env"]["DRY_RUN"], wf["jobs"]["rollout"]["with"]["dry_run"], wf["jobs"]["record"]["if"]):
        assert "github.event_name == 'workflow_dispatch'" in expression


def test_a_dry_run_uses_the_vcl_environment():
    job = load("production-rollout.yml")["jobs"]["rollout"]
    assert job["environment"] == "${{ inputs.dry_run && 'vcl' || 'production' }}"


def test_a_dry_run_never_looks_up_or_records_the_live_production():
    job = load("production-rollout.yml")["jobs"]["rollout"]
    find = step(job, "Find the live production instance")["run"]
    assert 'if [ "$DRY_RUN" != "true" ]; then live=$(python scripts/vcl_staging.py live' in find
    assert "!inputs.dry_run" in step(job, "Record it as production")["if"]
    assert "!inputs.dry_run" in step(job, "How to reach production")["if"]


def test_a_dry_run_always_ends_its_instance():
    job = load("production-rollout.yml")["jobs"]["rollout"]
    end = step(job, "Dry run: end the throwaway instance")
    assert end["if"].startswith("always()") and "inputs.dry_run" in end["if"]
    assert "vcl down" in end["run"] and "vcl_ledger.py remove" in end["run"]
    # ...and the normal cleanup, which keeps a serving production, doesn't also run for it
    assert "!inputs.dry_run" in step(job, "End the new reservation if nothing is serving")["if"]
