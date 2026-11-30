"""The production playbook's conditionals are real booleans, as ansible-core 2.19+ requires.

    pytest -q tests/test_production_playbook.py

ansible-core 2.19 fails a task whose `when`, `until`, `failed_when` or `assert` result isn't a boolean. Jinja's `and` and
`or` return an operand, so `image and version` is a string, and a bare variable such as `fail_reason` is whatever it
holds. production-rollout.yml installs the latest ansible-core, so the first production deploy failed on exactly this.
"""

import re
from pathlib import Path

import jinja2
import pytest
import yaml

PLAYBOOK = Path(__file__).parents[1] / "infra" / "ansible" / "production.yml"
KEYS = ("when", "until", "failed_when", "changed_when")


def conditionals(node) -> list[str]:
    """Every conditional expression in the playbook (YAML booleans like `changed_when: false` excluded)."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in KEYS and isinstance(value, str):
                found.append(value.strip())
            elif key == "that":
                found += [v.strip() for v in ([value] if isinstance(value, str) else value) if isinstance(v, str)]
            else:
                found += conditionals(value)
    elif isinstance(node, list):
        for item in node:
            found += conditionals(item)
    return found


def check_arguments() -> str:
    task = next(t for t in yaml.safe_load(PLAYBOOK.read_text())[0]["tasks"] if t["name"] == "Check the arguments")
    return task["ansible.builtin.assert"]["that"][1]


def evaluate(expression: str, **values):
    env = jinja2.Environment()
    env.filters["bool"] = lambda v: v if isinstance(v, bool) else str(v).lower() in ("true", "yes", "1")  # Ansible's
    return env.compile_expression(expression)(**values)


def test_the_playbook_has_conditionals():
    assert len(conditionals(yaml.safe_load(PLAYBOOK.read_text()))) > 10


def test_no_conditional_is_a_bare_variable():
    bare = [c for c in conditionals(yaml.safe_load(PLAYBOOK.read_text())) if re.fullmatch(r"[A-Za-z_][\w.]*", c)]
    assert not bare, f"compare or test these instead (e.g. `x | length > 0`, `x is finished`): {bare}"


@pytest.mark.parametrize(
    "values",
    [
        {"mode": "deploy", "break_model": False, "image": "ghcr.io/o/r/serve:sha-abc", "version": "model-1"},
        {"mode": "deploy", "break_model": False, "image": "", "version": ""},
        {"mode": "deploy", "break_model": True, "image": "", "version": ""},
        {"mode": "undo", "break_model": False, "image": "", "version": ""},
    ],
)
def test_the_argument_check_is_a_boolean(values):
    assert isinstance(evaluate(check_arguments(), **values), bool)


def test_the_argument_check_still_requires_image_and_version_to_deploy():
    deploy = {"mode": "deploy", "break_model": False}
    assert evaluate(check_arguments(), **deploy, image="ghcr.io/o/r/serve:sha-abc", version="model-1") is True
    assert evaluate(check_arguments(), **deploy, image="ghcr.io/o/r/serve:sha-abc", version="") is False
    assert evaluate(check_arguments(), **deploy, image="", version="") is False
