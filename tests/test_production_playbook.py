"""The production playbook: conditionals are real booleans (ansible-core 2.19+), and the image pull can't be stopped
by one quirk or leak the GHCR token.

    pytest -q tests/test_production_playbook.py

ansible-core 2.19 fails a task whose `when`, `until`, `failed_when` or `assert` result isn't a boolean. Jinja's `and` and
`or` return an operand, so `image and version` is a string, and a bare variable such as `fail_reason` is whatever it
holds. production-rollout.yml installs the latest ansible-core, so the first production deploy failed on exactly this.
The second failed in the image pull, with crictl's error hidden by no_log; the pull now has fallbacks and shows errors.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import jinja2
import pytest
import yaml

PLAYBOOK = Path(__file__).parents[1] / "infra" / "ansible" / "production.yml"
KEYS = ("when", "until", "failed_when", "changed_when")
TOKEN = "ghs_FAKEtoken0123456789"
IMAGE = "ghcr.io/o/r/serve:sha-abc"


def tasks() -> list[dict]:
    return yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8"))[0]["tasks"]


def all_tasks(items=None) -> list[dict]:
    """Every task, including those inside block / rescue / always."""
    found = []
    for t in tasks() if items is None else items:
        found.append(t)
        for section in ("block", "rescue", "always"):
            found += all_tasks(t.get(section, []))
    return found


def pull_task() -> dict:
    return next(t for t in all_tasks() if t["name"].startswith("Pull the images into containerd (")
                and "ansible.builtin.shell" in t)


def test_a_failed_pull_prints_why_containerd_died():
    block = next(t for t in all_tasks() if t["name"] == "Pull the images into containerd" and "block" in t)
    diagnosis = block["rescue"][0]["ansible.builtin.shell"]
    for source in ("containerd/containerd.log", "journalctl -u k3s", "dmesg", "NRestarts", "free -m"):
        assert source in diagnosis
    assert block["rescue"][-1].get("ansible.builtin.fail"), "the deploy must still stop after the diagnosis"


def test_k3s_runs_without_the_network_policy_controller():
    # It panics on VCL's INPUT chain (dry run #4), taking containerd down with it.
    names = [t["name"] for t in tasks()]
    config_task = next(t for t in tasks() if t.get("ansible.builtin.copy", {}).get("dest") == "/etc/rancher/k3s/config.yaml")
    config = yaml.safe_load(config_task["ansible.builtin.copy"]["content"])
    assert config["disable-network-policy"] is True
    assert config["prefer-bundled-bin"] is True
    # kube-proxy in iptables mode skips its whole rule sync on the same chain (dry run #5); nftables mode needs nft.
    assert "proxy-mode=nftables" in config["kube-proxy-arg"]
    nft = next(t for t in tasks() if t.get("ansible.builtin.apt", {}).get("name") == "nftables")
    assert names.index(nft["name"]) < names.index(config_task["name"])
    assert names.index(config_task["name"]) < names.index("Install k3s (single node, no ingress controller)")
    restart = next(t for t in tasks() if t.get("ansible.builtin.systemd", {}).get("name") == "k3s")
    assert "k3s_config.changed" in restart["when"], "an existing install must restart to pick up the config"


def test_the_deploy_checks_that_k3s_stays_up_before_pulling():
    names = [t["name"] for t in tasks()]
    check = next(t for t in tasks() if t["name"].startswith("Check that k3s stays up"))
    assert "NRestarts" in check["ansible.builtin.shell"]
    assert names.index(check["name"]) < names.index("Pull the images into containerd")


def test_the_service_must_answer_before_traffic_starts():
    names = [t["name"] for t in tasks()]
    block = next(t for t in tasks() if t["name"] == "Check the Service answers")
    assert names.index("Check the Service answers") < names.index("Decide whether there is a rollout to measure")
    diagnosis = block["rescue"][0]["ansible.builtin.shell"]
    for source in ("endpoints", "nft list table ip kube-proxy", "nft list chain ip filter INPUT", "journalctl -u k3s"):
        assert source in diagnosis
    assert block["rescue"][-1].get("ansible.builtin.fail"), "the deploy must stop when the Service doesn't answer"


def conditionals(node) -> list[str]:
    """Every conditional expression in the playbook (YAML booleans like `changed_when: false` excluded)."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key in KEYS and isinstance(value, str):
                found.append(value.strip())
            elif key in KEYS and isinstance(value, list):
                found += [v.strip() for v in value if isinstance(v, str)]
            elif key == "that":
                found += [v.strip() for v in ([value] if isinstance(value, str) else value) if isinstance(v, str)]
            else:
                found += conditionals(value)
    elif isinstance(node, list):
        for item in node:
            found += conditionals(item)
    return found


def check_arguments() -> str:
    task = next(t for t in tasks() if t["name"] == "Check the arguments")
    return task["ansible.builtin.assert"]["that"][1]


def evaluate(expression: str, **values):
    env = jinja2.Environment()
    env.filters["bool"] = lambda v: v if isinstance(v, bool) else str(v).lower() in ("true", "yes", "1")  # Ansible's
    return env.compile_expression(expression)(**values)


def test_the_playbook_has_conditionals():
    assert len(conditionals(yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8")))) > 10


def test_no_conditional_is_a_bare_variable():
    bare = [c for c in conditionals(yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8"))) if re.fullmatch(r"[A-Za-z_][\w.]*", c)]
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


# -- the image pull -------------------------------------------------------------------------------------------------


def test_the_pull_keeps_the_token_off_the_command_line():
    task = pull_task()
    assert not task.get("no_log"), "errors must be visible; the script removes the token itself"
    assert "GHCR_TOKEN" in task["environment"]
    assert "lookup('env', 'GHCR_TOKEN')" not in task["ansible.builtin.shell"]


def test_the_pull_tries_without_credentials_first():
    script = pull_task()["ansible.builtin.shell"]
    assert script.index('crictl pull "$img"') < script.index("crictl pull --creds") < script.index("ctr -n k8s.io images pull")


def stub_k3s(tmp_path: Path, behaviour: dict) -> Path:
    """A fake `k3s` (and `sleep`) on PATH. behaviour maps 'anon' / 'creds' / 'ctr' to an exit code; each call is logged."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    k3s = bin_dir / "k3s"
    k3s.write_text(f"""#!/bin/bash
echo "$*" >> "{tmp_path}/calls"
case "$*" in
  "crictl version"*) exit 0 ;;
  "crictl pull --creds"*) echo "denied for $GHCR_USER:$GHCR_TOKEN" >&2; exit {behaviour.get('creds', 1)} ;;
  "crictl pull"*) echo "anonymous pull refused" >&2; exit {behaviour.get('anon', 1)} ;;
  "ctr -n k8s.io images pull"*) echo "ctr: connection reset" >&2; exit {behaviour.get('ctr', 1)} ;;
esac
exit 2
""")
    (bin_dir / "sleep").write_text("#!/bin/bash\nexit 0\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return bin_dir


def run_pull(tmp_path: Path, behaviour: dict, token: str = TOKEN) -> subprocess.CompletedProcess:
    env = jinja2.Environment()
    env.filters["quote"] = shlex.quote  # Ansible's
    script = env.from_string(pull_task()["ansible.builtin.shell"]).render(item=IMAGE)
    bin_dir = stub_k3s(tmp_path, behaviour)
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                          env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
                               "GHCR_USER": "someone", "GHCR_TOKEN": token})


needs_bash = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="needs a POSIX bash")


@needs_bash
def test_a_public_image_pulls_without_using_the_token(tmp_path):
    result = run_pull(tmp_path, {"anon": 0})
    assert result.returncode == 0, result.stderr
    assert "without credentials" in result.stdout
    assert (tmp_path / "calls").read_text().splitlines() == [f"crictl pull {IMAGE}"]


@needs_bash
@pytest.mark.parametrize("works, message", [("creds", "with the run's GHCR token"), ("ctr", "with ctr")])
def test_it_falls_back_to_the_token_then_to_ctr(tmp_path, works, message):
    result = run_pull(tmp_path, {works: 0})
    assert result.returncode == 0, result.stderr
    assert message in result.stdout


@needs_bash
def test_when_every_way_fails_it_shows_each_error_without_the_token(tmp_path):
    result = run_pull(tmp_path, {})
    assert result.returncode == 1
    assert f"couldn't pull {IMAGE}" in result.stderr
    for error in ("anonymous pull refused", "denied for someone:***", "ctr: connection reset", "[attempt 3]"):
        assert error in result.stderr
    assert TOKEN not in result.stderr + result.stdout


@needs_bash
def test_with_no_token_it_skips_the_credentialed_pull(tmp_path):
    result = run_pull(tmp_path, {}, token="")
    assert result.returncode == 1
    assert "--creds" not in (tmp_path / "calls").read_text()
