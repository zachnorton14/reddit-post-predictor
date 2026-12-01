"""The shared VCL state store: a local folder for tests, the Hugging Face model repo in the pipeline."""

import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location("vcl_state", Path(__file__).parents[1] / "scripts" / "vcl_state.py")
state = importlib.util.module_from_spec(spec)
spec.loader.exec_module(state)


def test_store_is_local_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("VCL_LEDGER_DIR", str(tmp_path))
    assert isinstance(state.store(), state.LocalStore)


def test_local_store(tmp_path):
    s = state.LocalStore(tmp_path)
    assert s.read("staging.json") is None and s.list("ledger") == {}
    s.write("ledger/1.json", {"request_id": 1})
    s.write("staging.json", {"request_id": 2})
    assert s.list("ledger") == {"ledger/1.json": {"request_id": 1}}
    s.delete("ledger/1.json")
    s.delete("ledger/1.json")
    assert s.list("ledger") == {} and s.read("staging.json") == {"request_id": 2}


class FakeApi:
    """Just enough of HfApi; files maps repo paths to JSON text."""

    def __init__(self):
        self.files = {}

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
        self.files[path_in_repo] = path_or_fileobj.decode()

    def delete_file(self, path_in_repo, repo_id, commit_message):
        from huggingface_hub.utils import EntryNotFoundError

        if self.files.pop(path_in_repo, None) is None:
            raise EntryNotFoundError(path_in_repo)

    def list_repo_tree(self, repo_id, path_in_repo):
        from huggingface_hub.utils import EntryNotFoundError

        hits = [p for p in self.files if p.startswith(path_in_repo + "/")]
        if not hits:
            raise EntryNotFoundError(path_in_repo)
        return [type("F", (), {"path": p}) for p in hits]


@pytest.fixture
def hf(monkeypatch):
    pytest.importorskip("huggingface_hub")
    api = FakeApi()
    s = state.HfStore(repo="o/models", api=api)

    def urlopen(req, timeout):
        path = req.full_url.split("/resolve/main/", 1)[1]
        if path not in api.files:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return __import__("io").BytesIO(api.files[path].encode())

    monkeypatch.setattr(state.urllib.request, "urlopen", urlopen)
    return s, api


def test_hf_store_keeps_records_under_the_prefix(hf):
    s, api = hf
    assert s.read("staging.json") is None and s.list("ledger") == {}
    s.write("ledger/7.json", {"request_id": 7})
    s.write("staging.json", {"request_id": 8})
    assert sorted(api.files) == ["pipeline-state/vcl/ledger/7.json", "pipeline-state/vcl/staging.json"]
    assert s.list("ledger") == {"ledger/7.json": {"request_id": 7}}
    assert json.loads(api.files["pipeline-state/vcl/staging.json"]) == s.read("staging.json") == {"request_id": 8}
    s.delete("ledger/7.json")
    s.delete("ledger/7.json")  # already gone: no error
    assert s.list("ledger") == {}


def test_hf_store_raises_on_errors_other_than_missing(hf, monkeypatch):
    s, _ = hf

    def down(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, None)

    monkeypatch.setattr(state.urllib.request, "urlopen", down)
    with pytest.raises(urllib.error.HTTPError):
        s.read("staging.json")  # never "no staging" when HF is down
