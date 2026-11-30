"""Shared store for the VCL pipeline's records, so every self-hosted controller sees the same reservations.

    from vcl_state import store
    store().write("ledger/123.json", {...}); store().read("staging.json"); store().list("ledger"); store().delete(...)

vcl_ledger.py (reservations jobs hold) and vcl_staging.py (the staging and production servers) keep their records
here. They used to live in ~/.vcl-pipeline/ on the controller, which broke with more than one controller: a deploy
on one host couldn't see or end the staging server another host made, and the cleanup sweep only saw its own host's
leftovers.

Records are JSON files under pipeline-state/vcl/ in the Hugging Face model repo ($MODEL_REPO, the same repo as the
weights, so $HF_TOKEN already has write access). Each write is one commit that touches one file, so two controllers
writing different records never conflict. Set $VCL_LEDGER_DIR to keep the records in a local folder instead (tests,
or a run with no network).
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

REPO = os.environ.get("MODEL_REPO", "zachnorton03/reddit-post-predictor-models")
PREFIX = "pipeline-state/vcl"


class LocalStore:
    def __init__(self, root):
        self.root = Path(root)

    def read(self, name: str) -> dict | None:
        path = self.root / name
        return json.loads(path.read_text()) if path.exists() else None

    def write(self, name: str, entry: dict) -> str:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, indent=2) + "\n")
        return str(path)

    def delete(self, name: str) -> None:
        (self.root / name).unlink(missing_ok=True)

    def list(self, folder: str) -> dict[str, dict]:
        """{name: entry} for the .json files directly in folder."""
        d = self.root / folder
        return {f"{folder}/{p.name}": json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.exists() else {}


def _missing(e: Exception) -> bool:
    """True if Hugging Face said the file or folder doesn't exist (not a network failure)."""
    from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

    return isinstance(e, EntryNotFoundError) and not isinstance(e, LocalEntryNotFoundError)


class HfStore:
    def __init__(self, repo=REPO, prefix=PREFIX, api=None):
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self.repo, self.prefix, self.api = repo, prefix, api

    def _path(self, name: str) -> str:
        return f"{self.prefix}/{name}"

    def read(self, name: str) -> dict | None:
        # A plain request, not hf_hub_download: that falls back to a cached copy when the network fails, and the
        # pipeline must never act on an old record. Only a 404 means "no record"; any other error raises.
        req = urllib.request.Request(f"https://huggingface.co/{self.repo}/resolve/main/{self._path(name)}",
                                     headers={"Authorization": f"Bearer {t}"} if (t := os.environ.get("HF_TOKEN")) else {})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise

    def write(self, name: str, entry: dict) -> str:
        self.api.upload_file(path_or_fileobj=(json.dumps(entry, indent=2) + "\n").encode(), path_in_repo=self._path(name),
                             repo_id=self.repo, commit_message=f"vcl state: write {name}")
        return f"hf://{self.repo}/{self._path(name)}"

    def delete(self, name: str) -> None:
        try:
            self.api.delete_file(self._path(name), self.repo, commit_message=f"vcl state: delete {name}")
        except Exception as e:
            if not _missing(e):
                raise

    def list(self, folder: str) -> dict[str, dict]:
        try:
            files = [f.path for f in self.api.list_repo_tree(self.repo, path_in_repo=self._path(folder))
                     if f.path.endswith(".json")]
        except Exception as e:
            if not _missing(e):
                raise
            return {}
        names = [p[len(self.prefix) + 1:] for p in sorted(files)]
        return {n: e for n in names if (e := self.read(n)) is not None}  # skips one deleted since the listing


def store():
    local = os.environ.get("VCL_LEDGER_DIR")
    return LocalStore(local) if local else HfStore()
