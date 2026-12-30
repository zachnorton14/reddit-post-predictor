"""Train one GLiDE-9B run (glide_models.py) on a Modal H100. Paid: use when VCL is too slow for the deadline.

Runs land in the Modal volume `glide-runs` (weights, best.json with the validation scores). Needs HF_TOKEN:

    modal run --detach infra/modal/glide.py --model glide_score10 --train-per-sub 5000 --val-per-sub 3000
    modal volume get glide-runs runs/glide_score10_s42 data/glide/runs/
"""

import os
import subprocess
from pathlib import Path

import modal

REPO = "/repo"
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REPO)  # in the container this file sits at /root
DATASET = "jbduran/textonly-subreddit-predictors"
REVISION = "0d0f857fb0811889ec29bd3dcaae738774165065"  # the revision d1_omni_readouts was scored on

image = modal.Image.from_dockerfile(ROOT / "docker" / "train.Dockerfile", context_dir=ROOT).add_local_dir(
    ROOT, REPO, ignore=[".git", ".venv", "data", "results", "artifacts", "**/__pycache__", "**/*.ipynb", "**/*.docx", "**/*.pdf"]
)
app = modal.App("reddit-post-predictor-glide")
runs = modal.Volume.from_name("glide-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("glide-hf-cache", create_if_missing=True)


@app.function(image=image, gpu="H100", timeout=10 * 60 * 60, volumes={"/runs": runs, "/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])])
def train(model: str, seed: int, train_per_sub: int, val_per_sub: int, epochs: int, clean_train: bool = False,
          tag: str = "", allow_slow: bool = False):
    out = f"/runs/{tag}" if tag else "/runs"  # separate folders for runs of the same model and seed
    try:
        subprocess.run(["python", "-m", "models.glide_models", "--models", model, "--seeds", str(seed), "--output", f"{out}/runs",
                        "--results", f"{out}/results/{model}_s{seed}", "--dataset", DATASET, "--revision", REVISION,
                        "--max-train", str(train_per_sub), "--max-val", str(val_per_sub), "--epochs", str(epochs),
                        *(["--clean-train"] if clean_train else [])],
                       cwd=REPO, check=True, env={**os.environ, "EVAL_CACHE": "/runs/eval_cache",
                                                  **({"GLIDE_ALLOW_SLOW": "1"} if allow_slow else {})})
    finally:
        runs.commit()
        hf_cache.commit()


@app.local_entrypoint()
def main(model: str = "glide_score10", seed: int = 42, train_per_sub: int = 5000, val_per_sub: int = 3000, epochs: int = 1,
         clean_train: bool = False, tag: str = "",
         allow_slow: bool = False):
    train.remote(model, seed, train_per_sub, val_per_sub, epochs, clean_train, tag, allow_slow)
    print(f"done: modal volume get glide-runs runs/{model}_s{seed} data/glide/runs/")


@app.function(image=image, gpu="H100", timeout=3 * 60 * 60, volumes={"/runs": runs, "/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_local_environ(["HF_TOKEN"])])
def score(run: str) -> dict:
    """A saved run on all of r/dadjokes 2024 validation (the set every dadjokes number uses) and on the
    3,000-per-subreddit validation sample (per-subreddit breakdown). Writes /runs/<run>/val_scores.json."""
    import json
    import sys

    import pandas as pd

    os.environ["EVAL_CACHE"] = "/runs/eval_cache"
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    sys.modules.pop("glide", None)  # this file is /root/glide.py; GLiDE's own `glide` package must win the import
    from models import glide_models
    from pipeline.data import load_eval
    from pipeline.evaluate import metrics

    full = load_eval(DATASET, REVISION, body_chars=None, validation_only=True).val
    sample = load_eval(DATASET, REVISION, body_chars=None, per_sub=3000, validation_only=True).val
    dad = full[full.subreddit == "dadjokes"]
    frame = pd.concat([dad, sample[~sample.id.isin(dad.id)]], ignore_index=True)
    p = pd.Series(glide_models.predict(f"/runs/{run}", frame), index=frame.id.to_numpy())
    out = {"dadjokes_full": metrics(dad, p[dad.id].to_numpy(), "val"),
           "sample_3000": metrics(sample, p[sample.id].to_numpy(), "val")}
    for v in out.values():
        v.pop("rows", None)
    Path(f"/runs/{run}/val_scores.json").write_text(json.dumps(out, indent=2))
    runs.commit()
    return out


@app.local_entrypoint()
def rescore(run: str = "runs/glide_score10_s42"):
    import json

    out = score.remote(run)
    print(json.dumps({k: {m: v[m] for m in ("pr_auc", "top10_hit_rate", "spearman")} for k, v in out.items()}, indent=2))
    for sub, m in out["sample_3000"]["by_subreddit"].items():
        print(f"{sub:24s} {m['pr_auc']:.4f} {m['top10_hit_rate']:.4f} {m['spearman']:.4f}")
