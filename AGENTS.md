# Working in this repo

Read this before you change anything. It applies to people and to coding agents (Claude Code, Codex, Cursor and others).
`CLAUDE.md` points here.

The project predicts which Reddit text posts will reach the top 10% of engagement in their subreddit and quarter.
The model in production today (`model-2`, `tune_minilm-22M-tuned_s42`) is a MiniLM fine-tuned on r/dadjokes with
settings an Optuna study chose (`models/tune_minilm.py`). A CI/CD pipeline trains models on a university GPU (NCSU VCL),
compares each with the deployed model, stages it on VCL and rolls it out to Kubernetes (k3s on VCL).

## Read first, by task

| Task | Read |
|---|---|
| Any change | this file |
| Change or ship the model, `candidate.yaml`, `pipeline/`, or `MODEL_NAME` | `.claude/skills/model-release/SKILL.md` |
| Workflows, VCL, secrets, Hugging Face storage, training image | `docs/pipeline.md` |
| Roll back a bad staging release | `docs/pipeline.md` "Rolling back staging" |
| Run research experiments on the GPU | `docs/pipeline.md` "Experiments", `pipeline/experiment.py` |
| Demo the pipeline end to end (tuned MiniLM) | `docs/demo.md` |
| Experiments, results, past decisions | `docs/PROJECT_NOTES.md` (newest first), `docs/MODEL_LOG.md` |
| Dataset checks and leakage rules | `dataset/validate_dataset.py`, `dataset/textonly_data.py` |

## Where code goes

| Folder | What belongs there |
|---|---|
| `models/` | model code and experiment runners. Run them as `python -m models.<name>` from the repo root |
| `dataset/` | extracting, loading and validating the dataset (`python -m dataset.<name>`) |
| `pipeline/`, `scripts/`, `infra/`, `docker/`, `vcl/` | what the workflows run |
| `legacy/` | finished one-off research scripts. No workflow uses them; don't import them from other folders |
| `notebooks/`, `docs/`, `results/` | exploration; notes, reports and proposals; small result tables |

Keep `.py` files out of the repo root: the images and the workflows' image cache keys cover only these folders.

## Setup

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # full: torch, transformers, notebooks
pip install -r requirements-ci.txt     # lint and tests only (what CI installs, no torch)
```

- Put `HF_TOKEN` in `.env`. It is ignored by git. Never commit a token, key or `.vcl_state.json`.
- The dataset is `jbduran/textonly-subreddit-predictors` on Hugging Face. Local copies go in `data/` (ignored).
  `textonly_data.SOURCES` reads it from `"local"` or `"hf"`.

## Branches and pull requests

Flow: feature branch → `dev` → `release` (staging on VCL) → `main` (production, Kubernetes on VCL). `dev` is the default
branch.

- Branch from `origin/dev`. Name it `<your name>/<topic>`, for example `owen/deberta-pipeline`.
- Open the PR into `dev`. Never push directly to `dev` or `release`.
- Required on `dev`: `lint-test`. Required on `release`: `trained-candidate` (the `release-check` job).
- Keep one topic per PR. Put research code and pipeline changes in separate PRs when you can.
- In the PR body, say what changed, how you tested it, and give any metric with its split.
- Before you open the PR, merge `origin/dev` into your branch and run the checks below.

## Checks to run before every push

```sh
ruff check .            # config in ruff.toml: line length 130, notebooks excluded
pytest -q tests         # with requirements-ci.txt installed, as CI does
```

- CI has **no torch, no transformers, no network and no GPU**.
- Import `torch` and `transformers` inside functions. If a test file needs them, start it with
  `pytest.importorskip("torch")` so CI skips it instead of failing.
- Use small synthetic data in tests, like `tests/test_pipeline.py` and `tests/test_tree_models.py`.
- Add a test for each new script or contract that a workflow calls.

## What a merge into `dev` does

Nothing on the GPU. A model is trained once, in an experiment, and only scored after that:

1. **Experiment** (feature branch): push `experiments/<name>.yaml`. Each run is trained on a VCL GPU, scored on
   validation and stored on Hugging Face. The PR gets a table (see "GPUs and compute").
2. **Choose** on validation: set `candidate.yaml` to the run's folder (`path`), `name` and `type`. Merge into `dev`.
3. **Release** (`dev` → `release` PR): `release-check` scores those saved weights and the model on staging (the
   latest `rc-<n>`, else the production champion) with `pipeline/evaluate.py` on the same pinned test data. It
   fails if `pr_auc` or `top10_hit_rate` drops more than 0.01 below that baseline's. It runs again on every push to `dev` while that PR is open, about 15–30 minutes each.
   If `candidate.yaml` still names the staged model, the check scores nothing and passes in a minute or two.
4. **Staging** (merge into `release`): serves exactly the revision that was scored on a VCL CPU instance and
   publishes the pre-release `rc-<n>`. It doesn't make the model the champion.
5. **Production** (merge `release` into `main`): `deploy-production` rolls the staged image out to k3s on a VCL
   instance under nonstop traffic, rolls back on its own if it fails, and only after zero failed requests publishes
   `model-<n>` and promotes it as the champion. `production-provision` (demo prep) and `rollback-drill` are manual.
   Running either changes production, so ask the repo owner first.

`train-eval` (retrain `pipeline/train.py`'s model) is manual only. Use it to retrain that model, for example on new
data.

## Changing the model

Follow `.claude/skills/model-release/SKILL.md`. In short:
1. Add the model to an experiment runner (for example `models/run_pooling.py`, saving with `prototype_models.train`) and
   train it with an experiment config. Keep the existing defaults so other scripts keep working.
2. Name it: `<source .py name>-<param count>[-<detail>...]`, lowercase, no dates. Example:
   `run_pooling-435M-deberta_large_attn4`.
3. Its `type` must have a loader in `pipeline/evaluate.py`'s `LOADERS` (`prototype` for runs saved by
   `prototype_models.train`). **Never remove the loader for the deployed type**, because the release check also
   scores the champion.
4. Set `candidate.yaml`, merge into `dev`, and open the `dev` → `release` PR.

The commands and file contracts are in `docs/pipeline.md` under "Contracts the workflows rely on". Don't change
them without updating the workflows, the Ansible playbooks and that doc in the same PR.

## Data and evaluation rules

These rules keep the results honest. Break them and the numbers mean nothing.

- **Splits are by time:** train before 2024, validation 2024, test January 2025 to February 2026. Never shuffle
  across them.
- **Pick settings, checkpoints, blend weights and features on validation only.** The test split is for the final
  report and the pipeline gate. If you looked at test while choosing, say so.
- **Label:** top 10% of engagement within the subreddit and calendar quarter, where engagement is
  `log1p(max(score, 0)) + log1p(max(num_comments, 0))`.
- **Metrics:** `pr_auc` is average precision on that label. Some notes call it "AP" or "test AP".
  `top10_hit_rate` is the share of real top-10% posts among the 10% the model ranks highest (notes call it
  "top-10% success" or "precision top-10"). Also report `spearman` when you can.
- **Evaluate on every subreddit.** `pipeline/evaluate.py` scores validation or test posts of every subreddit in the
  dataset (up to 40,000 each). The headline `pr_auc`, `top10_hit_rate` and `spearman` are macro averages (each
  subreddit with 1,000+ posts counts once), and the gate uses them. Report the per-subreddit numbers too
  (`by_subreddit`). A dadjokes-only number is not comparable with these.
- **Use only what is known at posting time.** These fields leak the outcome: edits (cut bodies at EDIT markers),
  removal or moderator flairs, link flair (moderators change it later) and megathreads. Never add a feature computed
  from posts after the target post.
- **Compare like with like.** Before you call a model better, check that it used the same subreddit, splits,
  training years and test set. Say how many random seeds it used. A gain of about 0.01 can be seed noise.
- **Pin the data.** Pipeline code loads data only through `pipeline/data.py` (`load_pinned` for training,
  `load_eval` for scoring) from a pinned dataset revision. `load_eval` caches its result under a key of the revision
  and the labeling code, so a cache can never serve other data.

## GPUs and compute

- **VCL (default, free):** CI reserves an L40S (48 GB). If no L40S is free within 15 minutes, it uses an
  RTX 2080 Ti (11 GB). Runs queue one at a time (concurrency group `vcl-gpu`).
  - A training job times out after 240 minutes.
  - An L40S trains the current MiniLM in about 6 minutes; a 2080 Ti takes about 15.
- **Experiments:** list runs in `experiments/<name>.yaml` on a feature branch and push. Results come back as a
  table on your PR (validation only). Measure a new model with one seed first. One push uses one reservation of up
  to 10 hours, so don't push configs over and over. Details: `docs/pipeline.md` "Experiments".
- **Modal (fallback, costs money):** `train-eval-modal.yml`, manual only. Use it only when VCL is down or the model
  needs more than VCL offers. Ask the repo owner first.
- **Local:** fine for small subsets. `dadjokes_models.device()` picks CUDA, then Apple MPS, then CPU.
- **Long local runs:** save checkpoints so a crash or sleep doesn't lose the run.

## Recording results

- Add a dated section at the top of `docs/PROJECT_NOTES.md` for each finished experiment. Give the model, data, splits,
  seeds, and validation and test metrics, and say what the result means.
- Put generated tables and plots in `results/<experiment>/`. Keep them small; put large files in `data/`, which
  is ignored.
- Never edit an old result to match a new run. Add the new one.

## Code style

- Python 3.12. Ruff with the rules in `ruff.toml`.
- Keep a module docstring with a one-line summary and the command to run it.
- Prefer small changes to existing modules over new parallel copies. Keep functions' default behavior when other
  scripts call them.
- Notebooks are for exploring and plotting. Code that the pipeline or other scripts need goes in `.py` modules.

## Things agents must not do without asking the repo owner

- Push to `dev`, `release` or `main`, merge a PR, or change branch protection.
- Delete or rewrite someone else's branch. To update it, branch from it and open a new PR.
- Change secrets, GitHub environments or workflow triggers.
- Start paid compute (Modal), or start many VCL runs in a row (including pushing many experiment configs).
- Promote a model on Hugging Face (`scripts/hf_models.py promote`), or delete anything in the HF repos.
