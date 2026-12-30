# Reddit post predictor

Predicts which Reddit text posts will reach the top 10% of engagement in their subreddit and calendar quarter,
and ships the model through a CI/CD pipeline. The pipeline trains on an NCSU VCL GPU, gates each release against
the model already deployed, serves it on a VCL staging instance, and rolls it out to production on Kubernetes (k3s
on VCL) with no downtime.

**In production now:** `model-2`, `tune_minilm-22M-tuned_s42`. This is a MiniLM fine-tuned on r/dadjokes with the
settings an Optuna study chose on validation ([`models/tune_minilm.py`](models/tune_minilm.py), named in
[`candidate.yaml`](candidate.yaml)). It is scored on all 11 subreddits. On test, the release check measured macro
`pr_auc` 0.1499, `top10_hit_rate` 17.3% and `spearman` 0.138. The model it replaced (`model-1`,
`dadjokes_models-22M-minilm_l6`) scored 0.1464, 17.0% and 0.127. The rollout from `model-1` to `model-2` served
568 requests with none failed. Details: the [`model-2` release](https://github.com/zachnorton14/reddit-post-predictor/releases/tag/model-2)
and [`docs/PROJECT_NOTES.md`](docs/PROJECT_NOTES.md).

- **Engagement:** `log1p(max(score, 0)) + log1p(max(num_comments, 0))`. The label is the top 10% within the
  post's subreddit and quarter.
- **Splits by time:** train before 2024, validation 2024, test January 2025 to February 2026.
- **Metrics:** `pr_auc` (average precision), `top10_hit_rate` and `spearman`, macro-averaged over subreddits.

Team: Jonathan Duran-Ortiz, Zach Norton, Cooper Sizemore. Proposals: [`docs/proposals/DevOps Project Proposal.txt`](docs/proposals/DevOps%20Project%20Proposal.txt)
(this DevOps project) and [`docs/proposals/CS422 - Predicting Social Media Post Success Proposal.docx`](docs/proposals/CS422%20-%20Predicting%20Social%20Media%20Post%20Success%20Proposal.docx)
(the original modeling project).

## Where to read next

| You want to | Read |
|---|---|
| Change anything (branch rules, checks, data rules) | [`AGENTS.md`](AGENTS.md) (also for coding agents; `CLAUDE.md` points to it) |
| Understand the workflows, VCL, secrets, storage, staging, rollback | [`docs/pipeline.md`](docs/pipeline.md) |
| Name, change or ship the model | [`.claude/skills/model-release/SKILL.md`](.claude/skills/model-release/SKILL.md) |
| Run a research experiment on the GPU | [`experiments/README.md`](experiments/README.md) |
| Demo the pipeline end to end (experiment → production) | [`docs/demo.md`](docs/demo.md) |
| Roll back staging or production | [`docs/pipeline.md`](docs/pipeline.md) "Rolling back staging" and "Production" |
| Use the VCL client by hand | [`vcl/README.md`](vcl/README.md) |
| See experiment results and decisions (newest first) | [`docs/PROJECT_NOTES.md`](docs/PROJECT_NOTES.md), [`docs/MODEL_LOG.md`](docs/MODEL_LOG.md), [`docs/PROTOTYPES.md`](docs/PROTOTYPES.md) |
| Read the final report | [`docs/final_report.pdf`](docs/final_report.pdf) |
| See the project's progress against the proposal | [`docs/status_report.md`](docs/status_report.md) |

## Quick start

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # full: torch, transformers, notebooks
pip install -r requirements-ci.txt     # lint and tests only (what CI installs)
echo "HF_TOKEN=..." > .env             # ignored by git

ruff check .
pytest -q tests
```

The dataset is [`jbduran/textonly-subreddit-predictors`](https://huggingface.co/datasets/jbduran/textonly-subreddit-predictors)
on Hugging Face. Local copies go in `data/`, which git ignores.

## How a model ships

```
feature branch ──► dev ──► release (staging on VCL) ──► main (production, k3s on VCL)
```

1. **Experiment** on a feature branch: push `experiments/<name>.yaml`. Each run trains on a VCL GPU, is scored on
   validation and is stored on Hugging Face. The results table is posted on the PR.
2. **Choose** on validation: point `candidate.yaml` at the run and merge into `dev`. Nothing trains on merge.
3. **Gate:** a `dev` → `release` PR runs `release-check`. It scores the candidate and the model on staging on the
   same pinned test data, and fails if `pr_auc` or `top10_hit_rate` drops more than 0.01.
4. **Stage:** merging into `release` runs `deploy`. It builds a CPU inference image with the scored weights, serves
   it on a VCL instance, and publishes the GitHub pre-release `rc-<n>`.
5. **Production:** merging `release` into `main` runs `deploy-production`. It rolls the staged image out to a k3s
   cluster on VCL under live traffic and rolls back on its own if anything fails. Only after a rollout with zero
   failed requests does it publish `model-<n>` and promote the model to champion on Hugging Face.

## Workflows (`.github/workflows/`)

Full details, including runners and secrets: [`docs/pipeline.md`](docs/pipeline.md).

| Workflow | Trigger | What it does |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | PR into `dev`; manual | Ruff and pytest (job `lint-test`, required on `dev`) |
| [`data-validation.yml`](.github/workflows/data-validation.yml) | PR into `dev` that changes dataset code; HF dataset webhook (via `webhook_relay/`); manual | checks the dataset's columns, missing values, time splits and leakage (`dataset/validate_dataset.py`) |
| [`experiment.yml`](.github/workflows/experiment.yml) | push to a feature branch that changes `experiments/*.yaml`; manual | trains every listed run on a VCL L40S, scores on validation, stores the runs on HF, posts a table on the PR |
| [`release-check.yml`](.github/workflows/release-check.yml) | PR from `dev` into `release` | scores the `candidate.yaml` model against the latest `rc-<n>` (else the champion) on test; job `trained-candidate` is required on `release` |
| [`deploy.yml`](.github/workflows/deploy.yml) | push to `release` | builds the serve image, deploys it to the VCL staging instance, checks `/health` and `/predict`, publishes `rc-<n>` |
| [`deploy-production.yml`](.github/workflows/deploy-production.yml) | push to `main`; manual = dry run (any branch) | rolls the staged `rc-<n>` image out to k3s on VCL under traffic, then tags `model-<n>` and promotes it on HF. A manual run tests that rollout and the rollback drills on a throwaway instance |
| [`production-provision.yml`](.github/workflows/production-provision.yml) | manual | brings production up with the current champion ahead of a demo; promotes nothing |
| [`rollback-drill.yml`](.github/workflows/rollback-drill.yml) | manual | on live production under traffic: a broken release is rolled back automatically, or the last release is undone |
| [`production-rollout.yml`](.github/workflows/production-rollout.yml) | called by the three above (reusable, not run on its own) | one monitored change to production: reuse or reserve the `cpu-production` instance, run `infra/ansible/production.yml` under traffic from `scripts/probe.py`, record what serves, fail on any failed request |
| [`train-eval.yml`](.github/workflows/train-eval.yml) | manual only | retrains `pipeline/train.py`'s model on a VCL GPU and uploads it to HF |
| [`train-eval-modal.yml`](.github/workflows/train-eval-modal.yml) | manual only | the same on a Modal GPU, a paid fallback for when VCL is unavailable |
| [`vcl-cleanup.yml`](.github/workflows/vcl-cleanup.yml) | every 30 minutes; manual | ends VCL reservations that a crashed job left open |

The GPU jobs run on one self-hosted controller, which reserves VCL instances with the `vcl/` client and sets them
up with Ansible (`infra/ansible/`).

## Repository map

### Pipeline (what the workflows run)

| Path | What it is |
|---|---|
| [`pipeline/data.py`](pipeline/data.py) | the only way pipeline code loads data: labeled splits from a pinned dataset revision |
| [`pipeline/train.py`](pipeline/train.py) | trains the model `train-eval` retrains and saves it with `model.json` |
| [`pipeline/evaluate.py`](pipeline/evaluate.py) | scores any saved model by its `model.json` `type` (`LOADERS`) on every subreddit's test (or validation) split |
| [`pipeline/experiment.py`](pipeline/experiment.py) | runs the runs listed in an experiment config and stores each on HF |
| [`pipeline/serve.py`](pipeline/serve.py) | HTTP inference: `GET /health`, `POST /predict` |
| [`candidate.yaml`](candidate.yaml) | the trained model the next release ships (HF folder, name, type) |
| [`experiments/`](experiments/) | experiment configs (`<name>.yaml`), one per research question; indexed in [`experiments/README.md`](experiments/README.md). `experiments/demo/` holds configs that start nothing until moved up |
| [`docker/train.Dockerfile`](docker/train.Dockerfile) | CUDA training image with the repo code |
| [`docker/serve.Dockerfile`](docker/serve.Dockerfile) | CPU inference image with the model baked in (installs `requirements-serve.txt`) |
| [`infra/ansible/`](infra/ansible/) | playbooks run on VCL instances: `train.yml` (train-eval, and GPU setup for the others), `gate.yml` (release-check), `experiment.yml` (experiment), `staging.yml` (deploy), `production.yml` (k3s install, rollout under traffic, automatic rollback) |
| [`infra/k8s/serve.yaml.j2`](infra/k8s/serve.yaml.j2) | production Kubernetes manifest (namespace `prod`, 3 replicas, zero-downtime rollout settings, NodePort 30080) |
| [`infra/modal/`](infra/modal/) | paid Modal fallbacks: `train.py` for train-eval, `glide.py` for one GLiDE-9B run on an H100 |
| [`vcl/`](vcl/) | Python client and CLI for the NCSU VCL API (`python -m vcl up/down/connect/extend/...`): `client.py` (XML-RPC), `provision.py` (reserve, wait, inventory, end), `config.py` and `environments.yaml` (profiles such as `gpu-train-large`, `cpu-staging`, `cpu-production`), `cli.py`. See [`vcl/README.md`](vcl/README.md) |
| [`webhook_relay/`](webhook_relay/) | Hugging Face Docker Space (`app.py`, FastAPI) that forwards dataset webhooks to GitHub `repository_dispatch` to start data validation |
| [`dataset/validate_dataset.py`](dataset/validate_dataset.py) | dataset checks used by `data-validation.yml` |

### Pipeline helper scripts (`scripts/`)

| Path | What it is |
|---|---|
| [`scripts/hf_models.py`](scripts/hf_models.py) | checks `candidate.yaml`; stores, fetches (at a pinned revision) and promotes models in the HF models repo |
| [`scripts/compare_metrics.py`](scripts/compare_metrics.py) | the release gate: fails if the candidate regresses beyond tolerance |
| [`scripts/release_version.py`](scripts/release_version.py) | picks the next `rc-<n>` / `model-<n>` version from git tags |
| [`scripts/vcl_ledger.py`](scripts/vcl_ledger.py) | records the VCL reservations jobs hold, so `vcl-cleanup` can end leaked ones |
| [`scripts/vcl_staging.py`](scripts/vcl_staging.py) | records which VCL reservation is staging and which is production, so the next deploy can replace or reuse it |
| [`scripts/vcl_state.py`](scripts/vcl_state.py) | shared store for those records (JSON under `pipeline-state/vcl/` in the HF models repo), so both self-hosted controllers see the same state |
| [`scripts/probe.py`](scripts/probe.py) | nonstop `/health` and `/predict` traffic during a production rollout, and the pass/fail traffic report (failed requests, latency, which version answered) |

### Data and research code

| Path | What it is |
|---|---|
| [`dataset/extract_subreddits.py`](dataset/extract_subreddits.py) | builds the dataset: extracts the text-only subreddits from the Arctic Shift archive and pushes them to HF |
| [`dataset/textonly_data.py`](dataset/textonly_data.py) | loads the dataset into DuckDB; labels, edit-marker cutting and other shared definitions |
| [`dataset/reddit_data.py`](dataset/reddit_data.py) | loads the earlier sampled Arctic Shift shards (first EDA and baselines) |
| [`models/textonly_baselines.py`](models/textonly_baselines.py) | baseline models (logistic regression, trees, ...) on the text-only dataset |
| [`models/dadjokes_models.py`](models/dadjokes_models.py), [`legacy/run_dadjokes_models.py`](legacy/run_dadjokes_models.py) | single-subreddit models on r/dadjokes, including the fine-tuned MiniLM that ships |
| [`legacy/run_new_subreddits.py`](legacy/run_new_subreddits.py) | the dadjokes baselines on the four added subreddits |
| [`models/tune_minilm.py`](models/tune_minilm.py) | Optuna study of MiniLM's fine-tuning settings (`study`) and one training run with the chosen settings (`tuned`, the model in production) |
| [`legacy/run_d1_zero_shot.py`](legacy/run_d1_zero_shot.py) | zero-shot scores from Liquid AI's d1 model |
| [`models/d1_models.py`](models/d1_models.py) | fine-tunes Liquid AI's d1-omni-600M on every subreddit (experiment runner and `d1` loader) |
| [`models/glide_models.py`](models/glide_models.py) | LoRA fine-tune of Fastino's GLiDE-9B, the scaling test for d1 (experiment runner and `glide` loader) |
| [`models/prototype_models.py`](models/prototype_models.py), [`models/run_prototypes.py`](models/run_prototypes.py) | neural prototypes (MiniLM, DeBERTa, setup/punchline) with posting-time metadata; validation-only selection |
| [`models/run_pooling.py`](models/run_pooling.py) | input, timing and pooling ladder; the runner the experiment configs use |
| [`legacy/predict_prototypes.py`](legacy/predict_prototypes.py), [`legacy/analyze_prototypes.py`](legacy/analyze_prototypes.py) | score new posts with a saved prototype; diagnostics on frozen predictions |
| [`models/training_recovery.py`](models/training_recovery.py) | checkpoint snapshots for long local runs |
| [`legacy/ceiling_check.py`](legacy/ceiling_check.py), [`legacy/good_post_check.py`](legacy/good_post_check.py), [`legacy/deberta_ensemble.py`](legacy/deberta_ensemble.py) | research analyses written up in `docs/PROJECT_NOTES.md` |
| [`results/text_subreddits.csv`](results/text_subreddits.csv) | the candidate subreddits considered for the text-only dataset |
| `notebooks/` | exploration and plots: [`notebooks/eda.ipynb`](notebooks/eda.ipynb), [`notebooks/baselines.ipynb`](notebooks/baselines.ipynb) (first sample); [`notebooks/textonly_eda.ipynb`](notebooks/textonly_eda.ipynb), [`notebooks/textonly_baselines.ipynb`](notebooks/textonly_baselines.ipynb) (text-only dataset); [`notebooks/results.ipynb`](notebooks/results.ipynb) (report figures) |
| [`results/`](results/) | small result tables and plots, one folder per experiment |

### Tests and config

| Path | What it is |
|---|---|
| [`tests/`](tests/) | pytest suite, one file per module (`test_pipeline.py`, `test_serve.py`, `test_vcl.py`, ...), plus checks of the workflows, the production playbook and the k8s manifest (`test_production_workflows.py`, `test_production_playbook.py`, `test_k8s_manifest.py`). CI has no torch, GPU or network; tests that need torch skip themselves |
| `requirements.txt`, `requirements-ci.txt`, `requirements-serve.txt` | full environment; CI lint and tests; inference image |
| `ruff.toml` | lint rules (line length 130, notebooks excluded) |
| `.gitignore`, `.dockerignore` | keep `data/`, `.env`, `.vcl_state.json` and other local files out of git and the images |
| [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), [`.claude/skills/`](.claude/skills/) | rules for contributors and coding agents; the `model-release` skill |

## Outside the repo

| What | Where |
|---|---|
| Dataset | HF dataset `jbduran/textonly-subreddit-predictors` (pinned by revision in the pipeline) |
| Model weights, experiment runs, `champion.json`, `model-<n>` tags, shared VCL state (`pipeline-state/vcl/`) | HF model repo `zachnorton03/reddit-post-predictor-models` |
| Training and serve images | GHCR: `ghcr.io/zachnorton14/reddit-post-predictor/train` and `/serve` (`serve:sha-<commit>`, `serve:model-<n>`, `serve:production`) |
| Release candidates | GitHub pre-releases `rc-<n>`, each with `release.json` |
| Production releases | GitHub releases `model-<n>`, each with `release.json` and the rollout traffic report |
| GPU, staging and production machines | NCSU VCL, reserved by the two self-hosted controllers; production runs k3s on a `cpu-production` instance |
| Dataset webhook relay | a Hugging Face Docker Space running `webhook_relay/` |
