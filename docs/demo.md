# Pipeline demo: from a tuned model to production

This runbook takes the MiniLM settings that the Optuna study chose (`tune_minilm.py` `TUNED`, trial 10 in
`results/minilm_optuna/best.json`) through every pipeline stage: train on a VCL GPU, choose on validation, gate on
test, stage on VCL and roll out to production. Each step says what to push or merge, which workflow starts, and
about how long it takes. Workflow details are in `docs/pipeline.md`.

**This demo has run once, on 2026-12-01:** experiment on PR #60 (commit `3cea51f`), release check and staging as
`rc-4` (PR #61), production as `model-2` (PR #62, 568 requests during the rollout, none failed). `tune_minilm-22M-tuned_s42`
is now the champion, and `experiments/minilm_tuned.yaml` is already on `dev`. To run it again, see step 1.

## Before the demo

- You need write access to the repo, `gh` signed in, and a clone with `origin/dev` up to date.
- Branch from `origin/dev`. The runner, `TUNED` and the demo config are all on `dev`.
- Check the open release PRs first. Only one `dev` → `release` PR can be open at a time. If one is open (for
  example "Release ... as rc-2"), the demo's step 3 uses that PR: it updates when `dev` changes. Agree with its
  author before you merge into `dev`.
- Two self-hosted controllers take jobs, so a demo experiment doesn't block a staging deploy. VCL has only 2 L40S
  GPUs, so an L40S may not be free right away. The experiment then waits up to 15 minutes.
- One push of a config uses one GPU reservation. Push it once.

## 1. Train the tuned model (experiment)

```sh
git switch -c <you>/demo-tuned origin/dev
git mv experiments/demo/minilm_tuned.yaml experiments/minilm_tuned_demo.yaml   # minilm_tuned.yaml is taken
git commit -m "Train the tuned MiniLM" && git push -u origin HEAD
gh pr create --base dev --fill
```

The config's file name becomes its Hugging Face folder, so a re-run lands in `experiments/minilm_tuned_demo/...`.
Use that folder in step 2.

- `experiment.yml` starts on the push. It reserves an L40S, trains MiniLM once with `TUNED` (seed 42, about
  8 minutes) and scores it on 2024 validation over all subreddits.
- The first run on a branch can also rebuild the training image, which adds time.
- When it ends, the PR gets a results table: the run's validation `pr_auc`, `top10_hit_rate` and `spearman`, next to
  the deployed champion's row. The old shipped settings scored 0.1424 macro AP and 16.1% top-10 hit rate on
  validation (`docs/MODEL_LOG.md`); expect about 0.15 for the tuned run.
- The weights are stored on Hugging Face at `experiments/minilm_tuned_demo/<short commit>/tuned_s42/`. The table links
  that folder.

What to show: the push starting the workflow, the VCL reservation in the log, and the table on the PR.

## 2. Choose it (candidate.yaml)

On the same branch, point `candidate.yaml` at the run. Use the folder from the PR table:

```yaml
path: experiments/minilm_tuned_demo/<short commit>/tuned_s42
name: tune_minilm-22M-tuned_s42
type: minilm
```

Push it. `lint-test` must pass. Merge the PR into `dev`. Nothing runs on a GPU here: the model is trained once and
only scored after that.

## 3. Gate it on test (release check)

Open (or reuse) the `dev` → `release` PR. `release-check.yml` (job `trained-candidate`, required on `release`)
scores the candidate's saved weights and the staged model (`rc-<n>`) on the same pinned test data. It fails if
`pr_auc` or `top10_hit_rate` drops more than 0.01 below the baseline. This takes about 15–30 minutes.

What to show: the PR check and its job summary: the candidate, the baseline and the metric comparison. The summary also warns
about any single subreddit whose `pr_auc` drops.

## 4. Stage it (merge into release)

Merge the `dev` → `release` PR. `deploy.yml` builds the CPU serve image from the exact weights that were scored,
starts it on a new VCL `cpu-staging` instance, checks `/health` and `/predict`, ends the previous staging instance
and publishes the pre-release `rc-<n>`. This takes about 15–20 minutes.

What to show: the job summary and a request to staging through the tunnel command it prints (`docs/pipeline.md`
"Staging", "Reaching it").

## 5. Ship it (merge into main)

Open and merge the `release` → `main` PR. `deploy-production.yml` rolls the `rc-<n>` image out to k3s on the
production instance under live traffic, rolls back on its own if a check fails, and then promotes the model on
Hugging Face (`model-<n>`). See `docs/pipeline.md` "Production".

What to show: the rollout report (requests, failures, latency) and `/health` reporting the new version.

## If there's no time to train live

Skip step 1 and ship the study's best trial, which is already on Hugging Face. Set `candidate.yaml` to:

```yaml
path: experiments/minilm_optuna/4b98eac/study_s42
name: tune_minilm-22M-study_s42
type: minilm
```

Then continue from step 2. These are the same settings before rounding, trained in the study run.

## Honest numbers

- The settings were picked on validation only. Test is used only by the release check in step 3.
- The gain over the shipped settings (+0.009 macro val AP) is one seed and the best of 12 trials, so it may be
  smaller on test. The gate passes if the model doesn't drop more than 0.01. It doesn't need to win.
- On the 2026-12-01 run, test came out at 0.1499 macro `pr_auc` and 17.3% `top10_hit_rate` against `model-1`'s
  0.1464 and 17.0%: a gain of +0.0035 AP, within seed noise.
- A re-run trains the same settings again with seed 42, so it should score close to `model-2`. The gate compares the
  re-run against `model-2`, and it passes as long as the re-run doesn't drop more than 0.01.
