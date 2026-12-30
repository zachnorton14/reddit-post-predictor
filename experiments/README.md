# Experiment configs

Each `<name>.yaml` here lists research runs for `.github/workflows/experiment.yml`. Pushing a feature branch that
adds or changes one runs it on a VCL L40S, scored on validation only, and posts the results on the PR.

```yaml
runner: run_pooling.py
runs:
  - {model: deberta_large_attn4, seeds: [42]}
```

The file name names the results folder on Hugging Face (`experiments/<name>/<short commit>/`), so use lowercase
letters, digits and `_`. Check a config locally with `python -m pipeline.experiment --check experiments/<name>.yaml`.
Full format, runner contract and timing: `docs/pipeline.md` "Experiments".

To ship a run, put its folder in `candidate.yaml` at the repo root (see `.claude/skills/model-release/SKILL.md`).

## Configs here

Each config's header comment says what it tests. Results are in `docs/PROJECT_NOTES.md` (newest first).

| Config | Runner | Question |
|---|---|---|
| `deberta_ladder.yaml` | `run_pooling.py` | DeBERTa base vs large, with token length, timing embeddings and attention pooling |
| `deberta_large_seeds.yaml` | `run_pooling.py` | does DeBERTa-large keep its one-seed gain; attention vs mean pooling on large |
| `deberta_setup_punchline.yaml` | `run_pooling.py` | does reading title and body separately help DeBERTa (below) |
| `d1_omni_readouts.yaml` | `d1_models.py` | which readout of Liquid AI's d1-omni-600M ranks posts best |
| `glide_9b.yaml`, `glide_9b_clean8k.yaml` | `glide_models.py` | does scaling to GLiDE-9B help; then 4x the training data |
| `minilm_optuna.yaml` | `tune_minilm.py` | Optuna study of MiniLM's fine-tuning settings (below) |
| `minilm_tuned.yaml` | `tune_minilm.py` | one training run with the study's chosen settings: the model in production (`model-2`) |
| `demo/minilm_tuned.yaml` | `tune_minilm.py` | a copy kept for the demo; files in `demo/` start nothing until moved into `experiments/` (`docs/demo.md`) |

## Overnight DeBERTa setup/punchline experiment

`deberta_setup_punchline.yaml` tests whether the setup/punchline representation that helped the earlier MiniLM
blend also helps DeBERTa-v3. At each encoder size (base and large), the joint control reads the title and body
together in up to 256 tokens. The interaction model uses the same encoder twice, with up to 256 tokens each for
the title and body, keeping the end of a long body. Its head reads both vectors, their absolute difference and
their product. This tests the whole representation, including the separate token budgets and larger input to the head.

All four runs use fresh seed 45, four-query attention pooling, timing embeddings, an effective batch of 128 and
three epochs on the same 2019–2023 r/dadjokes posts. Each selects its checkpoint by 2024 validation AP. Read the
large interaction-minus-joint AP difference first, then check top-10% hit rate, Spearman and whether base agrees.
One seed per model makes this a screen for replication. The saved four-model ensemble's 0.2803 validation AP
is a reference for scale. The paired controls are the comparison for this experiment.

Plan for roughly 5–8 hours on one L40S. The previous five large joint runs took 8 h 35 min from start to finish.
The two-pass runtime is an estimate. A push with this new config starts the workflow. The Actions summary and
open PR receive the validation table, and each completed run saves predictions, post IDs and weights under
`experiments/deberta_setup_punchline/<short commit>/` in the models repo.

## MiniLM Optuna study

`minilm_optuna.yaml` tunes the shipped MiniLM's fine-tuning settings with Optuna (`tune_minilm.py`). It searches
over learning rate, batch size, epochs, token length, weight decay and warmup. The study runs up to 20 trials on one
L40S. Trial 0 uses the shipped settings, so the baseline is in the study. Each trial trains `dadjokes_models.finetune`
on r/dadjokes and is scored the way the release gate scores a model: macro `pr_auc` over every subreddit, on 2024
validation. Test is never used. Each trial also reports that score after every epoch. After the first five trials, a
median pruner stops a trial that scores below the median of earlier trials at the same epoch.

The run folder (`experiments/minilm_optuna/<short commit>/study_s42/`) keeps the best trial's weights as a `minilm`
model named `tune_minilm-22M-study_s42`, with `best.json`, `trials.csv` and `study.db`. To ship it, put that folder,
name and `type: minilm` in `candidate.yaml`.

To train the chosen settings again (for a demo of the pipeline), copy `best.json` "params" into `TUNED` in
`tune_minilm.py` and push a config with `runs: [{model: tuned, seeds: [42]}]`. One trial takes about 6–15 minutes on
an L40S, and a pruned one stops after an epoch or two, so plan for about 1.5–3 hours.
