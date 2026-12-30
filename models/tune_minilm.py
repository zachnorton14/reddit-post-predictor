"""Tune the shipped MiniLM's fine-tuning settings with an Optuna study, chosen on 2024 validation only.

    python -m models.tune_minilm --models study --seeds 42 --dataset <hf dataset repo> --revision <sha> --output <dir>
    python -m models.tune_minilm --models tuned --seeds 42 --dataset <hf dataset repo> --revision <sha> --output <dir>
    python -m models.tune_minilm --models study --dataset <repo> --revision <sha> --trials 2 --max-train 2000 --per-sub 2000

The experiment workflow calls it once per run, like any runner (see pipeline/experiment.py):
    python -m models.tune_minilm --models <model> --seeds <seed> --output /out/runs --results /out/results --resume
        --dataset <hf dataset repo> --revision <sha> [--epochs N]

Models:
  study  Fine-tunes MiniLM (dadjokes_models.finetune, the shipped `minilm` type) once per trial, up to --trials times
         or --timeout-min minutes. The first trial uses the shipped settings, so the study includes the baseline. Each
         trial is scored like the release gate scores a model: macro pr_auc over every subreddit, on 2024 validation.
         That score is also reported after every epoch. After the first five trials, a trial whose score is below the
         median of earlier trials at the same epoch is pruned (stopped early). The run folder keeps the best trial's
         weights, trials.csv, study.db and best.json.
  tuned  Trains once with the settings in TUNED. After a study, copy its best.json "params" into TUNED. Then the
         demo can push one config that trains the chosen model through the pipeline.

Each run is saved as a `minilm` model (model.pt, tokenizer, model.json) named tune_minilm-22M-<model>_s<seed>, so
candidate.yaml can name it directly. Test is never loaded or scored here.
"""

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODELS = ("study", "tuned")
# The shipped settings (dadjokes_models.finetune defaults). The study tries these first.
SHIPPED = {"lr": 5e-5, "batch_size": 128, "epochs": 3, "max_len": 96, "weight_decay": 0.01, "warmup": 0.06}
# The chosen settings, trained with `--models tuned`: the study's best trial (results/minilm_optuna/best.json, trial 10,
# 0.1517 macro val AP against 0.1424 for SHIPPED; one seed, picked on validation only). Rounded; to try others, copy a
# study's best.json "params" here.
TUNED: dict | None = {"lr": 4.3e-5, "batch_size": 32, "epochs": 2, "max_len": 128, "weight_decay": 0.001, "warmup": 0.15}


def model_name(model, seed) -> str:
    """The name in model.json and candidate.yaml (format: .claude/skills/model-release/SKILL.md)."""
    return f"tune_minilm-22M-{model}_s{seed}"


def suggest(trial) -> dict:
    """One trial's fine-tuning settings."""
    return {
        "lr": trial.suggest_float("lr", 1e-5, 2e-4, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "epochs": trial.suggest_int("epochs", 2, 5),
        "max_len": trial.suggest_categorical("max_len", [64, 96, 128, 160]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 0.1, log=True),
        "warmup": trial.suggest_float("warmup", 0.0, 0.2),
    }


def check_params(params) -> dict:
    """Raise if `params` doesn't have exactly the settings the study tunes."""
    if not isinstance(params, dict) or set(params) != set(SHIPPED):
        raise ValueError(f"settings must have exactly {sorted(SHIPPED)}; got {params!r}")
    return params


def save(model, out: Path, name: str):
    """Write a finetune() model as a `minilm` model folder that pipeline/evaluate.py and pipeline/serve.py load."""
    import torch

    out.mkdir(parents=True, exist_ok=True)
    torch.save(model["net"].state_dict(), out / "model.pt")
    model["tok"].save_pretrained(out)
    meta = {"name": name, "type": "minilm", "params": sum(p.numel() for p in model["net"].parameters()),
            "base_model": BASE_MODEL, "max_len": model["max_len"], "mu": model["mu"], "sd": model["sd"]}
    (out / "model.json").write_text(json.dumps(meta, indent=2))


# The median pruner waits for this many finished trials before it prunes, so the median has something to stand on.
PRUNE_AFTER_TRIALS = 5


def val_scores(model, val) -> dict:
    """Macro pr_auc, top10_hit_rate and spearman over every subreddit's 2024 validation, as pipeline.evaluate does."""
    from models import dadjokes_models as dm
    from pipeline.evaluate import metrics

    p = dm.predict_net(model["net"], model["tok"], dm.text_of(val), model["max_len"], model["mu"], model["sd"])
    m = metrics(val, p, split="val")
    return {"val_pr_auc": m["pr_auc"], "val_top10_hit_rate": m["top10_hit_rate"], "val_spearman": m["spearman"],
            "val_dadjokes_pr_auc": m["by_subreddit"].get("dadjokes", {}).get("pr_auc")}


def epoch_score(predict, val) -> float:
    """Macro validation pr_auc of the weights after an epoch; `predict` maps texts to predictions."""
    from models import dadjokes_models as dm
    from pipeline.evaluate import metrics

    return metrics(val, predict(dm.text_of(val)), split="val")["pr_auc"]


def train(data, params, on_epoch=None) -> dict:
    """Fine-tune MiniLM on dadjokes with `params`; returns what save() and val_scores() need."""
    from models import dadjokes_models as dm

    return dm.finetune(data, model_name=BASE_MODEL, return_model=True, on_epoch=on_epoch, **params)["model"]


def run_study(data, val, out: Path, seed: int, trials: int, timeout_min: float, *, fixed=None, train_fn=train,
              score_fn=val_scores, epoch_score_fn=epoch_score, save_fn=save, name="study") -> dict:
    """Run (or resume) the study in out/study.db. Keeps the best trial's weights in `out`. Returns best.json.

    `fixed` holds settings that override the suggested ones (the config's `epochs`). Trials report their validation
    score after each epoch, and the median pruner stops the weak ones.
    """
    import optuna

    out.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name="tune_minilm", storage=f"sqlite:///{out / 'study.db'}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed), load_if_exists=True,
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=PRUNE_AFTER_TRIALS))
    state = optuna.trial.TrialState
    if not study.trials:
        study.enqueue_trial(SHIPPED)

    def objective(trial):
        params = {**suggest(trial), **(fixed or {})}
        trial.set_user_attr("settings", params)
        t0 = time.time()

        def on_epoch(epoch, predict):
            score = epoch_score_fn(predict, val)
            trial.report(score, epoch)
            print(f"trial {trial.number} epoch {epoch + 1}: val AP {score:.4f}", flush=True)
            if trial.should_prune():
                trial.set_user_attr("minutes", (time.time() - t0) / 60)
                raise optuna.TrialPruned()

        model = train_fn(data, params, on_epoch)
        scores = score_fn(model, val)
        for k, v in scores.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("minutes", (time.time() - t0) / 60)
        done = [t for t in study.trials if t.state == state.COMPLETE]
        if not done or scores["val_pr_auc"] > max(t.value for t in done):
            save_fn(model, out, model_name(name, seed))  # the folder always holds the best trial so far
        print(f"trial {trial.number}: val AP {scores['val_pr_auc']:.4f} {params}", flush=True)
        return scores["val_pr_auc"]

    finished = sum(t.state in (state.COMPLETE, state.PRUNED) for t in study.trials)
    if finished < trials:
        study.optimize(objective, n_trials=trials - finished, timeout=timeout_min * 60, gc_after_trial=True,
                       catch=(RuntimeError,))  # a failed trial (out of memory, say) doesn't end the study
    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    best = study.best_trial
    attrs = {k: v for k, v in best.user_attrs.items() if k != "settings"}
    result = {"name": model_name(name, seed), "trial": best.number, "params": best.user_attrs["settings"], **attrs,
              "trials": sum(t.state == state.COMPLETE for t in study.trials),
              "pruned": sum(t.state == state.PRUNED for t in study.trials),
              "shipped_settings_val_pr_auc": study.trials[0].value}
    (out / "best.json").write_text(json.dumps(result, indent=2))
    return result


def run_tuned(data, val, out: Path, seed: int, params, *, train_fn=train, score_fn=val_scores, save_fn=save) -> dict:
    """Train once with `params` and write best.json."""
    params = check_params(params)
    t0 = time.time()
    model = train_fn(data, params)
    result = {"name": model_name("tuned", seed), "params": params, **score_fn(model, val),
              "minutes": (time.time() - t0) / 60}
    save_fn(model, out, result["name"])
    (out / "best.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, choices=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--output", type=Path, default=ROOT / "data/tune_minilm")
    parser.add_argument("--results", type=Path, default=ROOT / "results/tune_minilm")
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo")
    parser.add_argument("--revision", required=True, help="dataset commit")
    parser.add_argument("--resume", action="store_true", help="continue a study in the output folder")
    parser.add_argument("--epochs", type=int, help="fix the epochs instead of tuning them")
    parser.add_argument("--trials", type=int, default=20, help="study trials (default 20)")
    parser.add_argument("--timeout-min", type=float, default=420, help="stop starting trials after this (default 420)")
    parser.add_argument("--max-train", type=int, help="local subset runs only")
    parser.add_argument("--per-sub", type=int, help="validation posts per subreddit (default all, as the gate)")
    args = parser.parse_args(argv)

    from pipeline.data import EVAL_PER_SUB, load_eval, load_pinned

    data = load_pinned(args.dataset, args.revision, validation_only=True)  # dadjokes train and val; no test
    if args.max_train and args.max_train < len(data.train):
        data.train = data.train.sample(args.max_train, random_state=42).sort_values("created_at").reset_index(drop=True)
    val = load_eval(args.dataset, args.revision, per_sub=args.per_sub or EVAL_PER_SUB, validation_only=True).val
    print(f"train {len(data.train):,} dadjokes posts, validation {len(val):,} posts over "
          f"{val.subreddit.nunique()} subreddits", flush=True)

    fixed = {"epochs": args.epochs} if args.epochs else {}  # the workflow passes the config's `epochs`
    rows = []
    for model in args.models:
        for seed in args.seeds:
            data.cfg = replace(data.cfg, seed=seed)
            out = args.output / f"{model}_s{seed}"
            if out.exists() and not args.resume:
                shutil.rmtree(out)
            if model == "study":
                result = run_study(data, val, out, seed, args.trials, args.timeout_min, fixed=fixed)
            else:
                if TUNED is None:
                    raise SystemExit("TUNED is empty: copy a study's best.json \"params\" into tune_minilm.py first")
                result = run_tuned(data, val, out, seed, {**TUNED, **fixed})
            rows.append({"model": model, "seed": seed, **result})
            print(json.dumps(result, indent=2), flush=True)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "tune_minilm.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
