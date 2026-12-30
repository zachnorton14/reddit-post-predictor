"""tune_minilm.py without torch: the study keeps the best trial, best.json names it, and tuned runs check settings."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("optuna")
from models import tune_minilm as tm  # noqa: E402


def fakes(score_of):
    """train/score/save stand-ins: the 'model' is its settings and scores score_of(model) after every epoch;
    save() records which one is on disk."""
    saved = []

    def train_fn(data, params, on_epoch=None):
        for epoch in range(params["epochs"]):
            if on_epoch:
                on_epoch(epoch, lambda texts: params)
        return dict(params)

    return dict(train_fn=train_fn,
                score_fn=lambda model, val: {"val_pr_auc": score_of(model), "val_top10_hit_rate": 0.2},
                epoch_score_fn=lambda predict, val: score_of(predict(None)),
                save_fn=lambda model, out, name: saved.append((model, name))), saved


def test_study_starts_with_shipped_settings_and_keeps_the_best(tmp_path):
    kw, saved = fakes(lambda m: m["lr"])  # a higher learning rate scores higher
    best = tm.run_study(SimpleNamespace(), None, tmp_path, 42, trials=4, timeout_min=5, **kw)
    first = json.loads((tmp_path / "best.json").read_text())
    assert first == best
    assert best["trials"] + best["pruned"] == 4 and best["name"] == "tune_minilm-22M-study_s42"
    assert best["shipped_settings_val_pr_auc"] == tm.SHIPPED["lr"]
    assert saved[0][0] == tm.SHIPPED                      # trial 0 is the shipped settings and is saved first
    assert saved[-1][0] == best["params"]                 # the folder holds the best trial
    assert best["val_pr_auc"] == max(m["lr"] for m, _ in saved)
    assert (tmp_path / "trials.csv").exists()


def test_study_resumes_and_fixed_settings_win(tmp_path):
    kw, _ = fakes(lambda m: -abs(m["lr"] - 1e-4))
    tm.run_study(SimpleNamespace(), None, tmp_path, 1, trials=2, timeout_min=5, fixed={"epochs": 2}, **kw)
    best = tm.run_study(SimpleNamespace(), None, tmp_path, 1, trials=3, timeout_min=5, fixed={"epochs": 2}, **kw)
    assert best["trials"] + best["pruned"] == 3            # one more trial, not three
    assert best["params"]["epochs"] == 2


def test_weak_trials_are_pruned_after_the_first_five(tmp_path):
    kw, saved = fakes(lambda m: m["lr"])
    best = tm.run_study(SimpleNamespace(), None, tmp_path, 3, trials=15, timeout_min=5, **kw)
    assert best["trials"] + best["pruned"] == 15 and best["pruned"] > 0
    import optuna

    study = optuna.load_study(study_name="tune_minilm", storage=f"sqlite:///{tmp_path / 'study.db'}")
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    assert min(t.number for t in pruned) >= tm.PRUNE_AFTER_TRIALS
    assert all(m != t.params for t in pruned for m, _ in saved)  # a pruned trial is never saved


def test_tuned_checks_settings(tmp_path):
    kw, saved = fakes(lambda m: 0.3)
    kw.pop("epoch_score_fn")
    with pytest.raises(ValueError):
        tm.run_tuned(SimpleNamespace(), None, tmp_path, 42, {"lr": 1e-4}, **kw)
    result = tm.run_tuned(SimpleNamespace(), None, tmp_path, 42, dict(tm.SHIPPED), **kw)
    assert result["name"] == "tune_minilm-22M-tuned_s42" and saved == [(tm.SHIPPED, result["name"])]
    assert json.loads((tmp_path / "best.json").read_text())["val_pr_auc"] == 0.3


def test_names_fit_candidate_yaml():
    from scripts.hf_models import NAME

    assert all(NAME.match(tm.model_name(m, 42)) for m in tm.MODELS)


def test_config_checks():
    from pipeline import experiment as ex

    cfg = ex.load_config(tm.ROOT / "experiments/minilm_optuna.yaml")
    assert (cfg["runner"], cfg["type"], ex.plan(cfg)) == ("tune_minilm.py", "minilm", [("study", 42)])
