"""Reproduce the dadjokes model comparison in docs/PROJECT_NOTES.md. Caches and predictions go to data/models/.

    python legacy/run_dadjokes_models.py            # all models (fine-tuning takes ~25 min on an M3 Max)
    python legacy/run_dadjokes_models.py --no-finetune
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root

from models import dadjokes_models as dm  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-finetune", action="store_true")
    args = parser.parse_args()

    cfg = dm.Config()
    data = dm.load(cfg)
    X = dm.Features(data)
    res = dm.Results(data)

    res.add("ridge (tf-idf + meta)", *dm.fit_ridge(data, X.sparse(["meta", "tfidf"])))
    res.add("hgb (meta only)", *dm.fit_hgb(data)[:3])
    text = dm.oof_ridge(data, X.sparse(["tfidf"]), alpha=3)
    res.add("ridge (tf-idf only)", text["val"], text["test"])
    res.add("hgb (meta + tf-idf ridge, stacked)", *dm.fit_hgb(data, {"text_tfidf": text})[:3])

    X.add("embed", dm.embed(data, cfg.embed_model))
    res.add("ridge (embeddings only)", *dm.fit_ridge(data, X.sparse(["embed"]), alphas=(1, 3, 10, 30)))
    res.add("ridge (embeddings + tf-idf + meta)", *dm.fit_ridge(data, X.sparse(["meta", "tfidf", "embed"])))
    emb = dm.oof_ridge(data, X.sparse(["embed"]), alpha=10)
    res.add("hgb (meta + tf-idf + embedding ridges, stacked)",
            *dm.fit_hgb(data, {"text_tfidf": text, "text_embed": emb})[:3])

    if not args.no_finetune:
        ft = dm.finetune(data, epochs=3)
        pickle.dump(ft, open(dm.CACHE_DIR / "finetune_minilm.pkl", "wb"))
        res.add("fine-tuned MiniLM (text only)", ft["val"], ft["test"], ft["seconds"])
        # Blend with the metadata model; weights are fit on validation, so test stays untouched
        P = res.preds
        for combo in [["fine-tuned MiniLM (text only)", "hgb (meta only)"],
                      ["fine-tuned MiniLM (text only)", "ridge (tf-idf + meta)"]]:
            V = np.column_stack([P[c]["val"] for c in combo])
            T = np.column_stack([P[c]["test"] for c in combo])
            m = LinearRegression().fit(V, data.val.metric)
            res.add("blend: " + " + ".join(combo), m.predict(V), m.predict(T))

    print(res.table().to_string())
    # results.ipynb reads these
    pickle.dump(res.preds, open(dm.CACHE_DIR / "predictions.pkl", "wb"))


if __name__ == "__main__":
    main()
