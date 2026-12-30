"""HTTP inference for a saved model: send a post's title and body, get its predicted engagement.

    MODEL_DIR=<dir with model.json> uvicorn pipeline.serve:app --host 0.0.0.0 --port 8000
    python -m pipeline.serve --check <dir>     load the model and score one post (the serve image runs this at build)

docker/serve.Dockerfile bakes the deployed model into the image and runs this. Endpoints:

    GET  /health    {"ok": true, "model": <name>, "type": <type>, "version": <MODEL_VERSION>, "context": [...]}
    POST /predict   {"posts": [{"title": "...", "body": "...", <optional context>}]}
                    -> {"model": ..., "predictions": [{"score": ...}]}

`score` is the predicted engagement, log1p(score) + log1p(comments), on the training target's scale. Higher means
more engagement. Rank posts by it; it is not a probability.

The text is built the way training built it: the body is cut at the first EDIT marker (textonly_data.EDIT_RE), and
the model reads "<title> \\n <body>". Servable types are in PREDICTORS:

- `minilm` reads only the text (body cut to BODY_CHARS characters).
- `prototype` (runs saved by prototype_models.train, such as the DeBERTa experiments) also reads posting-time
  metadata (dadjokes_models.META). The server computes the post's own features (lengths, question mark, digits,
  all caps, URL) from the title and body exactly as textonly_data does. The posting context comes from the
  request's optional fields (CONTEXT_FIELDS); /health lists them as "context":

      created_utc        posting time, Unix seconds (default: now). Gives local hour, weekday and month (US Eastern).
      posts_prev_hour    posts in the subreddit in the previous hour
      posts_prev_day     posts in the subreddit in the previous 24 hours
      author_prev_posts  the author's earlier posts in the subreddit
      has_author_flair   true/false
      is_repost          true/false: an earlier post in the subreddit had the same title

  A field left out takes the training mean of its feature (preprocessing.npz), so it adds nothing either way. With
  no context at all the score depends only on the post and its posting time.
"""

import argparse
import json
import math
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BODY_CHARS = 1000  # what the minilm type trained on (pipeline.data.load_pinned's default)
MAX_POSTS = 256
TIMEZONE = "America/New_York"  # textonly_data.TIMEZONE: local time features are US Eastern
RE2_SPACE = " \t\n\f\r"  # what \s matches in DuckDB's regexes
_EDIT = None

# Request field -> the dadjokes_models.META feature it sets, and how.
CONTEXT_FIELDS = {
    "posts_prev_hour": ("log_posts_prev_hour", math.log1p),
    "posts_prev_day": ("log_posts_prev_day", math.log1p),
    "author_prev_posts": ("log_author_prev_posts", math.log1p),
    "has_author_flair": ("has_author_flair", int),
    "is_repost": ("is_repost", int),
}


def clean_body(body: str, chars: int | None = BODY_CHARS) -> str:
    """The body as training saw it: cut at the first EDIT marker, stripped, then cut to `chars` characters."""
    global _EDIT
    if _EDIT is None:
        from dataset.textonly_data import EDIT_RE

        # ASCII: textonly_data.BODY_CLEAN_SQL runs in DuckDB (RE2), where \s is ASCII whitespace only. Python's
        # Unicode \s and str.strip() would also drop non-breaking spaces, so lengths would differ from training.
        _EDIT = re.compile(f"(?s){EDIT_RE}.*$", re.ASCII)
    body = _EDIT.sub("", body or "").strip(RE2_SPACE)
    return body if chars is None else body[:chars]


def model_text(title: str, body: str) -> str:
    """dadjokes_models.text_of for one post."""
    return f"{title} \n {clean_body(body)}"


def post_features(post: dict, defaults: dict) -> dict:
    """The post's dadjokes_models.META features, computed as textonly_data/textonly_baselines compute them.

    `defaults` gives the value of each context feature the request leaves out (the training mean).
    """
    title, body = post["title"], clean_body(post.get("body", ""), None)
    created = post.get("created_utc")
    local = datetime.fromtimestamp(time.time() if created is None else created, ZoneInfo(TIMEZONE))
    features = {
        "local_hour": local.hour, "local_dow": local.isoweekday(), "local_month": local.month,
        "log_title_length": math.log1p(len(title)),
        "title_words": len(title.split(" ")),
        "log_body_length": math.log1p(len(body)),
        "has_body": int(len(body) > 0),
        "title_has_question": int("?" in title),
        "title_has_number": int(re.search(r"[0-9]", title) is not None),  # DuckDB's \d is ASCII digits
        "title_all_caps": int(title == title.upper() and re.search(r"[A-Z]", title) is not None),
        "body_has_url": int(re.search(r"https?://", body) is not None),
    }
    for field, (feature, transform) in CONTEXT_FIELDS.items():
        value = post.get(field)
        features[feature] = defaults[feature] if value is None else transform(value)
    return features


def load_minilm(model_dir: Path, meta: dict):
    from models import dadjokes_models as dm
    from pipeline.evaluate import load_minilm as load

    net, tok = load(model_dir, meta)
    return lambda posts: dm.predict_net(net, tok, [model_text(p["title"], p.get("body", "")) for p in posts],
                                        meta["max_len"], meta["mu"], meta["sd"])


def load_prototype(model_dir: Path, meta: dict):
    import pandas as pd

    from models import dadjokes_models as dm
    from models import prototype_models as pm

    net, tok, prep = pm.load_checkpoint(model_dir, "cpu")
    defaults = dict(zip(dm.META, (float(v) for v in prep["mean"])))

    def predict(posts):
        rows = [{"title": p["title"], "body": clean_body(p.get("body", ""), None), **post_features(p, defaults)}
                for p in posts]
        frame = pd.DataFrame(rows, columns=["title", "body", *dm.META])
        return pm.infer(net, tok, frame, prep, "cpu")

    predict.context = ["created_utc", *CONTEXT_FIELDS]
    return predict


# model.json type -> loader(model_dir, meta) returning predict(list of post dicts) -> array of scores. Load once, at
# start. A predictor may list the request context fields it reads as `predict.context`.
PREDICTORS = {"minilm": load_minilm, "prototype": load_prototype}


class Model:
    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "model.json").read_text())
        kind = self.meta.get("type")
        if kind not in PREDICTORS:
            raise ValueError(f"{self.dir}: type {kind!r} can't be served; servable types: {', '.join(PREDICTORS)}")
        self.predict_posts = PREDICTORS[kind](self.dir, self.meta)
        self.context = list(getattr(self.predict_posts, "context", []))

    def predict(self, posts) -> list[float]:
        return [float(s) for s in self.predict_posts(posts)]


class Post(BaseModel):
    title: str = Field(min_length=1)
    body: str = ""
    # Posting context. Read by `prototype` models, ignored by `minilm`; see the module docstring.
    created_utc: int | None = Field(default=None, ge=0)
    posts_prev_hour: int | None = Field(default=None, ge=0)
    posts_prev_day: int | None = Field(default=None, ge=0)
    author_prev_posts: int | None = Field(default=None, ge=0)
    has_author_flair: bool | None = None
    is_repost: bool | None = None


class PredictRequest(BaseModel):
    posts: list[Post] = Field(min_length=1, max_length=MAX_POSTS)


state: dict = {}


@asynccontextmanager
async def lifespan(_app):
    if "model" not in state:
        state["model"] = Model(os.environ.get("MODEL_DIR", "/model"))
    yield


app = FastAPI(title="reddit-post-predictor", lifespan=lifespan)


def _model() -> Model:
    if "model" not in state:
        raise HTTPException(503, "model not loaded")
    return state["model"]


@app.get("/health")
def health():
    m = _model()
    return {"ok": True, "model": m.meta.get("name"), "type": m.meta.get("type"),
            "version": os.environ.get("MODEL_VERSION"), "context": m.context}


@app.post("/predict")
def predict(req: PredictRequest):
    m = _model()
    start = time.perf_counter()
    scores = m.predict([p.model_dump() for p in req.posts])
    return {"model": m.meta.get("name"), "version": os.environ.get("MODEL_VERSION"),
            "predictions": [{"score": s} for s in scores], "ms": round(1000 * (time.perf_counter() - start), 1)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", required=True, type=Path, help="model directory: load it and score one post")
    args = p.parse_args(argv)
    m = Model(args.check)
    print(json.dumps({"model": m.meta.get("name"), "score": m.predict([{"title": "Why did the chicken cross the road?",
                                                                        "body": "To get to the other side."}])[0]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
