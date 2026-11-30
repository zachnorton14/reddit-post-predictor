"""The inference server builds the model's inputs as training did and answers /health and /predict."""

import json
import math
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from pipeline import serve


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / "model.json").write_text(json.dumps({"type": "fake", "name": "fake-1"}))
    seen = []

    def load_fake(model_dir, meta):
        def predict(posts):
            seen.extend(posts)
            return [float(len(serve.model_text(p["title"], p["body"]))) for p in posts]
        predict.context = ["created_utc"]
        return predict

    monkeypatch.setitem(serve.PREDICTORS, "fake", load_fake)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "model-7")
    serve.state.clear()
    with TestClient(serve.app) as c:
        c.seen = seen
        yield c
    serve.state.clear()


def test_health(client):
    assert client.get("/health").json() == {"ok": True, "model": "fake-1", "type": "fake", "version": "model-7",
                                            "context": ["created_utc"]}


def test_predict_scores_each_post_with_training_text(client):
    r = client.post("/predict", json={"posts": [{"title": "Hi", "body": "there\nEDIT: thanks for the gold!"},
                                                 {"title": "No body"}]})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "fake-1" and body["version"] == "model-7"
    assert [p["score"] for p in body["predictions"]] == [len("Hi \n there"), len("No body \n ")]


def test_predict_passes_context_and_leaves_missing_fields_empty(client):
    client.post("/predict", json={"posts": [{"title": "T", "created_utc": 1720267200, "has_author_flair": True}]})
    post = client.seen[0]
    assert post["created_utc"] == 1720267200 and post["has_author_flair"] is True
    assert post["posts_prev_hour"] is None and post["is_repost"] is None


@pytest.mark.parametrize("payload", [{"posts": []}, {"posts": [{"title": ""}]}, {"posts": [{"body": "x"}]},
                                     {"posts": [{"title": "t"}] * (serve.MAX_POSTS + 1)},
                                     {"posts": [{"title": "t", "posts_prev_day": -1}]},
                                     {"posts": [{"title": "t", "created_utc": -5}]}])
def test_bad_requests_are_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_clean_body_cuts_edits_and_length():
    assert serve.clean_body("  joke\n\n**Edit**: wow, front page  ") == "joke"
    assert serve.clean_body("a" * 1500) == "a" * serve.BODY_CHARS
    assert serve.clean_body("a" * 1500, None) == "a" * 1500
    assert serve.clean_body(None) == ""
    assert serve.model_text("T", "b") == "T \n b"


def test_clean_body_keeps_non_breaking_spaces_like_duckdb():
    # DuckDB's \s (RE2) is ASCII whitespace only, so training kept these.
    assert serve.clean_body("\xa0dip later \xa0\n\n") == "\xa0dip later \xa0"


DEFAULTS = {"log_posts_prev_hour": 1.5, "log_posts_prev_day": 4.0, "log_author_prev_posts": 0.7,
            "has_author_flair": 0.1, "is_repost": 0.05}


def test_post_features_match_the_training_definitions():
    saturday_noon_utc = int(datetime(2024, 7, 6, 12, tzinfo=timezone.utc).timestamp())  # 08:00 in New York (EDT)
    f = serve.post_features({"title": "WHY 2 COWS?", "body": "  see https://x.y \nEDIT: wow", "created_utc":
                             saturday_noon_utc, "posts_prev_hour": 3, "posts_prev_day": 40, "author_prev_posts": 0,
                             "has_author_flair": True, "is_repost": False}, DEFAULTS)
    assert (f["local_hour"], f["local_dow"], f["local_month"]) == (8, 6, 7)
    assert f["log_title_length"] == pytest.approx(math.log1p(11)) and f["title_words"] == 3
    assert f["log_body_length"] == pytest.approx(math.log1p(len("see https://x.y")))
    assert (f["has_body"], f["title_has_question"], f["title_has_number"], f["title_all_caps"], f["body_has_url"]) \
        == (1, 1, 1, 1, 1)
    assert f["log_posts_prev_hour"] == pytest.approx(math.log1p(3))
    assert f["log_posts_prev_day"] == pytest.approx(math.log1p(40))
    assert (f["log_author_prev_posts"], f["has_author_flair"], f["is_repost"]) == (0.0, 1, 0)


def test_post_features_use_defaults_for_missing_context():
    f = serve.post_features({"title": "lower case", "body": ""}, DEFAULTS)
    assert {k: f[k] for k in DEFAULTS} == DEFAULTS
    assert (f["has_body"], f["title_has_question"], f["title_has_number"], f["title_all_caps"]) == (0, 0, 0, 0)
    assert f["title_words"] == 2 and 1 <= f["local_dow"] <= 7  # no created_utc: posted now


def test_title_words_counts_single_spaces_like_duckdb_string_split():
    assert serve.post_features({"title": "a  b"}, DEFAULTS)["title_words"] == 3
    assert serve.post_features({"title": "à١"}, DEFAULTS)["title_has_number"] == 0  # \d in DuckDB is ASCII


def test_servable_types():
    assert {"minilm", "prototype"} <= set(serve.PREDICTORS)


def test_unservable_type_fails_at_start(tmp_path):
    (tmp_path / "model.json").write_text(json.dumps({"type": "d1", "name": "p"}))
    with pytest.raises(ValueError, match="can't be served"):
        serve.Model(tmp_path)
