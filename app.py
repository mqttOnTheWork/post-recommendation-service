import os
import gc
import hashlib
import logging
import numpy as np
import pandas as pd
from fastapi import FastAPI
from typing import List
from datetime import datetime
from sqlalchemy import create_engine
from catboost import CatBoostClassifier
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATABASE_URL = (
    "postgresql://robot-startml-ro:pheiph0hahj1Vaif@"
    "postgres.lab.karpov.courses:6432/startml"
)
engine = create_engine(DATABASE_URL)

SALT = "my_ab_salt_2024"
CONTROL_PERCENT = 50


# ===== Schemas =====

class PostGet(BaseModel):
    id: int
    text: str
    topic: str

    class Config:
        orm_mode = True


class Response(BaseModel):
    exp_group: str
    recommendations: List[PostGet]


# ===== A/B Experiment =====

def get_exp_group(user_id: int) -> str:
    """Determine experiment group using MD5 hash with salt."""
    hash_str = hashlib.md5(f"{user_id}_{SALT}".encode()).hexdigest()
    if int(hash_str, 16) % 100 < CONTROL_PERCENT:
        return "control"
    return "test"


# ===== Model Loading =====

def get_model_path(path: str) -> str:
    """Resolve model path for LMS checker vs local environment."""
    if os.environ.get("IS_LMS") == "1":
        return f"/workdir/user_input/{path}"
    return path


def batch_load_sql(query: str, chunksize: int = 500000) -> pd.DataFrame:
    """Load large SQL tables in chunks to avoid memory spikes."""
    conn = engine.connect().execution_options(stream_results=True)
    chunks = []
    for chunk in pd.read_sql(query, conn, chunksize=chunksize):
        chunks.append(chunk)
    conn.close()
    return pd.concat(chunks, ignore_index=True)


# ===== Load Models =====

model_control = CatBoostClassifier()
model_control.load_model(get_model_path("model_control"))

model_test = CatBoostClassifier()
model_test.load_model(get_model_path("model_test"))

FEATURES_CONTROL = list(model_control.feature_names_)
CAT_IDX_CONTROL = model_control.get_cat_feature_indices()
FEATURES_TEST = list(model_test.feature_names_)


# ===== Load Data =====

# Posts (7K rows)
posts_text = batch_load_sql("SELECT post_id, text, topic FROM post_text_df")
posts_text = posts_text.dropna(subset=["post_id", "text"])
posts_text["post_id"] = posts_text["post_id"].astype(np.int32)
POST_IDS = posts_text["post_id"].values
POST_TEXTS = posts_text["text"].values
POST_TOPICS = posts_text["topic"].values
del posts_text
gc.collect()

N_POSTS = len(POST_IDS)

# User features (163K rows)
user_features = batch_load_sql("SELECT * FROM matvey_user_features")
user_feat_dict = {}
for row in user_features.itertuples(index=False):
    user_feat_dict[int(row.user_id)] = (
        float(row.gender), float(row.age), float(row.country),
        float(row.city), float(row.exp_group), float(row.os), float(row.source),
    )
del user_features
gc.collect()

# User statistics (163K rows)
user_stats = batch_load_sql("SELECT * FROM matvey_user_stats")
user_stats_dict = {}
for row in user_stats.itertuples(index=False):
    user_stats_dict[int(row.user_id)] = (
        float(row.user_views), float(row.user_likes),
        float(row.user_ctr), float(row.user_views_log),
    )
del user_stats
gc.collect()

# Post features (7K rows) -> numpy arrays
post_features = batch_load_sql("SELECT * FROM matvey_post_features")
pf_dict = {}
for row in post_features.itertuples(index=False):
    pf_dict[int(row.post_id)] = (
        float(row.post_views), float(row.post_likes),
        float(row.post_ctr), float(row.post_views_log),
    )
del post_features
gc.collect()

post_time = batch_load_sql("SELECT * FROM matvey_post_time")
pr_dict = {}
for row in post_time.itertuples(index=False):
    pr_dict[int(row.post_id)] = float(row.recency_score)
del post_time
gc.collect()

POST_VIEWS = np.array([pf_dict.get(p, (0, 0, 0, 0))[0] for p in POST_IDS], dtype=np.float32)
POST_LIKES = np.array([pf_dict.get(p, (0, 0, 0, 0))[1] for p in POST_IDS], dtype=np.float32)
POST_CTR = np.array([pf_dict.get(p, (0, 0, 0, 0))[2] for p in POST_IDS], dtype=np.float32)
POST_VIEWS_LOG = np.array([pf_dict.get(p, (0, 0, 0, 0))[3] for p in POST_IDS], dtype=np.float32)
POST_RECENCY = np.array([pr_dict.get(p, 0.0) for p in POST_IDS], dtype=np.float32)
del pf_dict, pr_dict
gc.collect()

# User-topic CTR (916K rows)
user_topic = batch_load_sql(
    "SELECT user_id, topic, user_topic_ctr FROM matvey_user_topic"
)
user_topic_dict = {}
for row in user_topic.itertuples(index=False):
    uid = int(row.user_id)
    if uid not in user_topic_dict:
        user_topic_dict[uid] = {}
    user_topic_dict[uid][row.topic] = float(row.user_topic_ctr)
del user_topic
gc.collect()

# Fallback: top-20 most viewed posts
top20 = np.argsort(POST_VIEWS)[::-1][:20]
POPULAR_DEFAULT = [
    PostGet(id=int(POST_IDS[i]), text=POST_TEXTS[i], topic=POST_TOPICS[i])
    for i in top20
]

POST_IDS_SET = set(POST_IDS.tolist())


def get_seen_posts(user_id: int) -> set:
    """Fetch posts already seen by user from the database."""
    df = pd.read_sql(
        f"SELECT post_id FROM matvey_seen_posts WHERE user_id = {user_id}",
        engine,
    )
    if df.empty:
        return set()
    return set(df["post_id"].astype(int).values)


# ===== Recommendation Functions =====

def get_recommendations_control(user_id: int, limit: int = 5) -> List[PostGet]:
    """Generate recommendations using the control (baseline) model."""
    if user_id not in user_feat_dict or user_id not in user_stats_dict:
        return POPULAR_DEFAULT[:limit]

    banned = get_seen_posts(user_id)
    if banned:
        mask = ~np.isin(POST_IDS, list(banned))
        indices = np.where(mask)[0]
    else:
        indices = np.arange(N_POSTS)

    if len(indices) == 0:
        return POPULAR_DEFAULT[:limit]

    uf = user_feat_dict[user_id]
    us = user_stats_dict[user_id]
    n = len(indices)

    X = np.column_stack([
        np.full(n, uf[0]),
        np.full(n, uf[1]),
        np.full(n, uf[2]),
        np.full(n, uf[3]),
        np.full(n, uf[4]),
        np.full(n, uf[5]),
        np.full(n, uf[6]),
        np.zeros(n),
        np.full(n, us[0]),
        np.full(n, us[1]),
        np.full(n, us[2]),
        POST_VIEWS[indices],
        POST_LIKES[indices],
        POST_CTR[indices],
    ])

    df = pd.DataFrame(X, columns=FEATURES_CONTROL)
    df["topic"] = POST_TOPICS[indices]
    for idx in CAT_IDX_CONTROL:
        col = FEATURES_CONTROL[idx]
        df[col] = df[col].astype(str)

    scores = model_control.predict_proba(df[FEATURES_CONTROL])[:, 1]
    top_idx = np.argpartition(scores, -limit)[-limit:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    return [
        PostGet(
            id=int(POST_IDS[indices[i]]),
            text=POST_TEXTS[indices[i]],
            topic=POST_TOPICS[indices[i]],
        )
        for i in top_idx
    ]


def get_recommendations_test(user_id: int, limit: int = 5) -> List[PostGet]:
    """Generate recommendations using the test (improved) model."""
    if user_id not in user_feat_dict or user_id not in user_stats_dict:
        return POPULAR_DEFAULT[:limit]

    banned = get_seen_posts(user_id)
    if banned:
        mask = ~np.isin(POST_IDS, list(banned))
        indices = np.where(mask)[0]
    else:
        indices = np.arange(N_POSTS)

    if len(indices) == 0:
        return POPULAR_DEFAULT[:limit]

    uf = user_feat_dict[user_id]
    us = user_stats_dict[user_id]
    n = len(indices)

    utc_map = user_topic_dict.get(user_id, {})
    utc = np.array(
        [utc_map.get(POST_TOPICS[i], 0.0) for i in indices], dtype=np.float32
    )

    X = np.column_stack([
        np.full(n, float(user_id), dtype=np.float32),
        np.full(n, uf[0], dtype=np.float32),
        np.full(n, uf[1], dtype=np.float32),
        np.full(n, uf[2], dtype=np.float32),
        np.full(n, uf[3], dtype=np.float32),
        np.full(n, uf[4], dtype=np.float32),
        np.full(n, uf[5], dtype=np.float32),
        np.full(n, uf[6], dtype=np.float32),
        np.full(n, us[0], dtype=np.float32),
        np.full(n, us[1], dtype=np.float32),
        np.full(n, us[2], dtype=np.float32),
        np.full(n, us[3], dtype=np.float32),
        POST_VIEWS[indices],
        POST_LIKES[indices],
        POST_CTR[indices],
        POST_VIEWS_LOG[indices],
        utc,
        POST_RECENCY[indices],
    ])

    scores = model_test.predict_proba(X)[:, 1]
    top_idx = np.argpartition(scores, -limit)[-limit:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    return [
        PostGet(
            id=int(POST_IDS[indices[i]]),
            text=POST_TEXTS[indices[i]],
            topic=POST_TOPICS[indices[i]],
        )
        for i in top_idx
    ]


# ===== FastAPI App =====

app = FastAPI()


@app.get("/post/recommendations/", response_model=Response)
def recommended_posts(id: int, time: datetime, limit: int = 5) -> Response:
    """Main endpoint: return personalized post recommendations."""
    exp_group = get_exp_group(id)

    if exp_group == "control":
        recs = get_recommendations_control(id, limit)
    elif exp_group == "test":
        recs = get_recommendations_test(id, limit)
    else:
        raise ValueError("unknown group")

    logger.info(f"user_id={id} exp_group={exp_group}")

    return Response(exp_group=exp_group, recommendations=recs)
