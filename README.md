# Post Recommendation System with A/B Testing

A FastAPI-based recommendation service that serves personalized post recommendations for a social network. Built as the final project for the [Karpov.Courses](https://karpov.courses/) ML course.

## Overview

The service predicts which posts a user is most likely to engage with (like), using two CatBoost models evaluated through an A/B experiment framework.

### How It Works

1. **User arrives** → MD5 hash determines experiment group (`control` / `test`)
2. **Feature assembly** → user profile, engagement stats, post features, and user-topic affinity are combined into a feature matrix for all candidate posts
3. **Scoring** → the assigned CatBoost model predicts like probability for each post
4. **Filtering & ranking** → already-seen posts are excluded; top-5 by predicted probability are returned

### Key Design Decisions

- **Memory-efficient data loading** — SQL tables are loaded in chunks (`batch_load_sql`) to stay within the 4 GB RAM limit
- **Dict-based feature storage** — user/post features stored as Python dicts instead of DataFrames for fast per-request lookup
- **NumPy-first scoring** — feature matrices built via `np.column_stack` to avoid DataFrame overhead on every request
- **Seen-post filtering** — queried per-request from a pre-built DB table to avoid loading 10M+ rows into memory
- **Fallback** — unknown users get top-20 most-viewed posts

## Project Structure

```
├── app.py                 # FastAPI service with A/B routing
├── model_control.cbm      # CatBoost model — control group (not in repo)
├── model_test.cbm         # CatBoost model — test group (not in repo)
├── requirements.txt
└── README.md
```

## Data Sources

All data lives in a PostgreSQL database. The service reads from these tables at startup:

| Table | Rows | Description |
|-------|------|-------------|
| `post_text_df` | ~7K | Post id, text, topic |
| `matvey_user_features` | ~163K | User demographics (age, city, country, gender, os, source) |
| `matvey_user_stats` | ~163K | Aggregated user engagement (views, likes, CTR) |
| `matvey_post_features` | ~7K | Aggregated post engagement (views, likes, CTR) |
| `matvey_post_time` | ~7K | Post recency score |
| `matvey_user_topic` | ~916K | Per-user per-topic CTR |
| `matvey_seen_posts` | ~10M | Posts already seen by each user (queried per request) |

## Models

Two CatBoost classifiers trained to predict `P(like | user, post)`:

| Model | Features | Description |
|-------|----------|-------------|
| `model_control` | 14 | Baseline model — user demographics + user/post engagement stats + topic (categorical) |
| `model_test` | 18 | Improved model — adds user_id, user_views_log, post_views_log, user_topic_ctr, recency_score |

Target metric: **HitRate@5 > 0.57** (achieved).

> Model weights (`.cbm` files) are not included in the repository due to their binary nature. They were trained in Jupyter on the course platform.

## A/B Experiment

Users are split into `control` and `test` groups using a deterministic MD5 hash:

```python
hash_str = hashlib.md5(f"{user_id}_{SALT}".encode()).hexdigest()
group = "control" if int(hash_str, 16) % 100 < 50 else "test"
```

This ensures consistent group assignment across requests and a 50/50 split.

## API

### `GET /post/recommendations/`

| Parameter | Type | Description |
|-----------|------|-------------|
| `id` | int | User ID |
| `time` | datetime | Request timestamp |
| `limit` | int | Number of posts to return (default: 5) |

**Response:**

```json
{
  "exp_group": "test",
  "recommendations": [
    {"id": 345, "text": "Post text...", "topic": "news"},
    {"id": 134, "text": "Another post...", "topic": "tech"}
  ]
}
```

## Running Locally

```bash
pip install -r requirements.txt

# Place model_control.cbm and model_test.cbm in the project root
uvicorn app:app --host 0.0.0.0 --port 8000
```

Test with:

```bash
curl "http://localhost:8000/post/recommendations/?id=123&time=2021-01-03T14:00:00&limit=5"
```

## Performance

- Average response time: **< 0.5s** per request
- Memory usage: **< 4 GB** RAM
- Tested with 2000 sequential requests by the course checker

## Tech Stack

Python 3.12 · FastAPI · CatBoost · pandas · NumPy · SQLAlchemy · PostgreSQL
