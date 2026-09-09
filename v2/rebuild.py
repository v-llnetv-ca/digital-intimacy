"""
Clean end-to-end rebuild of the Digital Intimacy pipeline.

Produces ONE internally consistent set of outputs from the raw CSVs:
  - post-pivot (>= 2023-01-01), substantive (len > 100), English-only reviews
  - VADER compound sentiment per review
  - sentence embeddings (all-MiniLM-L6-v2), cached
  - per-app BERTopic (retunes if a run collapses to too few topics)
  - standalone 2D UMAP coordinates per review for the topic map

Writes to rebuild_out/. Resumable: cached embeddings and per-app parquet are
reused on re-run. Topic -> theme mapping is deliberately NOT done here; that is
the manual interpretation step and happens after this in a separate pass.
"""

import os, re, sys, json, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))          # .../DigitalIntimacySentiment/v2
REPO = os.path.dirname(ROOT)                               # .../DigitalIntimacySentiment
DATA = os.path.join(REPO, "data")                          # raw CSVs live at repo root, shared
OUT = os.path.join(ROOT, "rebuild_out")
os.makedirs(OUT, exist_ok=True)

APPS = ["Tinder", "Bumble", "Hinge"]
CSV = {
    "Tinder": "tinder_google_play_reviews.csv",
    "Bumble": "bumble_google_play_reviews.csv",
    "Hinge": "hinge_google_play_reviews.csv",
}
PIVOT_CUTOFF = "2023-01-01"
MIN_LEN = 100
SEED = 42

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

# ---------------------------------------------------------------- English filter
_EN_STOP = set(
    "the be to of and a in that have i it for not on with he as you do at this "
    "but his by from they we say her she or an will my one all would there their "
    "what so up out if about who get which go me is are was were app dating this "
    "just like your".split()
)
_letter = re.compile(r"[^\W\d_]", re.UNICODE)
_word = re.compile(r"[a-z']+")

def looks_english(t: str) -> bool:
    if not isinstance(t, str) or len(t) < 20:
        return False
    letters = _letter.findall(t)
    if len(letters) < 12:
        return False
    ascii_ratio = sum(c.isascii() for c in letters) / len(letters)
    if ascii_ratio < 0.90:
        return False
    words = _word.findall(t.lower())
    if len(words) < 5:
        return False
    return sum(w in _EN_STOP for w in words) / len(words) >= 0.10

# ---------------------------------------------------------------- load + filter
def load_app(app: str) -> pd.DataFrame:
    cache = os.path.join(OUT, f"filtered_{app}.csv")
    if os.path.exists(cache):
        log(f"{app}: loading cached filtered set")
        return pd.read_csv(cache, parse_dates=["at"])
    log(f"{app}: reading CSV")
    df = pd.read_csv(
        os.path.join(DATA, CSV[app]),
        usecols=["reviewId", "content", "score", "at"],
        dtype={"content": "string"},
    )
    df["at"] = pd.to_datetime(df["at"], errors="coerce", utc=True)
    n0 = len(df)
    df = df.dropna(subset=["content", "at", "score"])
    df = df[df["at"] >= pd.Timestamp(PIVOT_CUTOFF, tz="UTC")]
    df = df[df["content"].str.len() > MIN_LEN]
    n1 = len(df)
    log(f"{app}: {n0:,} -> post-pivot & substantive {n1:,}; running English filter")
    df = df[df["content"].map(looks_english)]
    df["app"] = app
    df = df.reset_index(drop=True)
    log(f"{app}: English-only {len(df):,}")
    df.to_csv(cache, index=False)
    return df

# ---------------------------------------------------------------- embeddings
def embed(app: str, texts: list[str]) -> np.ndarray:
    cache = os.path.join(OUT, f"emb_{app}.npy")
    if os.path.exists(cache):
        arr = np.load(cache)
        if len(arr) == len(texts):
            log(f"{app}: loaded cached embeddings {arr.shape}")
            return arr
    from sentence_transformers import SentenceTransformer
    log(f"{app}: embedding {len(texts):,} reviews (all-MiniLM-L6-v2)")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    arr = model.encode(
        texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True
    )
    np.save(cache, arr)
    return arr

# ---------------------------------------------------------------- topics
def fit_topics(app: str, docs: list[str], emb: np.ndarray):
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    vectorizer = CountVectorizer(stop_words="english", min_df=5, ngram_range=(1, 2))

    for mts in (40, 25, 15):
        umap_model = UMAP(
            n_neighbors=15, n_components=5, min_dist=0.0,
            metric="cosine", random_state=SEED,
        )
        model = BERTopic(
            umap_model=umap_model,
            vectorizer_model=vectorizer,
            min_topic_size=mts,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = model.fit_transform(docs, embeddings=emb)
        info = model.get_topic_info()
        n_real = (info["Topic"] != -1).sum()
        outlier_share = np.mean(np.array(topics) == -1)
        log(f"{app}: min_topic_size={mts} -> {n_real} topics, "
            f"outliers {outlier_share:.1%}")
        if n_real >= 12:
            return model, topics, info
    return model, topics, info  # last attempt

# ---------------------------------------------------------------- 2D map
def umap_2d(app: str, emb: np.ndarray) -> np.ndarray:
    cache = os.path.join(OUT, f"xy_{app}.npy")
    if os.path.exists(cache):
        arr = np.load(cache)
        if len(arr) == len(emb):
            log(f"{app}: loaded cached 2D coords")
            return arr
    from umap import UMAP
    log(f"{app}: 2D UMAP for the map view")
    xy = UMAP(
        n_neighbors=15, n_components=2, min_dist=0.1,
        metric="cosine", random_state=SEED,
    ).fit_transform(emb)
    np.save(cache, xy)
    return xy

# ---------------------------------------------------------------- main
def main():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()

    summary = {}
    for app in APPS:
        df = load_app(app)
        docs = df["content"].tolist()

        log(f"{app}: VADER sentiment")
        df["sentiment"] = [vader.polarity_scores(t)["compound"] for t in docs]

        emb = embed(app, docs)
        model, topics, info = fit_topics(app, docs, emb)
        df["topic_id"] = topics

        xy = umap_2d(app, emb)
        df["x"], df["y"] = xy[:, 0], xy[:, 1]

        # per-review export (trim content for size)
        exp = df[["reviewId", "at", "app", "score", "sentiment",
                  "topic_id", "x", "y", "content"]].copy()
        exp["content"] = exp["content"].str.slice(0, 400)
        exp.to_csv(os.path.join(OUT, f"reviews_{app}.csv"), index=False)

        # topic info + representative docs
        info.to_csv(os.path.join(OUT, f"topic_info_{app}.csv"), index=False)
        reps = {}
        for t in info.loc[info["Topic"] != -1, "Topic"]:
            sub = df[df["topic_id"] == t]
            reps[str(t)] = {
                "count": int(len(sub)),
                "mean_sentiment": round(float(sub["sentiment"].mean()), 3),
                "mean_star": round(float(sub["score"].mean()), 3),
                "top_words": [w for w, _ in model.get_topic(t)][:10],
                "examples": sub.sort_values("score")["content"].str.slice(0, 320).head(6).tolist()
                          + sub.sort_values("score", ascending=False)["content"].str.slice(0, 320).head(4).tolist(),
            }
        with open(os.path.join(OUT, f"topics_{app}.json"), "w") as f:
            json.dump(reps, f, indent=2, ensure_ascii=False)

        summary[app] = {
            "reviews": int(len(df)),
            "date_min": str(df["at"].min()),
            "date_max": str(df["at"].max()),
            "topics": int((info["Topic"] != -1).sum()),
            "outlier_share": round(float(np.mean(np.array(topics) == -1)), 3),
            "mean_sentiment": round(float(df["sentiment"].mean()), 3),
            "mean_star": round(float(df["score"].mean()), 3),
            "one_star_share": round(float((df["score"] == 1).mean()), 3),
        }
        log(f"{app}: done -> {summary[app]}")

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log("ALL DONE")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
