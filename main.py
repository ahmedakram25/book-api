# Cell 5-B
import pickle
import re
from typing import List, Optional, Union

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity

with open("books_df.pkl", "rb") as f:
    df = pickle.load(f)
with open("tfidf_model.pkl", "rb") as f:
    tfidf = pickle.load(f)
with open("tfidf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

GENRE_ALIASES = {
    "sci-fi": "science fiction",
    "scifi": "science fiction",
    "sci fi": "science fiction",
}

app = FastAPI(title="Book Recommender")


class UserPrefs(BaseModel):
    preferred_genres: Union[List[str], str, None] = None
    favorite_author: Optional[str] = ""
    exclude_ids: Optional[List[str]] = None


def normalize_genres(preferred_genres):
    if preferred_genres is None:
        return []
    if isinstance(preferred_genres, str):
        preferred_genres = re.split(r"[,;|]", preferred_genres)
    genres = []
    for g in preferred_genres:
        g = str(g).strip().lower()
        if g:
            genres.append(GENRE_ALIASES.get(g, g))
    return genres


def similarity(text):
    if not text.strip():
        return None
    s = cosine_similarity(tfidf.transform([text]), tfidf_matrix).flatten()
    m = s.max()
    return s / m if m > 0 else None


def to_book(row):
    return {
        "title": str(row["title"]),
        "author": str(row["authors"]),
        "imagePath": str(row["thumbnail"]).replace("http://", "https://", 1),
        "rating": int(row["rating"]),
        "category": str(row["categories"]),
        "tags": [],
        "id": str(row["id"]),
    }


@app.post("/recommend")
def recommend(prefs: UserPrefs):
    genre_scores = similarity(" ".join(normalize_genres(prefs.preferred_genres)))
    author_scores = similarity((prefs.favorite_author or "").strip())

    parts = [(0.6, genre_scores), (0.4, author_scores)]
    parts = [(w, s) for w, s in parts if s is not None]
    ratings = df["rating"].values / 100.0

    if parts:
        total = sum(w for w, _ in parts)
        scores = sum(w * s for w, s in parts) / total + 0.05 * ratings
    else:
        scores = ratings.copy()

    if prefs.exclude_ids:
        scores[df["id"].isin(prefs.exclude_ids).values] = -1

    pool = scores.argsort()[::-1][:40]
    weights = np.clip(scores[pool], 1e-6, None)
    picked = np.random.choice(pool, size=6, replace=False, p=weights / weights.sum())
    picked = sorted(picked, key=lambda i: -scores[i])

    # الكتاب السابع: عشوائي من كل الكتب، بعيداً عن الستة وعن المستبعدة
    blocked = {int(i) for i in picked}
    if prefs.exclude_ids:
        blocked |= set(np.where(df["id"].isin(prefs.exclude_ids).values)[0].tolist())
    candidates = [i for i in range(len(df)) if i not in blocked]
    random_idx = int(np.random.choice(candidates))

    books = [to_book(df.iloc[i]) for i in picked]
    books.append(to_book(df.iloc[random_idx]))
    return books


@app.get("/random")
def random_book():
    return to_book(df.iloc[int(np.random.randint(len(df)))])
