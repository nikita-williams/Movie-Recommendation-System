"""
Usage (from the repo root, after preprocess.py has run):
  python scripts/data_diagnostics.py --ratings data/raw/ml-25m/ratings.csv --processed data/processed

Prints:
  1. how users behave around the time cutoff (session length, ratings on both sides)
  2. the evaluation-user funnel in the 10% user group
  3. the Jaccard similarity of each movie's true nearest neighbours (10% scale),
     which explains why LSH with a high threshold misses them
"""
import argparse
import math

import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 612         
POSITIVE = 4.0
TEST_SHARE = 0.15
MIN_LIKES = 10


def load(ratings_path):
    df = pd.read_csv(ratings_path, dtype={"userId": np.int32, "movieId": np.int32,
                                          "rating": np.float32, "timestamp": np.int64})
    user_ids = np.sort(df["userId"].unique())
    df["user"] = np.searchsorted(user_ids, df["userId"])
    cutoff = int(np.quantile(df["timestamp"], 1 - TEST_SHARE))
    return df, len(user_ids), cutoff


def behaviour(df, cutoff):
    span = df.groupby("user")["timestamp"].agg(["min", "max"])
    days = (span["max"] - span["min"]) / 86400
    print("1. User behaviour around the cutoff")
    print(f"   users who rate everything within one day: {(days <= 1).mean():.1%}")
    print(f"   users with ratings on both sides of the cutoff: "
          f"{((span['min'] <= cutoff) & (span['max'] > cutoff)).mean():.1%}")


def funnel(df, n_users, cutoff, processed):
    order = np.random.default_rng(SEED).permutation(n_users)
    rank = np.empty(n_users, dtype=int)
    rank[order] = np.arange(n_users)
    group = np.flatnonzero(rank < math.ceil(0.10 * n_users))      # the 10% user group
    kept = np.load(f"{processed}/items_10.npy")                    # movies kept at the 10% scale
    pos = df[df["rating"] >= POSITIVE]
    train = pos[(pos["timestamp"] <= cutoff) & pos["movieId"].isin(kept)]
    test = pos[(pos["timestamp"] > cutoff) & pos["movieId"].isin(kept)]
    n_train = train.groupby("user").size().reindex(group, fill_value=0)
    n_test = test.groupby("user").size().reindex(group, fill_value=0)
    print("2. Evaluation-user funnel (10% user group)")
    print(f"   users in the group:                              {len(group):,}")
    print(f"   at least {MIN_LIKES} training likes on kept movies:      {(n_train >= MIN_LIKES).sum():,}")
    print(f"   at least 1 held-out like on a kept movie:        {(n_test >= 1).sum():,}")
    print(f"   both conditions (eligible):                      {((n_train >= MIN_LIKES) & (n_test >= 1)).sum():,}")


def neighbour_similarity(processed, n_items=1500):
    m = sp.load_npz(f"{processed}/item_user_10.npz").tocsr().astype(np.float32)
    size = np.asarray(m.sum(axis=1)).ravel()
    both = (m @ m.T).tocsr()                     # users who liked both movies, for every pair
    both.setdiag(0)
    both.eliminate_zeros()
    rng = np.random.default_rng(0)
    first, tenth, fiftieth = [], [], []
    for i in rng.choice(m.shape[0], min(n_items, m.shape[0]), replace=False):
        row = both[i]
        sims = np.sort(row.data / (size[i] + size[row.indices] - row.data))[::-1]
        if len(sims) >= 50:
            first.append(sims[0])
            tenth.append(sims[9])
            fiftieth.append(sims[49])
    print(f"3. Jaccard similarity of true neighbours (10% scale, {len(first)} sampled movies)")
    for name, values in (("closest", first), ("10th closest", tenth), ("50th closest", fiftieth)):
        q1, med, q3 = np.percentile(values, [25, 50, 75])
        print(f"   {name:13s} median {med:.3f}  (middle half {q1:.3f} to {q3:.3f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--processed", default="data/processed")
    a = ap.parse_args()
    df, n_users, cutoff = load(a.ratings)
    behaviour(df, cutoff)
    funnel(df, n_users, cutoff, a.processed)
    del df
    neighbour_similarity(a.processed)
