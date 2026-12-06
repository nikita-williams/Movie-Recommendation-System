"""Does popularity skew hurt LSH? Bucket sizes and candidate recall by query-item popularity.

The proposal expects the popularity skew of MovieLens to show up in LSH bucket sizes. This script measures it:

  bucket_stats.csv         per scale and (b, r): largest bucket, and the bucket size a typical item sits in
  popularity_analysis.csv  per scale, (b, r) and popularity quintile of the query item (1 = rarest, 5 = most
                           popular): candidate recall against the exact top-50, candidate-set size, and share of
                           the catalogue that is a candidate

Queries are sampled evenly from the five popularity quintiles (fixed seed, one hash seed).

    python -m scripts.analyze_popularity                       # all scales, 200 queries per quintile
    python -m scripts.analyze_popularity --scales 10 --per-quintile 50
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.candidates import candidate_recall
from src.exact_jaccard import exact_neighbors
from src.lsh import SETTINGS, LSHIndex
from src.minhash import minhash_signatures


def bucket_stats(index):
    """Largest bucket and size-biased bucket statistics over all bands."""
    sizes = np.concatenate([np.diff(s) for s in index.starts])          # one entry per bucket
    # the bucket size an item actually "sees": every (item, band) slot counts once
    seen = np.concatenate([np.repeat(np.diff(s), np.diff(s)) for s in index.starts])
    n_items = int(index.valid.sum())
    return {'buckets': int(len(sizes)), 'largest_bucket': int(sizes.max()),
            'largest_bucket_share_of_items': float(sizes.max() / n_items),
            'mean_bucket_size_seen_by_items': float(seen.mean()),
            'p99_bucket_size_seen_by_items': float(np.percentile(seen, 99)),
            'share_of_slots_in_buckets_over_100': float((seen > 100).mean())}


def analyse_scale(item_user, scale, per_quintile, neighbors, seed):
    user_item = item_user.T.tocsr()
    pop = np.diff(item_user.indptr)
    nonempty = np.flatnonzero(pop > 0)
    order = nonempty[np.argsort(pop[nonempty], kind='stable')]
    quintiles = np.array_split(order, 5)
    rng = np.random.default_rng(seed)
    queries = [(q + 1, int(i)) for q, items in enumerate(quintiles)
               for i in rng.choice(items, size=min(per_quintile, len(items)), replace=False)]
    exact = {i: exact_neighbors(item_user, user_item, i, top_n=neighbors)[0] for _, i in queries}
    sig = minhash_signatures(item_user, k=128, seed=seed)
    n_valid = int(len(nonempty))
    buckets, rows = [], []
    for b, r in SETTINGS:
        index = LSHIndex(sig, b, r)
        buckets.append({'scale': scale, 'method': f'lsh_{b}_{r}', **bucket_stats(index)})
        per = {}
        for q, i in queries:
            cand = index.candidates(i)
            per.setdefault(q, []).append((candidate_recall(cand, exact[i]), len(cand), pop[i]))
        for q, vals in per.items():
            rec, size, users = (np.array(x, dtype=float) for x in zip(*vals))
            rows.append({'scale': scale, 'method': f'lsh_{b}_{r}', 'quintile': q, 'queries': len(vals),
                         'median_users_per_item': float(np.median(users)),
                         'candidate_recall_mean': float(np.nanmean(rec)),
                         'candidate_size_mean': float(size.mean()),
                         'candidate_share_of_catalogue': float(size.mean() / max(n_valid - 1, 1))})
    return pd.DataFrame(buckets), pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/processed')
    ap.add_argument('--out', default='results/final')
    ap.add_argument('--scales', type=int, nargs='+', default=[10, 30, 100])
    ap.add_argument('--per-quintile', type=int, default=200)
    ap.add_argument('--neighbors', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    buckets, rows = [], []
    for scale in a.scales:
        item_user = sparse.load_npz(Path(a.data) / f'item_user_{scale}.npz').tocsr()
        print(f'scale {scale}%  {item_user.shape[0]} items', flush=True)
        b, r = analyse_scale(item_user, scale, a.per_quintile, a.neighbors, a.seed)
        buckets.append(b)
        rows.append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(buckets).to_csv(out / 'bucket_stats.csv', index=False)
    result = pd.concat(rows)
    result.to_csv(out / 'popularity_analysis.csv', index=False)
    print(result[result.method == 'lsh_64_2'].round(3).to_string(index=False))
    print('wrote', out / 'bucket_stats.csv', 'and', out / 'popularity_analysis.csv')


if __name__ == '__main__':
    main()
