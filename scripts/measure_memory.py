"""Peak and retained memory of each neighbour-search method (the proposal's memory-footprint metric).

Process RSS (src/timing.py) is process-wide and dominated by the loaded matrix, so it cannot separate the
methods. Here Python's tracemalloc counts only allocations made after tracing starts (numpy and scipy
arrays included), so the loaded matrix is excluded and each method is charged for what it builds.

    retained_mb = memory still held once the method is ready to answer queries
                  (exact: the transposed matrix; LSH: signatures + bucket index; popularity: the count vector)
    peak_mb     = highest traced memory while building AND answering --queries queries

    python -m scripts.measure_memory                      # all scales -> results/final/memory.csv
    python -m scripts.measure_memory --scales 10 --queries 50
"""
import argparse
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.exact_jaccard import exact_neighbors
from src.lsh import SETTINGS, LSHIndex
from src.minhash import minhash_signatures
from src.rescore import Rescorer

MB = 1024 * 1024


def traced(build, answer):
    """Run build() then answer(obj) under tracemalloc; return (retained_mb, peak_mb)."""
    tracemalloc.start()
    try:
        obj = build()
        retained = tracemalloc.get_traced_memory()[0]
        answer(obj)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return retained / MB, peak / MB


def measure_scale(item_user, queries, neighbors, seed):
    rows = []

    def add(method, retained, peak):
        rows.append({'method': method, 'retained_mb': retained, 'peak_mb': peak})

    add('popularity', *traced(lambda: np.diff(item_user.indptr).copy(), lambda counts: np.argsort(-counts)[:50]))

    def build_exact():
        return item_user.T.tocsr()

    def answer_exact(user_item):
        for q in queries:
            exact_neighbors(item_user, user_item, int(q), top_n=neighbors)
    add('exact_jaccard', *traced(build_exact, answer_exact))

    for b, r in SETTINGS:
        def build_lsh(b=b, r=r):
            sig = minhash_signatures(item_user, k=b * r, seed=seed)
            return sig, LSHIndex(sig, b, r), Rescorer(item_user)

        def answer_lsh(parts):
            _, index, rescorer = parts
            for q in queries:
                rescorer.neighbors(int(q), index.candidates(int(q)), neighbors)
        add(f'lsh_{b}_{r}', *traced(build_lsh, answer_lsh))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/processed')
    ap.add_argument('--out', default='results/final/memory.csv')
    ap.add_argument('--scales', type=int, nargs='+', default=[10, 30, 100])
    ap.add_argument('--queries', type=int, default=200, help='query items answered while tracing')
    ap.add_argument('--neighbors', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    data = Path(a.data)
    rng = np.random.default_rng(a.seed)
    rows = []
    for scale in a.scales:
        item_user = sparse.load_npz(data / f'item_user_{scale}.npz').tocsr()
        nonempty = np.flatnonzero(np.diff(item_user.indptr) > 0)
        queries = rng.choice(nonempty, size=min(a.queries, len(nonempty)), replace=False)
        for row in measure_scale(item_user, queries, a.neighbors, a.seed):
            rows.append({'scale': scale, **row})
            print(f"scale {scale:>3}%  {row['method']:<14} retained {row['retained_mb']:8.1f} MB  peak {row['peak_mb']:8.1f} MB")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out)


if __name__ == '__main__':
    main()
