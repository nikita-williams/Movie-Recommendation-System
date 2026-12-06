import numpy as np


def candidate_sets(index, query_ids):
    return [index.candidates(int(q)) for q in query_ids]


def candidate_sizes(cands):
    return np.array([len(c) for c in cands], dtype=np.int64)


def candidate_recall(cand, true_ids):
    true_ids = np.asarray(true_ids)
    true_ids = true_ids[true_ids >= 0]
    if len(true_ids) == 0:
        return float('nan')
    return float(np.isin(true_ids, cand).sum() / len(true_ids))
