import numpy as np
from scipy import sparse

P = 2**31 - 1
EMPTY = np.uint32(0xFFFFFFFF)


def hash_params(k=128, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, P, size=k, dtype=np.uint64)
    b = rng.integers(0, P, size=k, dtype=np.uint64)
    return a, b


def minhash_signatures(item_user, k=128, seed=0):
    m = sparse.csr_matrix(item_user)
    n_items, n_users = m.shape
    if n_users >= 2**31:
        raise ValueError('user index must be below 2**31')
    a, b = hash_params(k, seed)
    users = np.arange(n_users, dtype=np.uint64)
    sizes = np.diff(m.indptr)
    nonempty = np.flatnonzero(sizes > 0)
    sig = np.full((n_items, k), EMPTY, dtype=np.uint32)
    if len(nonempty) == 0:
        return sig
    starts = m.indptr[nonempty]
    for j in range(k):
        h = ((a[j] * users + b[j]) % np.uint64(P)).astype(np.uint32)
        sig[nonempty, j] = np.minimum.reduceat(h[m.indices], starts)
    return sig


def estimate_jaccard(sig, i, j):

    return (sig[i] == sig[j]).mean(axis=-1)


def exact_jaccard_pairs(item_user, i, j):
    m = sparse.csr_matrix(item_user, dtype=np.int32)
    size = np.diff(m.indptr)
    i, j = np.atleast_1d(i), np.atleast_1d(j)
    c = np.asarray(m[i].multiply(m[j]).sum(axis=1)).ravel()
    union = size[i] + size[j] - c
    return np.where(union > 0, c / np.maximum(union, 1), 0.0)
