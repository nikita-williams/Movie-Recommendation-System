import numpy as np

SETTINGS = [(64, 2), (32, 4), (16, 8), (8, 16)]


def theoretical_probability(s, b, r):
    s = np.asarray(s, dtype=float)
    return 1.0 - (1.0 - s**r) ** b


def threshold(b, r):

    return (1.0 / b) ** (1.0 / r)


class LSHIndex:

    def __init__(self, sig, b, r):
        n_items, k = sig.shape
        if b * r != k:
            raise ValueError(f'b*r must equal the signature length ({b}*{r} != {k})')
        self.b, self.r, self.n_items = b, r, n_items
        valid = np.any(sig != np.uint32(0xFFFFFFFF), axis=1)
        self.valid = valid
        valid_idx = np.flatnonzero(valid)
        self.bucket_of = np.full((b, n_items), -1, dtype=np.int32)
        self.order, self.starts = [], []
        for band in range(b):
            block = np.ascontiguousarray(sig[valid_idx, band * r:(band + 1) * r])
            as_rows = block.view(np.dtype((np.void, block.dtype.itemsize * r))).ravel()
            _, inverse = np.unique(as_rows, return_inverse=True)
            inverse = inverse.ravel().astype(np.int32)
            self.bucket_of[band, valid_idx] = inverse
            srt = np.argsort(inverse, kind='stable')
            counts = np.bincount(inverse)
            self.order.append(valid_idx[srt].astype(np.int32))
            self.starts.append(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))

    def candidates(self, item):
        mark = np.zeros(self.n_items, dtype=bool)
        for band in range(self.b):
            bucket = self.bucket_of[band, item]
            if bucket < 0:
                continue
            s = self.starts[band]
            mark[self.order[band][s[bucket]:s[bucket + 1]]] = True
        mark[item] = False
        return np.flatnonzero(mark).astype(np.int32)

    def is_candidate(self, i, j):
        bi, bj = self.bucket_of[:, i], self.bucket_of[:, j]
        return np.any((bi == bj) & (bi >= 0), axis=0)

    def nbytes(self):
        return int(self.bucket_of.nbytes + sum(o.nbytes for o in self.order) + sum(s.nbytes for s in self.starts))

    def save(self, path):
        arrays = {'bucket_of': self.bucket_of, 'b': self.b, 'r': self.r}
        for band in range(self.b):
            arrays[f'order_{band}'], arrays[f'starts_{band}'] = self.order[band], self.starts[band]
        np.savez_compressed(path, **arrays)
