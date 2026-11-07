"""Duplicate detection: exact (md5), perceptual hash, and embedding similarity.

Near-duplicate search is a chunked all-pairs similarity matmul in numpy. At our
scale (~100k items) this is seconds for 64-bit pHash and about a minute for
512-d SSCD embeddings, so no FAISS index is needed.
"""

from __future__ import annotations

import numpy as np


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def phash_bits(hex_hashes):
    """Hex pHash strings -> (N, 64) float32 matrix of +-1."""
    n_bits = len(hex_hashes[0]) * 4 if hex_hashes else 64
    out = np.empty((len(hex_hashes), n_bits), dtype=np.float32)
    for i, h in enumerate(hex_hashes):
        bits = bin(int(h, 16))[2:].zfill(n_bits)
        out[i] = np.frombuffer(bits.encode(), dtype=np.uint8) - ord("0")
    return out * 2.0 - 1.0


def similar_pairs(x, threshold, chunk=1024):
    """All (i, j), i < j, with x[i].x[j] >= threshold. x: (N, D) float32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    pairs = []
    for s in range(0, len(x), chunk):
        sims = x[s:s + chunk] @ x.T
        ii, jj = np.nonzero(sims >= threshold)
        ii = ii + s
        keep = jj > ii
        pairs.extend(zip(ii[keep].tolist(), jj[keep].tolist()))
    return pairs


def phash_pairs(hex_hashes, max_hamming):
    """Pairs whose pHash Hamming distance <= max_hamming.
    For +-1 vectors, dot = n_bits - 2 * hamming."""
    if len(hex_hashes) < 2:
        return []
    bits = phash_bits(hex_hashes)
    return similar_pairs(bits, bits.shape[1] - 2 * max_hamming - 0.5)


def cluster_keep(n, pairs, rank):
    """Group items connected by pairs; keep the best of each group.

    rank: list of sortable keys, higher is better. Returns (keep_indices,
    dup_of) where dup_of maps a dropped index to the kept index of its group."""
    uf = UnionFind(n)
    for a, b in pairs:
        uf.union(a, b)
    groups = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    keep, dup_of = [], {}
    for members in groups.values():
        best = max(members, key=lambda i: (rank[i], -i))
        keep.append(best)
        for m in members:
            if m != best:
                dup_of[m] = best
    return sorted(keep), dup_of


def exact_groups(keys):
    """Pairs linking items with identical keys (e.g. md5)."""
    first, pairs = {}, []
    for i, k in enumerate(keys):
        if k in first:
            pairs.append((first[k], i))
        else:
            first[k] = i
    return pairs
