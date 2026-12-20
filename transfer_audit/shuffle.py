"""Folds, anchors and shuffles. All of them are determined by the strings passed to `seed_from`."""
import hashlib

import numpy as np


def seed_from(text):
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


def rng_from(text):
    return np.random.Generator(np.random.PCG64(seed_from(text)))


def hash_folds(names, prefix, n_folds=5):
    """Balanced folds: sort the names by the hash of prefix + name and deal them out in turn."""
    order = sorted(range(len(names)),
                   key=lambda i: (hashlib.sha256((prefix + names[i]).encode("utf-8")).digest(), names[i]))
    folds = np.empty(len(names), dtype=int)
    folds[order] = np.arange(len(names)) % n_folds
    return folds


def strength_strata(x_anchor, n_strata=10):
    """Groups of anchors with similar source response strength (root mean square over genes)."""
    strength = np.sqrt(np.mean(np.asarray(x_anchor, dtype=float) ** 2, axis=1))
    return np.array_split(np.argsort(strength, kind="stable"), min(n_strata, len(strength) // 2))


def derangements(groups, n_maps, rng):
    """Uniform permutations without fixed points within each group, shape (n_maps, n_anchors).

    maps[m, s] is the anchor whose destination response is paired with the source response of s.
    """
    groups = [np.asarray(g) for g in groups]
    maps = np.empty((n_maps, sum(len(g) for g in groups)), dtype=int)
    for m in range(n_maps):
        for g in groups:
            while True:
                proposal = g[rng.permutation(len(g))]
                if np.all(proposal != g):
                    break
            maps[m, g] = proposal
    return maps
