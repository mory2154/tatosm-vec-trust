"""TWIK: Trust-Weighted IoV K-means, and the TWK-means variant of Kong et al.

Weighted K-means minimises  sum_j sum_a w_a (x_ja - c_ka)^2, which is plain
K-means on features scaled by sqrt(w_a); centroids are therefore the ordinary
means of the members (Lloyd's algorithm keeps its monotone-descent and
finite-convergence properties).  Initialisation uses k-means++.
"""
from __future__ import annotations
import numpy as np


def weighted_kmeans(X, w, k, rng, iters=20):
    """X: [n, d] features in [0,1]; w: [d] weights. Returns labels, centers."""
    n = X.shape[0]
    k = max(1, min(k, n))
    Z = X * np.sqrt(w)[None, :]
    # k-means++ seeding
    centers = [Z[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((Z[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), 1)
        p = d2 / d2.sum() if d2.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(Z[rng.choice(n, p=p)])
    C = np.array(centers)
    labels = np.zeros(n, int)
    for it in range(iters):
        d2 = ((Z[:, None, :] - C[None]) ** 2).sum(-1)
        new = d2.argmin(1)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            m = labels == c
            if m.any():
                C[c] = Z[m].mean(0)
    return labels, C / np.sqrt(w)[None, :]


def twik_select(feat, desir_sign, w, trust, cores, n_tasks, cfg, rng,
                threshold=True, reach=None):
    """Cluster candidate servers and keep the best clusters.

    feat       [n, d] normalised features in [0,1]
    desir_sign [d]    +1 if larger is better, -1 if smaller is better
    w          [d]    TWIK weights
    trust      [n]    broker trust of each server (for the exclusion rule)
    cores      [n]    remaining capacity (tasks) of each server
    reach      [n_tasks, n] optional V2V reachability; clusters are added in
               score order until (a) capacity >= 1.5 n_tasks and (b) every
               task that can reach a non-excluded server has at least one
               reachable server in D (cluster-ordered candidate expansion).
    Returns the boolean mask of selected servers (candidate set D).
    """
    n = feat.shape[0]
    keep = np.ones(n, bool)
    if threshold:
        keep &= trust >= cfg.trust_threshold
    idx = np.flatnonzero(keep & (cores > 0))
    sel = np.zeros(n, bool)
    if len(idx) == 0:
        return sel
    if len(idx) <= cfg.twik_k:
        sel[idx] = True
        return sel
    labels, C = weighted_kmeans(feat[idx], w, cfg.twik_k, rng, cfg.twik_iters)
    # cluster desirability score: weighted, signed centroid value
    oriented = np.where(desir_sign > 0, C, 1.0 - C)
    score = (oriented * w[None, :]).sum(1) / w.sum()
    need = int(np.ceil(1.5 * n_tasks))
    have = 0
    if reach is not None:
        eligible = np.zeros(n, bool); eligible[idx] = True
        coverable = (reach & eligible[None, :]).any(1)
    for c in np.argsort(-score):
        members = idx[labels == c]
        if len(members) == 0:
            continue
        sel[members] = True
        have += int(cores[members].sum())
        covered = True if reach is None else \
            bool(((reach & sel[None, :]).any(1) | ~coverable).all())
        if have >= need and covered:
            break
    return sel
