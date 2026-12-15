"""Neighbourhood creation (paper Sections 4.2, 4.3.1 and 5).

* ``tfidf_category_scores`` / ``preferred_categories``  -> Eq. (5)
* ``plain_cosine_similarity``                           -> Eq. (4), no privacy
* ``secure_cosine_similarity``                          -> Algorithm 2
* ``build_neighbourhoods``                              -> threshold epsilon
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ._jit import njit


# --------------------------------------------------------------------- Eq. (5)
def tfidf_category_scores(L: np.ndarray, category_sizes: np.ndarray, n_items: int) -> np.ndarray:
    """TF-IDF(C) = S_C / S * log(m / m_C) for every user (rows) and category.

    L[u, C] = S_C  (visits of user u to category C),  S = sum_C S_C,
    m = number of POIs, m_C = number of POIs of category C.
    """
    S = L.sum(axis=1, keepdims=True)
    tf = np.divide(L, S, out=np.zeros_like(L), where=S > 0)
    idf = np.log(n_items / np.maximum(category_sizes, 1))
    return tf * idf[None, :]


def preferred_categories(L: np.ndarray, category_sizes: np.ndarray, n_items: int, n_pref: int) -> np.ndarray:
    """Boolean mask (n_users x n_categories): the ``n_pref`` categories with the
    highest TF-IDF score for each user.

    Only categories the user actually visited can be preferred, so a user who
    visited fewer than ``n_pref`` categories has fewer preferred ones (this is
    why the paper's Fig. 5 flattens for large l).
    """
    scores = tfidf_category_scores(L, category_sizes, n_items)
    n_users, n_cat = L.shape
    mask = np.zeros((n_users, n_cat), dtype=np.bool_)
    top = np.argsort(-scores, axis=1, kind="stable")[:, : min(n_pref, n_cat)]
    rows = np.repeat(np.arange(n_users), top.shape[1])
    mask[rows, top.ravel()] = True
    mask &= L > 0
    return mask


# --------------------------------------------------------------------- Eq. (4)
def plain_cosine_similarity(L: np.ndarray) -> np.ndarray:
    """W[u, u'] = cos(L_u, L_u') computed in the clear (reference)."""
    norm = np.linalg.norm(L, axis=1)
    X = np.divide(L, norm[:, None], out=np.zeros_like(L), where=norm[:, None] > 0)
    return X @ X.T


# ----------------------------------------------------------------- Algorithm 2
@njit(cache=True)
def _secure_protocol(L, s1, s2, norm, perms, W):
    """Phases II-IV of Algorithm 2 for every sender u and receiver u' > u.

    (The paper loops over all ordered pairs; the result is symmetric, so each
    unordered pair is run once with the lower index acting as sender.)
    """
    n, c = L.shape
    enc_u = np.empty(c)
    enc_v = np.empty(c)
    for u in range(n):                       # sender client (SC)
        perm = perms[u]                      # permutation order chosen by SC
        for v in range(u + 1, n):            # receiver client (RC)
            # Phase II: both sides exchange share1 and rebuild the "encrypted"
            # vectors  L*_u = L^u_s2 (.) L^v_s1 ,  L*_v = L^v_s2 (.) L^u_s1,
            # then rearrange them with the agreed permutation.
            for t in range(c):
                src = perm[t]
                enc_u[t] = s2[u, src] * s1[v, src]
                enc_v[t] = s2[v, src] * s1[u, src]
            # Phase III: the operator client only sees enc_u / enc_v and
            # returns their inner product.
            dot = 0.0
            for t in range(c):
                dot += enc_u[t] * enc_v[t]
            # Phase IV: SC and RC divide by the exchanged magnitudes.
            denom = norm[u] * norm[v]
            sim = dot / denom if denom > 0 else 0.0
            W[u, v] = sim
            W[v, u] = sim


def secure_cosine_similarity(L: np.ndarray, seed: int = 0) -> np.ndarray:
    """Decentralised shared cosine similarity (Algorithm 2).

    Phase I: every user splits L_u into two multiplicative shares,
    ``L_u = share1 (.) share2`` with share1 drawn from (0, 10).
    Phases II-IV are simulated message by message in ``_secure_protocol``.

    The returned matrix equals the plain cosine similarity up to floating
    point rounding (Eqs. 12-13); the protocol only changes *who sees what*.
    """
    rng = np.random.default_rng(seed)
    L = np.ascontiguousarray(L, dtype=np.float64)
    n, c = L.shape
    norm = np.linalg.norm(L, axis=1)
    s1 = rng.uniform(1e-3, 10.0, size=(n, c))          # non-zero random share1
    s2 = L / s1                                        # Eq. (10)
    perms = np.empty((n, c), dtype=np.int64)
    for u in range(n):
        perms[u] = rng.permutation(c)
    W = np.zeros((n, n), dtype=np.float64)
    _secure_protocol(L, s1, s2, norm, perms, W)
    np.fill_diagonal(W, np.where(norm > 0, 1.0, 0.0))
    return W


# --------------------------------------------------------------- neighbourhood
def build_neighbourhoods(W: np.ndarray, epsilon: float, tol: float = 1e-9
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR neighbour lists N_u = {u' != u : W[u, u'] >= epsilon}.

    Returns ``(ptr, idx, weight)`` with neighbours of u in
    ``idx[ptr[u]:ptr[u+1]]`` and their similarities in ``weight``.

    ``tol``: category vectors hold small integers, so a similarity of *exactly*
    epsilon is frequent (3-8 % of all links at epsilon = 0.5).  Without a
    tolerance, rounding noise (e.g. from the secret-sharing arithmetic) would
    decide at random whether such a link exists.
    """
    n = W.shape[0]
    keep = W >= epsilon - tol
    keep[np.arange(n), np.arange(n)] = False
    ptr = np.zeros(n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(keep.sum(axis=1))
    rows, cols = np.nonzero(keep)            # row-major => already grouped by u
    return ptr, cols.astype(np.int32), W[rows, cols].astype(np.float32)
