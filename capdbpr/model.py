"""CA-PDBPR: category-aware privacy-preserving decentralised BPR.

Gao, Yu, Chen, Cao.  Applied Intelligence 54 (2024) 5216-5234.

This file implements Algorithm 1 of the paper as a faithful single-machine
simulation of the decentralised protocol (the paper's own experiments are run
the same way, "on a single PC").

State kept *per user* u (nothing is shared except item gradients):

    U[u]        in R^k        user latent factor          (never leaves u)
    V[:, u, :]  in R^{m x k}  u's private copy of the item latent factors
    B[:, u]     in R^m        u's private copy of the item biases

The item tensor is stored item-major, ``V[item, user, factor]``: one share step
updates the same item for many neighbours, which is then a sweep over one
contiguous slab instead of jumps through a multi-GB array.

Things the paper does not specify, and what is done here (all are constructor
arguments):

* initialisation of U, V, B                       -> ``init`` / ``init_scale``
                                                     (default N(0, 0.01^2), the
                                                     best F1 on Solna among the
                                                     variants tried; see README)
* which copy supplies the L2 term of a *shared*
  gradient                                        -> ``share_reg``, see below
* whether a user is its own neighbour             -> no (it already updates locally)
* users with no unvisited POI in a preferred
  category (I+_up empty)                          -> fall back to the single
                                                     BPR pair  i > j
* the ablation "PDBPR" (Section 7.3)              -> ``two_pair=False``: same
  category-based neighbourhoods, but one pair i > j with j drawn from all
  unvisited POIs

``share_reg`` -- the one place where the literal text does not work
-------------------------------------------------------------------
Eq. (6) contains the L2 term (``alpha_v * V^u_i``) and Eq. (8) sends that
gradient, scaled by W[u,u'], to every neighbour.  Read literally, a neighbour
is therefore shrunk with the *sender's* copy of the item factor:
``V <- V - eta*alpha_v * W_thr V`` over the users.  The thresholded similarity
matrix W_thr is not positive semi-definite (smallest eigenvalue -11.5 on
Solna, -35.8 on Atlanta), so this recursion grows exponentially: with the
paper's hyper-parameters the loss explodes after ~10 epochs on every city but
Solna.  The paper reports smooth convergence (Fig. 6), so its code cannot be
doing exactly that.

* ``share_reg="receiver"`` (default): the likelihood part of the gradient is
  shared and the neighbour adds the L2 term of *its own* copy -- consistent
  with the objective r(Theta), which penalises each user's own parameters.
  Converges.
* ``share_reg="sender"``: literal Eqs. (6)+(8).  Diverges on large neighbourhoods.
* ``share_reg="none"``: only the likelihood part is shared.  Converges.
"""
from __future__ import annotations

import os
import tempfile
from typing import Optional

import numpy as np

from ._jit import njit
from .base import BaseRecommender, EpochCallback
from .data import POIDataset
from .similarity import (
    build_neighbourhoods,
    plain_cosine_similarity,
    preferred_categories,
    secure_cosine_similarity,
)

TWO_PAIR = 0     # i > p  and  p > j       (CA-PDBPR)
SINGLE_PAIR = 1  # i > j                   (PDBPR / fallback)

# who supplies the L2 term of a gradient that is shared with a neighbour
REG_SENDER = 0    # literal Eqs. (6)+(8): the sender's  alpha_v * V^u_i  travels with the gradient
REG_RECEIVER = 1  # the neighbour regularises its own copy:  alpha_v * V^u'_i
REG_NONE = 2      # only the likelihood part is shared
SHARE_REG = {"sender": REG_SENDER, "receiver": REG_RECEIVER, "none": REG_NONE}


# =============================================================== numba kernels
@njit(cache=True)
def _visited(vis_ptr, vis_idx, u, item):
    """Binary search: did user u visit ``item`` in the training data?"""
    lo = vis_ptr[u]
    hi = vis_ptr[u + 1]
    while lo < hi:
        mid = (lo + hi) >> 1
        if vis_idx[mid] < item:
            lo = mid + 1
        else:
            hi = mid
    return lo < vis_ptr[u + 1] and vis_idx[lo] == item


@njit(cache=True)
def _sample_p(rng, u, exclude, upref_ptr, upref_cat, upref_total, cat_ptr, cat_items, vis_ptr, vis_idx):
    """Uniform draw from I+_up: unvisited POIs in u's preferred categories."""
    while True:
        r = rng.integers(0, upref_total[u])
        item = -1
        for t in range(upref_ptr[u], upref_ptr[u + 1]):
            c = upref_cat[t]
            size = cat_ptr[c + 1] - cat_ptr[c]
            if r < size:
                item = cat_items[cat_ptr[c] + r]
                break
            r -= size
        if item != exclude and not _visited(vis_ptr, vis_idx, u, item):
            return item


@njit(cache=True)
def _sample_j(rng, u, exclude, n_items, item_cat, pref_mask, vis_ptr, vis_idx):
    """Uniform draw from I-_uj: unvisited POIs in u's less preferred categories."""
    while True:
        item = rng.integers(0, n_items)
        if pref_mask[u, item_cat[item]] or item == exclude:
            continue
        if not _visited(vis_ptr, vis_idx, u, item):
            return item


@njit(cache=True)
def _sample_unvisited(rng, u, exclude, n_items, vis_ptr, vis_idx):
    """Uniform draw from I-_u (classic BPR negative)."""
    while True:
        item = rng.integers(0, n_items)
        if item != exclude and not _visited(vis_ptr, vis_idx, u, item):
            return item


@njit(cache=True)
def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    e = np.exp(x)
    return e / (1.0 + e)


@njit(cache=True)
def _softplus(x):
    """ln(1 + e^x) = -ln sigma(-x), numerically stable."""
    if x > 0:
        return x + np.log1p(np.exp(-x))
    return np.log1p(np.exp(x))


@njit(cache=True)
def _score(U, V, B, u, item):
    s = B[item, u]
    for f in range(U.shape[1]):
        s += U[u, f] * V[item, u, f]
    return s


@njit(cache=True)
def _share(V, B, item, g, gb, lr, alpha_v, beta_v, share_reg, nbr_ptr, nbr_idx, nbr_w, u):
    """Share phase, Eqs. (8)-(9): every neighbour u' applies W[u,u'] * gradient
    to its own copy of the item factor / bias.

    ``g`` / ``gb`` hold the gradient the sender transmits.  With
    ``share_reg == REG_RECEIVER`` they contain only the likelihood part and the
    neighbour adds the L2 term of *its own* copy; otherwise they are applied as
    they are (REG_SENDER: sender's L2 term included, REG_NONE: no L2 term).
    """
    k = g.shape[0]
    if share_reg == REG_RECEIVER:
        for t in range(nbr_ptr[u], nbr_ptr[u + 1]):
            v = nbr_idx[t]
            w = lr * nbr_w[t]
            for f in range(k):
                V[item, v, f] -= w * (g[f] + alpha_v * V[item, v, f])
            B[item, v] -= w * (gb + beta_v * B[item, v])
    else:
        for t in range(nbr_ptr[u], nbr_ptr[u + 1]):
            v = nbr_idx[t]
            w = lr * nbr_w[t]
            for f in range(k):
                V[item, v, f] -= w * g[f]
            B[item, v] -= w * gb


@njit(cache=True)
def _train_epoch(rng, order, tr_u, tr_i, U, V, B,
                 nbr_ptr, nbr_idx, nbr_w, mode,
                 upref_ptr, upref_cat, upref_total, cat_ptr, cat_items,
                 item_cat, pref_mask, vis_ptr, vis_idx,
                 lr, alpha_u, alpha_v, beta_v, share_reg):
    """One pass over the shuffled training data (Algorithm 1, lines 12-21).

    Returns the summed pairwise negative log-likelihood seen during the pass.
    """
    n_items = V.shape[0]
    k = U.shape[1]
    gi = np.empty(k, dtype=np.float32)
    gp = np.empty(k, dtype=np.float32)
    gj = np.empty(k, dtype=np.float32)
    loss = 0.0
    for s in range(order.shape[0]):
        u = tr_u[order[s]]
        i = tr_i[order[s]]

        if mode[u] == TWO_PAIR:
            # ---- lines 13-14: draw p from I+_up and j from I-_uj
            p = _sample_p(rng, u, -1, upref_ptr, upref_cat, upref_total, cat_ptr, cat_items, vis_ptr, vis_idx)
            j = _sample_j(rng, u, -1, n_items, item_cat, pref_mask, vis_ptr, vis_idx)
            x_ui = _score(U, V, B, u, i)
            x_up = _score(U, V, B, u, p)
            x_uj = _score(U, V, B, u, j)
            s1 = _sigmoid(-(x_ui - x_up))      # sigma(-(x_ui - x_up))
            s2 = _sigmoid(-(x_up - x_uj))      # sigma(-(x_up - x_uj))
            loss += _softplus(-(x_ui - x_up)) + _softplus(-(x_up - x_uj))

            # ---- line 15: gradients, Eq. (6); line 16: local update, Eq. (7)
            for f in range(k):
                uf = U[u, f]
                vi = V[i, u, f]
                vp = V[p, u, f]
                vj = V[j, u, f]
                # full gradients of Eq. (6) = likelihood part + L2 part
                gi[f] = -s1 * uf + alpha_v * vi
                gp[f] = (s1 - s2) * uf + alpha_v * vp
                gj[f] = s2 * uf + alpha_v * vj
                U[u, f] = uf - lr * (-s1 * (vi - vp) - s2 * (vp - vj) + alpha_u * uf)
                V[i, u, f] = vi - lr * gi[f]
                V[p, u, f] = vp - lr * gp[f]
                V[j, u, f] = vj - lr * gj[f]
                if share_reg != REG_SENDER:      # transmit the likelihood part only
                    gi[f] = -s1 * uf
                    gp[f] = (s1 - s2) * uf
                    gj[f] = s2 * uf
            gbi = -s1 + beta_v * B[i, u]
            gbp = (s1 - s2) + beta_v * B[p, u]
            gbj = s2 + beta_v * B[j, u]
            B[i, u] -= lr * gbi
            B[p, u] -= lr * gbp
            B[j, u] -= lr * gbj
            if share_reg != REG_SENDER:
                gbi = -s1
                gbp = s1 - s2
                gbj = s2

            # ---- lines 17-20: send the three item gradients to the neighbours
            _share(V, B, i, gi, gbi, lr, alpha_v, beta_v, share_reg, nbr_ptr, nbr_idx, nbr_w, u)
            _share(V, B, p, gp, gbp, lr, alpha_v, beta_v, share_reg, nbr_ptr, nbr_idx, nbr_w, u)
            _share(V, B, j, gj, gbj, lr, alpha_v, beta_v, share_reg, nbr_ptr, nbr_idx, nbr_w, u)
        else:
            # ---- single pair i > j (PDBPR ablation, or I+_up / I-_uj empty)
            j = _sample_unvisited(rng, u, -1, n_items, vis_ptr, vis_idx)
            x_ui = _score(U, V, B, u, i)
            x_uj = _score(U, V, B, u, j)
            s1 = _sigmoid(-(x_ui - x_uj))
            loss += _softplus(-(x_ui - x_uj))
            for f in range(k):
                uf = U[u, f]
                vi = V[i, u, f]
                vj = V[j, u, f]
                gi[f] = -s1 * uf + alpha_v * vi
                gj[f] = s1 * uf + alpha_v * vj
                U[u, f] = uf - lr * (-s1 * (vi - vj) + alpha_u * uf)
                V[i, u, f] = vi - lr * gi[f]
                V[j, u, f] = vj - lr * gj[f]
                if share_reg != REG_SENDER:
                    gi[f] = -s1 * uf
                    gj[f] = s1 * uf
            gbi = -s1 + beta_v * B[i, u]
            gbj = s1 + beta_v * B[j, u]
            B[i, u] -= lr * gbi
            B[j, u] -= lr * gbj
            if share_reg != REG_SENDER:
                gbi = -s1
                gbj = s1
            _share(V, B, i, gi, gbi, lr, alpha_v, beta_v, share_reg, nbr_ptr, nbr_idx, nbr_w, u)
            _share(V, B, j, gj, gbj, lr, alpha_v, beta_v, share_reg, nbr_ptr, nbr_idx, nbr_w, u)
    return loss


@njit(cache=True)
def _sample_triples(rng, users, items, mode,
                    upref_ptr, upref_cat, upref_total, cat_ptr, cat_items,
                    item_cat, pref_mask, vis_ptr, vis_idx, n_items):
    """Fixed (p, j) companions for a list of (user, item) pairs (loss evaluation)."""
    n = users.shape[0]
    P = np.empty(n, dtype=np.int32)
    J = np.empty(n, dtype=np.int32)
    for s in range(n):
        u = users[s]
        i = items[s]
        if mode[u] == TWO_PAIR:
            P[s] = _sample_p(rng, u, i, upref_ptr, upref_cat, upref_total, cat_ptr, cat_items, vis_ptr, vis_idx)
            J[s] = _sample_j(rng, u, i, n_items, item_cat, pref_mask, vis_ptr, vis_idx)
        else:
            P[s] = -1
            J[s] = _sample_unvisited(rng, u, i, n_items, vis_ptr, vis_idx)
    return P, J


@njit(cache=True)
def _pairwise_loss(users, items, P, J, U, V, B):
    """Sum of -ln sigma(x_ui - x_up) - ln sigma(x_up - x_uj) (or the single
    pair when P == -1), every score computed with the user's own parameters."""
    loss = 0.0
    for s in range(users.shape[0]):
        u = users[s]
        x_ui = _score(U, V, B, u, items[s])
        x_uj = _score(U, V, B, u, J[s])
        if P[s] >= 0:
            x_up = _score(U, V, B, u, P[s])
            loss += _softplus(-(x_ui - x_up)) + _softplus(-(x_up - x_uj))
        else:
            loss += _softplus(-(x_ui - x_uj))
    return loss


@njit(cache=True)
def _predict(users, U, V, B, out):
    n_items = V.shape[0]
    k = U.shape[1]
    for r in range(users.shape[0]):
        u = users[r]
        for i in range(n_items):
            s = B[i, u]
            for f in range(k):
                s += U[u, f] * V[i, u, f]
            out[r, i] = s


# ======================================================================= model
class CAPDBPR(BaseRecommender):
    """CA-PDBPR (``two_pair=True``) and its ablation PDBPR (``two_pair=False``).

    Parameters (paper symbol / paper value)
    ---------------------------------------
    k           latent dimension                      (k = 10)
    epochs      maximum iterations                    (T = 100)
    lr          learning rate                         (eta = 0.05)
    alpha_u, alpha_v, beta_v   L2 regularisers        (0.1 each)
    epsilon     neighbour similarity threshold        (epsilon = 0.5)
    n_pref      number of preferred categories        (l = 5)
    two_pair    two partial orders i>p, p>j (CA-PDBPR) or one i>j (PDBPR)
    secure_similarity   run Algorithm 2 (secret sharing) instead of the plain
                cosine; both give the same W
    share_reg   "receiver" (default) | "sender" (literal Eq. 8) | "none";
                see the module docstring
    init, init_scale    "normal": N(0, init_scale^2);  "uniform": U(0, init_scale)
    memmap_dir  if set, the n x m x k tensor lives in a file there instead of RAM
    """

    def __init__(self, k: int = 10, epochs: int = 100, lr: float = 0.05,
                 alpha_u: float = 0.1, alpha_v: float = 0.1, beta_v: float = 0.1,
                 epsilon: float = 0.5, n_pref: int = 5, two_pair: bool = True,
                 secure_similarity: bool = True, share_reg: str = "receiver",
                 init: str = "normal", init_scale: float = 0.01,
                 seed: int = 0, memmap_dir: Optional[str] = None, verbose: bool = False):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.alpha_u, self.alpha_v, self.beta_v = alpha_u, alpha_v, beta_v
        self.epsilon, self.n_pref, self.two_pair = epsilon, n_pref, two_pair
        self.secure_similarity = secure_similarity
        if share_reg not in SHARE_REG:
            raise ValueError(f"share_reg must be one of {sorted(SHARE_REG)}")
        self.share_reg = share_reg
        self.init, self.init_scale = init, init_scale
        self.seed, self.memmap_dir, self.verbose = seed, memmap_dir, verbose
        self.name = "CA-PDBPR" if two_pair else "PDBPR"
        self.history: list = []

    # ------------------------------------------------- Algorithm 1, lines 1-9
    def _prepare(self, data: POIDataset) -> None:
        n, m = data.n_users, data.n_items
        self.n_users, self.n_items = n, m
        self._vis_ptr, self._vis_idx = data.train_csr()
        self._item_cat = data.item_category.astype(np.int32)

        # --- category preference vector L_u and preferred categories (Eq. 5)
        L = data.category_visit_matrix()
        cat_sizes = data.category_sizes()
        pref = preferred_categories(L, cat_sizes, m, self.n_pref)
        self._pref_mask = pref
        self._upref_ptr = np.zeros(n + 1, dtype=np.int64)
        self._upref_ptr[1:] = np.cumsum(pref.sum(axis=1))
        self._upref_cat = np.nonzero(pref)[1].astype(np.int32)
        self._upref_total = (pref * cat_sizes[None, :]).sum(axis=1).astype(np.int64)

        order = np.argsort(self._item_cat, kind="stable")
        self._cat_items = order.astype(np.int32)
        self._cat_ptr = np.zeros(data.n_categories + 1, dtype=np.int64)
        self._cat_ptr[1:] = np.cumsum(cat_sizes)

        # --- sizes of I+_up and I-_uj, to know which users can form two pairs
        n_visited = np.diff(self._vis_ptr)
        visited_pref = np.zeros(n, dtype=np.int64)
        np.add.at(visited_pref, data.train_users,
                  pref[data.train_users, self._item_cat[data.train_items]].astype(np.int64))
        n_up = self._upref_total - visited_pref
        n_uj = m - n_visited - n_up
        self._mode = np.full(n, SINGLE_PAIR, dtype=np.int8)
        if self.two_pair:
            self._mode[(n_up > 0) & (n_uj > 0)] = TWO_PAIR

        # --- neighbourhood creation (Section 4.2 / Algorithm 2)
        if self.secure_similarity:
            W = secure_cosine_similarity(L, seed=self.seed)
        else:
            W = plain_cosine_similarity(L)
        self._nbr_ptr, self._nbr_idx, self._nbr_w = build_neighbourhoods(W, self.epsilon)
        self.n_neighbours = np.diff(self._nbr_ptr)

    # ---------------------------------------------------- Algorithm 1, line 2
    def _init_params(self) -> None:
        n, m, k = self.n_users, self.n_items, self.k
        rng = np.random.default_rng(self.seed)

        def draw(shape):
            if self.init == "uniform":
                return (rng.random(shape, dtype=np.float32) * np.float32(self.init_scale))
            if self.init == "normal":
                return rng.standard_normal(shape, dtype=np.float32) * np.float32(self.init_scale)
            raise ValueError(f"unknown init {self.init!r}")

        self.U = draw((n, k))
        if self.memmap_dir:
            os.makedirs(self.memmap_dir, exist_ok=True)
            fd, self._memmap_path = tempfile.mkstemp(suffix=".V", dir=self.memmap_dir)
            os.close(fd)
            self.V = np.memmap(self._memmap_path, dtype=np.float32, mode="w+", shape=(m, n, k))
        else:
            self.V = np.empty((m, n, k), dtype=np.float32)
        step = max(1, (8 << 20) // (n * k))          # fill ~32 MB at a time
        for start in range(0, m, step):
            stop = min(m, start + step)
            self.V[start:stop] = draw((stop - start, n, k))
        self.B = draw((m, n))

    # -------------------------------------------------------------------- fit
    def setup(self, data: POIDataset) -> "CAPDBPR":
        """Algorithm 1, lines 1-9: neighbourhoods, preferred categories, initial parameters."""
        self._prepare(data)
        self._init_params()
        self.history = []
        self._tr_u = np.ascontiguousarray(data.train_users, dtype=np.int32)
        self._tr_i = np.ascontiguousarray(data.train_items, dtype=np.int32)
        self._rng = np.random.default_rng(self.seed + 1)
        return self

    def run_epoch(self) -> float:
        """Algorithm 1, lines 11-21: one shuffled pass over the training data.
        Returns the summed pairwise negative log-likelihood seen during the pass."""
        order = self._rng.permutation(self._tr_u.shape[0])           # line 11: shuffle
        return float(_train_epoch(
            self._rng, order, self._tr_u, self._tr_i, self.U, self.V, self.B,
            self._nbr_ptr, self._nbr_idx, self._nbr_w, self._mode,
            self._upref_ptr, self._upref_cat, self._upref_total,
            self._cat_ptr, self._cat_items, self._item_cat, self._pref_mask,
            self._vis_ptr, self._vis_idx,
            np.float32(self.lr), np.float32(self.alpha_u),
            np.float32(self.alpha_v), np.float32(self.beta_v), SHARE_REG[self.share_reg]))

    # -------------------------------------------------------------------- fit
    def fit(self, data: POIDataset, epoch_callback: Optional[EpochCallback] = None) -> "CAPDBPR":
        self.setup(data)
        # communication per epoch: every training record sends 3 (two-pair) or 2
        # (single-pair) item gradients of k+1 scalars to each neighbour of its user
        per_record = np.where(self._mode[self._tr_u] == TWO_PAIR, 3, 2) * self.n_neighbours[self._tr_u]
        messages_per_epoch = int(per_record.sum())
        for epoch in range(1, self.epochs + 1):
            loss = self.run_epoch()
            info = {"train_loss": loss, "messages": epoch * messages_per_epoch,
                    "scalars_sent": epoch * messages_per_epoch * (self.k + 1)}
            self.history.append(info)
            if self.verbose:
                print(f"[{self.name}] epoch {epoch:3d}  train loss {loss:.1f}", flush=True)
            if epoch_callback is not None:
                epoch_callback(epoch, self, info)
        return self

    # ---------------------------------------------------------------- predict
    def predict(self, users: np.ndarray) -> np.ndarray:
        """x_ui = (U^u)^T V^u_i + b^u_i for every POI, with u's own parameters."""
        users = np.ascontiguousarray(users, dtype=np.int64)
        out = np.empty((users.shape[0], self.n_items), dtype=np.float32)
        _predict(users, self.U, self.V, self.B, out)
        return out

    # ------------------------------------------------------------------- loss
    def loss(self, users: np.ndarray, items: np.ndarray, seed: int = 12345) -> float:
        """Pairwise negative log-likelihood (the data term of the paper's
        objective) on the given (user, POI) pairs.  The companion POIs p and j
        are drawn with a fixed seed, so successive calls are comparable."""
        users = np.ascontiguousarray(users, dtype=np.int32)
        items = np.ascontiguousarray(items, dtype=np.int32)
        P, J = _sample_triples(
            np.random.default_rng(seed), users, items, self._mode, self._upref_ptr, self._upref_cat,
            self._upref_total, self._cat_ptr, self._cat_items, self._item_cat, self._pref_mask,
            self._vis_ptr, self._vis_idx, self.n_items)
        return float(_pairwise_loss(users, items, P, J, self.U, self.V, self.B))

    def close(self) -> None:
        """Release the tensor (and delete the backing file when memory-mapped)."""
        path = getattr(self, "_memmap_path", None)
        self.V = None
        self.B = None
        if path and os.path.exists(path):
            os.remove(path)
