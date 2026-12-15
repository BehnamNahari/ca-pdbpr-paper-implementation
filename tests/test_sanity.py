"""Correctness checks.  Run:  .venv/bin/python -m tests.test_sanity"""
from __future__ import annotations

import numpy as np

from capdbpr import CAPDBPR, CITIES, POIDataset, evaluate, load_city
from capdbpr.base import BaseRecommender
from capdbpr.similarity import (build_neighbourhoods, plain_cosine_similarity,
                                preferred_categories, secure_cosine_similarity)

# Table 4 of the paper: n, m, c, visit counts
TABLE4 = {
    "Atlanta": (2005, 4834, 219, 25167),
    "Chicago": (2805, 4997, 222, 38007),
    "Solna": (868, 961, 97, 4521),
    "Vegas": (2563, 4993, 219, 33617),
    "SanFrancisco": (5422, 11476, 269, 106929),
}


def test_datasets_match_table4():
    for city in CITIES:
        d = load_city(city)
        n, m, c, visits = TABLE4[city]
        assert (d.n_users, d.n_items, d.n_categories) == (n, m, c), (city, d.summary())
        assert abs(d.n_train + d.n_test - visits) <= 1, (city, d.summary())   # Atlanta: 25166 rows
        # every user is in both splits, no (user, POI) pair is in both
        assert len(np.unique(d.train_users)) == n and len(np.unique(d.test_users)) == n
        tr = set(zip(d.train_users.tolist(), d.train_items.tolist()))
        te = set(zip(d.test_users.tolist(), d.test_items.tolist()))
        assert not (tr & te)
        print(f"  {city:13s} {d.summary()}")


def test_secure_similarity_equals_plain_cosine():
    d = load_city("Solna")
    L = d.category_visit_matrix()
    W_plain = plain_cosine_similarity(L)
    W_secure = secure_cosine_similarity(L, seed=3)
    err = np.abs(W_plain - W_secure).max()
    assert err < 1e-9, err
    # ... and therefore exactly the same neighbourhoods, also at epsilon = 0.5
    # where thousands of pairs have a similarity of exactly 0.5
    a = build_neighbourhoods(W_plain, 0.5)
    b = build_neighbourhoods(W_secure, 0.5)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    a = a[0]
    print(f"  max |W_secure - W_plain| = {err:.2e}; mean neighbours at eps=0.5: {np.diff(a).mean():.1f}")


def test_preferred_categories():
    L = np.array([[10.0, 1.0, 0.0, 3.0], [0.0, 0.0, 0.0, 2.0]])
    sizes = np.array([2, 2, 2, 2])
    mask = preferred_categories(L, sizes, 8, n_pref=2)
    assert mask.tolist() == [[True, False, False, True], [False, False, False, True]]


def _toy(seed=0) -> POIDataset:
    rng = np.random.default_rng(seed)
    n, m, c = 6, 40, 5
    cat = rng.integers(0, c, m).astype(np.int32)
    cat[:c] = np.arange(c)
    pairs = set()
    while len(pairs) < 30:
        pairs.add((int(rng.integers(n)), int(rng.integers(m))))
    pairs = np.array(sorted(pairs))
    tr, te = pairs[:24], pairs[24:]
    return POIDataset("toy", n, m, c, tr[:, 0].astype(np.int32), tr[:, 1].astype(np.int32),
                      np.ones(len(tr)), te[:, 0].astype(np.int32), te[:, 1].astype(np.int32),
                      np.ones(len(te)), cat)


def _objective(U, V, B, u, i, p, j, au, av, bv):
    """Per-sample objective of Section 4.3.3 in float64 (reference)."""
    x = lambda it: U[u] @ V[it, u] + B[it, u]
    nll = np.logaddexp(0, -(x(i) - x(p))) + np.logaddexp(0, -(x(p) - x(j)))
    reg = 0.5 * au * U[u] @ U[u]
    for it in (i, p, j):
        reg += 0.5 * av * V[it, u] @ V[it, u] + 0.5 * bv * B[it, u] ** 2
    return nll + reg


def _check_sgd_step(share_reg: str) -> float:
    from capdbpr import model as M

    data = _toy()
    lr, au, av, bv = 0.05, 0.1, 0.2, 0.3
    mdl = CAPDBPR(k=4, epochs=0, lr=lr, alpha_u=au, alpha_v=av, beta_v=bv, epsilon=0.0,
                  n_pref=2, secure_similarity=False, seed=1, init="normal", init_scale=0.3,
                  share_reg=share_reg)
    mdl.fit(data)
    u = int(np.nonzero(mdl._mode == M.TWO_PAIR)[0][0])
    s = int(np.nonzero(data.train_users == u)[0][0])
    i = int(data.train_items[s])
    U0, V0, B0 = (a.astype(np.float64) for a in (mdl.U, mdl.V, mdl.B))

    # replay the sampler to learn which p and j the kernel will draw
    rng = np.random.default_rng(99)
    args = (mdl._upref_ptr, mdl._upref_cat, mdl._upref_total, mdl._cat_ptr, mdl._cat_items,
            mdl._vis_ptr, mdl._vis_idx)
    p = int(M._sample_p(rng, u, -1, *args))
    j = int(M._sample_j(rng, u, -1, data.n_items, mdl._item_cat, mdl._pref_mask, mdl._vis_ptr, mdl._vis_idx))
    assert mdl._pref_mask[u, data.item_category[p]] and not mdl._pref_mask[u, data.item_category[j]]
    assert len({i, p, j}) == 3

    M._train_epoch(np.random.default_rng(99), np.array([s]), data.train_users, data.train_items,
                   mdl.U, mdl.V, mdl.B, mdl._nbr_ptr, mdl._nbr_idx, mdl._nbr_w, mdl._mode,
                   mdl._upref_ptr, mdl._upref_cat, mdl._upref_total, mdl._cat_ptr, mdl._cat_items,
                   mdl._item_cat, mdl._pref_mask, mdl._vis_ptr, mdl._vis_idx,
                   np.float32(lr), np.float32(au), np.float32(av), np.float32(bv),
                   M.SHARE_REG[share_reg])

    def num_grad(arr_name, index, reg=True):
        """d objective / d parameter; with reg=False only the likelihood part."""
        eps = 1e-6
        coef = (au, av, bv) if reg else (0.0, 0.0, 0.0)
        arrs = dict(U=U0.copy(), V=V0.copy(), B=B0.copy())
        arrs[arr_name][index] += eps
        hi = _objective(arrs["U"], arrs["V"], arrs["B"], u, i, p, j, *coef)
        arrs[arr_name][index] -= 2 * eps
        lo = _objective(arrs["U"], arrs["V"], arrs["B"], u, i, p, j, *coef)
        return (hi - lo) / (2 * eps)

    def expected_for_neighbour(arr_name, index_u, own_value, coef):
        if share_reg == "sender":        # W * full gradient of the sender
            return num_grad(arr_name, index_u)
        if share_reg == "receiver":      # W * (likelihood part + L2 term of the neighbour's copy)
            return num_grad(arr_name, index_u, reg=False) + coef * own_value
        return num_grad(arr_name, index_u, reg=False)

    worst = 0.0
    for f in range(4):                                   # user factor: Eq. (6)-(7)
        worst = max(worst, abs((U0[u, f] - mdl.U[u, f]) / lr - num_grad("U", (u, f))))
    nbrs = mdl._nbr_idx[mdl._nbr_ptr[u]:mdl._nbr_ptr[u + 1]]
    wts = mdl._nbr_w[mdl._nbr_ptr[u]:mdl._nbr_ptr[u + 1]]
    assert len(nbrs) > 0
    for it in (i, p, j):
        for f in range(4):                               # own item factors: Eq. (6)-(7)
            worst = max(worst, abs((V0[it, u, f] - mdl.V[it, u, f]) / lr - num_grad("V", (it, u, f))))
            for v, w in zip(nbrs, wts):                  # neighbours: Eq. (8)-(9)
                exp = w * expected_for_neighbour("V", (it, u, f), V0[it, v, f], av)
                worst = max(worst, abs((V0[it, v, f] - mdl.V[it, v, f]) / lr - exp))
        worst = max(worst, abs((B0[it, u] - mdl.B[it, u]) / lr - num_grad("B", (it, u))))
        for v, w in zip(nbrs, wts):
            exp = w * expected_for_neighbour("B", (it, u), B0[it, v], bv)
            worst = max(worst, abs((B0[it, v] - mdl.B[it, v]) / lr - exp))
    # nothing else may have changed
    touched_users = set(nbrs.tolist()) | {u}
    for v in range(data.n_users):
        if v not in touched_users:
            assert np.array_equal(V0[:, v].astype(np.float32), mdl.V[:, v])
    others = [it for it in range(data.n_items) if it not in (i, p, j)]
    assert np.array_equal(V0[others].astype(np.float32), mdl.V[others])
    return worst


def test_sgd_step_matches_numerical_gradient_and_share_rule():
    """One kernel step must equal theta - lr * dL/dtheta (Eq. 6-7) for the
    acting user, and the documented share rule (Eq. 8-9) for every neighbour."""
    for share_reg in ("receiver", "sender", "none"):
        worst = _check_sgd_step(share_reg)
        assert worst < 2e-4, (share_reg, worst)
        print(f"  share_reg={share_reg:8s} max |kernel update - reference| = {worst:.1e}  (float32 kernel)")


def test_literal_share_rule_is_unstable_because_W_is_indefinite():
    """Documents why share_reg="sender" diverges: thresholding the (PSD) cosine
    matrix produces negative eigenvalues."""
    L = load_city("Solna").category_visit_matrix()
    W = plain_cosine_similarity(L)
    assert np.linalg.eigvalsh(W).min() > -1e-8
    Wt = np.where(W >= 0.5 - 1e-9, W, 0.0)
    np.fill_diagonal(Wt, 1.0)
    lam = np.linalg.eigvalsh(Wt).min()
    assert lam < -5
    print(f"  smallest eigenvalue: cosine W {np.linalg.eigvalsh(W).min():.1e}, thresholded at 0.5 {lam:.2f}")


class _Oracle(BaseRecommender):
    """Scores the test POIs highest -> every metric must be perfect."""

    def fit(self, data, epoch_callback=None):
        self.S = np.zeros((data.n_users, data.n_items))
        self.S[data.test_users, data.test_items] = 1.0
        return self

    def predict(self, users):
        return self.S[users]


def test_metrics_on_known_rankings():
    data = _toy()
    res = evaluate(_Oracle().fit(data), data, ks=(5, 10))
    te_ptr, _ = data.test_csr()
    cnt = np.diff(te_ptr)
    cnt = cnt[cnt > 0]
    assert abs(res["R@5"] - 1.0) < 1e-12 and abs(res["MRR"] - 1.0) < 1e-12 and abs(res["MAP"] - 1.0) < 1e-12
    assert abs(res["P@5"] - np.mean(cnt / 5)) < 1e-12

    # hand-made case: one user, test POIs ranked 2nd and 4th
    d = POIDataset("x", 1, 6, 1, np.array([0], dtype=np.int32), np.array([5], dtype=np.int32), np.ones(1),
                   np.array([0, 0], dtype=np.int32), np.array([1, 3], dtype=np.int32), np.ones(2),
                   np.zeros(6, dtype=np.int32))

    class Fixed(BaseRecommender):
        def fit(self, data, epoch_callback=None):
            return self

        def predict(self, users):
            return np.array([[5.0, 4.0, 3.0, 2.0, 1.0, 99.0]])   # POI 5 is a training POI -> removed

    r = evaluate(Fixed(), d, ks=(3, 5))
    assert abs(r["P@3"] - 1 / 3) < 1e-12 and abs(r["R@3"] - 0.5) < 1e-12
    assert abs(r["P@5"] - 2 / 5) < 1e-12 and abs(r["R@5"] - 1.0) < 1e-12
    assert abs(r["MRR@5"] - 0.5) < 1e-12
    assert abs(r["MAP@5"] - (1 / 2 + 2 / 4) / 2) < 1e-12
    assert abs(r["F1@5"] - 2 * 0.4 * 1.0 / 1.4) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("ALL TESTS PASSED")
