"""Top-N evaluation (paper Section 7.1.2) for the paper's recommender variants.

For every user u, R(u) is the top-N list drawn from the POIs the user did
*not* visit in training and T(u) is the set of the user's test POIs.

    P@N  = mean_u |R(u) & T(u)| / N
    R@N  = mean_u |R(u) & T(u)| / |T(u)|
    F1@N = 2 P@N R@N / (P@N + R@N)          (from the averaged P and R; this
                                             reproduces the paper's Table 5
                                             F1 values from its P and R)

The paper gives one MAP and one MRR column without stating the list length,
and its MAP formula is not the standard one.  We therefore compute the
standard definitions at several cut-offs and report all of them:

    MRR@N   = mean_u 1 / rank of the first test POI inside the top-N (0 if none)
    MAP@N   = mean_u (1 / min(|T(u)|, N)) * sum_{r<=N, r is a hit} P@r
    *@all   = same over the complete ranking of the unvisited POIs

``MAP`` / ``MRR`` (no suffix) are aliases of the variant in ``MAP_MRR_CUTOFF``.
"""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np

from .base import BaseRecommender
from .data import POIDataset

#: which variant the un-suffixed "MAP"/"MRR" keys refer to ("5", "10" or "all")
MAP_MRR_CUTOFF = "10"

PAPER_METRICS = ["P@5", "R@5", "P@10", "R@10", "F1@5", "F1@10", "MAP", "MRR"]


def evaluate(model: BaseRecommender, data: POIDataset, ks: Iterable[int] = (5, 10),
             batch_size: int = 256):
    """Evaluate ``model`` on the test split of ``data``.

    Only users with at least one test POI are evaluated (in the released
    datasets that is every user).

    Returns a dict of metrics averaged over users with at least one test POI.
    """
    ks = sorted(set(int(k) for k in ks))
    tr_ptr, tr_idx = data.train_csr()
    te_ptr, te_idx = data.test_csr()
    users = np.nonzero(np.diff(te_ptr) > 0)[0]
    n_eval = len(users)

    item_ids = np.arange(data.n_items)
    hits = {k: np.zeros(n_eval) for k in ks}
    recall = {k: np.zeros(n_eval) for k in ks}
    ap = {str(k): np.zeros(n_eval) for k in ks}
    rr = {str(k): np.zeros(n_eval) for k in ks}
    ap["all"] = np.zeros(n_eval)
    rr["all"] = np.zeros(n_eval)

    for start in range(0, n_eval, batch_size):
        batch = users[start:start + batch_size]
        scores = np.asarray(model.predict(batch), dtype=np.float64)
        if scores.shape != (len(batch), data.n_items):
            raise ValueError(f"predict() must return shape {(len(batch), data.n_items)}, got {scores.shape}")
        for row, u in enumerate(batch):
            pos = start + row
            s = scores[row]
            s[tr_idx[tr_ptr[u]:tr_ptr[u + 1]]] = -np.inf          # recommend from I-_u only
            test_items = te_idx[te_ptr[u]:te_ptr[u + 1]]
            # rank of every test POI = 1 + number of POIs placed before it
            # (ties are broken by POI id, i.e. a stable descending sort)
            st = s[test_items][:, None]
            before = (s[None, :] > st).sum(axis=1)
            before += ((s[None, :] == st) & (item_ids[None, :] < test_items[:, None])).sum(axis=1)
            r = np.sort(before + 1)                                # ranks of the test POIs
            n_test = len(r)
            prec_at_hit = np.arange(1, n_test + 1) / r             # P@rank at every hit
            for k in ks:
                inside = r <= k
                n_hit = int(inside.sum())
                hits[k][pos] = n_hit
                recall[k][pos] = n_hit / n_test
                ap[str(k)][pos] = prec_at_hit[inside].sum() / min(n_test, k)
                rr[str(k)][pos] = (1.0 / r[0]) if r[0] <= k else 0.0
            ap["all"][pos] = prec_at_hit.sum() / n_test
            rr["all"][pos] = 1.0 / r[0]

    out: Dict[str, float] = {}
    for k in ks:
        p, rec = float(hits[k].mean()) / k, float(recall[k].mean())
        out[f"P@{k}"] = p
        out[f"R@{k}"] = rec
        out[f"F1@{k}"] = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
    for key in ap:
        out[f"MAP@{key}"] = float(ap[key].mean())
        out[f"MRR@{key}"] = float(rr[key].mean())
    out["MAP"] = out.get(f"MAP@{MAP_MRR_CUTOFF}", out["MAP@all"])
    out["MRR"] = out.get(f"MRR@{MAP_MRR_CUTOFF}", out["MRR@all"])
    out["n_eval_users"] = float(n_eval)
    return out


