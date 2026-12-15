"""Loading of the FourSquare city datasets released with the CA-PDBPR paper.

Repository: https://github.com/gaoqinyun/CA-PDBPR/tree/main/data

Each city folder holds two CSV files without header, ``*-train`` and
``*-test`` (the authors' own 90 % / 10 % per-user split).  Columns:

    user_id, poi_id, category_id, visit_count, <constant 2>

All ids are 1-based in the files and converted to 0-based here.  A handful of
San Francisco rows have the literal string ``None`` as visit count; those are
read as a single visit.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_ROOT = os.path.join(os.path.dirname(_HERE), "upstream", "CA-PDBPR", "data")

# canonical name -> folder name in the upstream repository (typo is upstream's)
CITY_DIRS = {
    "Solna": "Solna",
    "Atlanta": "Atlanta",
    "Vegas": "Vegas",
    "Chicago": "Chicago",
    "SanFrancisco": "San Franciso",
}
CITIES = list(CITY_DIRS)


@dataclass
class POIDataset:
    """One city: implicit-feedback check-ins with a POI category per item."""

    name: str
    n_users: int
    n_items: int
    n_categories: int
    train_users: np.ndarray   # int32 [n_train]
    train_items: np.ndarray   # int32 [n_train]
    train_counts: np.ndarray  # float64 [n_train]  visit count of (user, item)
    test_users: np.ndarray    # int32 [n_test]
    test_items: np.ndarray    # int32 [n_test]
    test_counts: np.ndarray   # float64 [n_test]
    item_category: np.ndarray  # int32 [n_items], category of every POI

    # ------------------------------------------------------------------ sizes
    @property
    def n_train(self) -> int:
        return int(self.train_users.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.test_users.shape[0])

    @property
    def density(self) -> float:
        return (self.n_train + self.n_test) / (self.n_users * self.n_items)

    # ------------------------------------------------------------ CSR helpers
    @staticmethod
    def _csr(users: np.ndarray, items: np.ndarray, n_users: int) -> Tuple[np.ndarray, np.ndarray]:
        order = np.lexsort((items, users))
        ptr = np.zeros(n_users + 1, dtype=np.int64)
        np.add.at(ptr, users + 1, 1)
        return np.cumsum(ptr), items[order].astype(np.int32)

    def train_csr(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(ptr, idx)``: POIs visited by user u in training are
        ``idx[ptr[u]:ptr[u+1]]`` (sorted)."""
        return self._csr(self.train_users, self.train_items, self.n_users)

    def test_csr(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._csr(self.test_users, self.test_items, self.n_users)

    def category_visit_matrix(self) -> np.ndarray:
        """L (n_users x n_categories): L[u, C] = number of training visits of
        user u to POIs of category C (the paper's vector L_u)."""
        L = np.zeros((self.n_users, self.n_categories), dtype=np.float64)
        np.add.at(L, (self.train_users, self.item_category[self.train_items]), self.train_counts)
        return L

    def category_sizes(self) -> np.ndarray:
        """m_C: number of POIs in every category."""
        return np.bincount(self.item_category, minlength=self.n_categories)

    # --------------------------------------------------------------- variants
    def subsample_train(self, n_records: int, seed: int = 0) -> "POIDataset":
        """Same users/items/test set, but only ``n_records`` random training
        records (used by the training-time experiment)."""
        if n_records >= self.n_train:
            return self
        keep = np.sort(np.random.default_rng(seed).choice(self.n_train, n_records, replace=False))
        return replace(
            self,
            name=f"{self.name}[{n_records}]",
            train_users=self.train_users[keep],
            train_items=self.train_items[keep],
            train_counts=self.train_counts[keep],
        )

    def summary(self) -> dict:
        return dict(
            name=self.name, n_users=self.n_users, n_items=self.n_items,
            n_categories=self.n_categories, n_train=self.n_train, n_test=self.n_test,
            visits=self.n_train + self.n_test, density=round(self.density, 5),
        )


def _read(path: str) -> np.ndarray:
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            count = float(parts[3]) if parts[3].replace(".", "", 1).isdigit() else 1.0
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]), count))
    return np.asarray(rows, dtype=np.float64)


def load_city(city: str, data_root: Optional[str] = None) -> POIDataset:
    """Load one of ``CITIES`` (or any folder name inside ``data_root``)."""
    data_root = data_root or DEFAULT_DATA_ROOT
    folder = os.path.join(data_root, CITY_DIRS.get(city, city))
    train_files = glob.glob(os.path.join(folder, "*-train"))
    test_files = glob.glob(os.path.join(folder, "*-test"))
    if len(train_files) != 1 or len(test_files) != 1:
        raise FileNotFoundError(f"expected one *-train and one *-test file in {folder!r}")
    tr, te = _read(train_files[0]), _read(test_files[0])
    both = np.vstack([tr, te])

    n_users = int(both[:, 0].max())
    n_items = int(both[:, 1].max())
    # category ids are compacted so that n_categories = number of distinct ones
    cat_ids, cat_compact = np.unique(both[:, 2].astype(np.int64), return_inverse=True)
    item_category = np.full(n_items, -1, dtype=np.int32)
    item_category[both[:, 1].astype(np.int64) - 1] = cat_compact
    if (item_category < 0).any():
        raise ValueError("some POI ids never occur; cannot assign a category")

    return POIDataset(
        name=city,
        n_users=n_users,
        n_items=n_items,
        n_categories=int(cat_ids.shape[0]),
        train_users=(tr[:, 0] - 1).astype(np.int32),
        train_items=(tr[:, 1] - 1).astype(np.int32),
        train_counts=tr[:, 3].copy(),
        test_users=(te[:, 0] - 1).astype(np.int32),
        test_items=(te[:, 1] - 1).astype(np.int32),
        test_counts=te[:, 3].copy(),
        item_category=item_category,
    )
