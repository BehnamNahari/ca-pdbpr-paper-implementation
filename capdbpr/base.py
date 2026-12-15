"""Internal recommender interface shared by the paper implementation and metrics."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np

from .data import POIDataset

# epoch_callback(epoch_index_starting_at_1, model, info_dict)
EpochCallback = Callable[[int, "BaseRecommender", dict], None]


class BaseRecommender(ABC):
    """Minimal interface used by CA-PDBPR and the experiment helpers.

    Required
    --------
    fit(data, epoch_callback=None)
        Train on ``data.train_*`` only.  If the model is iterative it should
        call ``epoch_callback(epoch, self, info)`` after every epoch, where
        ``info`` may contain ``{"train_loss": float}``.  Non-iterative models
        may ignore the callback.
    predict(users)
        Return a float array of shape ``(len(users), n_items)`` with one
        preference score per POI (higher = more preferred).  The harness
        removes already-visited POIs itself.

    Optional
    --------
    loss(users, items)
        Model-specific ranking loss on the given (user, POI) pairs; used by the
        convergence experiment.  If it is not implemented the harness falls
        back to a generic BPR log-loss computed from ``predict``.
    """

    #: short name used in result files
    name: str = "model"

    @abstractmethod
    def fit(self, data: POIDataset, epoch_callback: Optional[EpochCallback] = None) -> "BaseRecommender":
        ...

    @abstractmethod
    def predict(self, users: np.ndarray) -> np.ndarray:
        ...

    def loss(self, users: np.ndarray, items: np.ndarray) -> float:
        raise NotImplementedError
