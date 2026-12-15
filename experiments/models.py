"""Factories for the two CA-PDBPR paper variants used by the experiments."""
from __future__ import annotations

from capdbpr import CAPDBPR

# Section 7.1.4 of the paper: k = 10, T = 100, eta = 0.05,
# alpha_u = alpha_v = beta_v = 0.1, epsilon = 0.5, l = 5
PAPER_HPARAMS = dict(
    k=10, epochs=100, lr=0.05, alpha_u=0.1, alpha_v=0.1, beta_v=0.1,
    epsilon=0.5, n_pref=5,
)


def _ca_pdbpr(**hp) -> CAPDBPR:
    return CAPDBPR(**{**PAPER_HPARAMS, **hp, "two_pair": True})


def _pdbpr(**hp) -> CAPDBPR:
    """Section 7.3 ablation: use the single partial order i > j."""
    return CAPDBPR(**{**PAPER_HPARAMS, **hp, "two_pair": False})


MODELS = {
    "CA-PDBPR": _ca_pdbpr,
    "PDBPR": _pdbpr,
}

def build_model(name: str, **hp) -> CAPDBPR:
    """Build CA-PDBPR or its paper ablation, PDBPR."""
    try:
        factory = MODELS[name]
    except KeyError as exc:
        raise KeyError(f"unknown paper model {name!r}; choose from {sorted(MODELS)}") from exc
    return factory(**hp)
