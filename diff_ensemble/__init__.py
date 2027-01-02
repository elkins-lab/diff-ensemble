"""DiffEnsemble — Differentiable VAE-based structural ensemble prediction.

Public API
----------
>>> from diff_ensemble import EnsembleVAE, build_backbone_coords
>>> from diff_ensemble import load_ensemble_from_pdb, save_ensemble_to_pdb
>>> from diff_ensemble import EnsemblePredictor
>>> from diff_ensemble import get_ensemble_saxs, get_ensemble_rdc, get_ensemble_amide_rdc
>>> from diff_ensemble import kld_loss, biophysical_loss
"""

from diff_ensemble.ensemble import EnsemblePredictor
from diff_ensemble.io import load_ensemble_from_pdb, load_saxs, save_ensemble_to_pdb
from diff_ensemble.model import EnsembleVAE, build_backbone_coords
from diff_ensemble.observables import (
    biophysical_loss,
    get_ensemble_amide_rdc,
    get_ensemble_chemical_shifts,
    get_ensemble_rdc,
    get_ensemble_saxs,
    kld_loss,
)

__all__ = [
    # Model
    "EnsembleVAE",
    "build_backbone_coords",
    # High-level API
    "EnsemblePredictor",
    # I/O
    "load_ensemble_from_pdb",
    "save_ensemble_to_pdb",
    "load_saxs",
    # Observables
    "get_ensemble_saxs",
    "get_ensemble_rdc",
    "get_ensemble_amide_rdc",
    "get_ensemble_chemical_shifts",
    # Losses
    "kld_loss",
    "biophysical_loss",
]
