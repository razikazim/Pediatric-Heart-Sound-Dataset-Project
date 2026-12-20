"""Shared paths, constants and helpers for the CirCor missing-valve study.

Environment variables (all optional):
  CIRCOR_DIR  folder holding the unpacked training_data files   (default: ./training_data)
  OUT_DIR     folder for every output file                       (default: ./outputs)
  SEED        integer added to every random seed (use 1, 2 ... for the re-run check)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

VALVES = ["AV", "PV", "TV", "MV"]
DATA = Path(os.environ.get("CIRCOR_DIR", "training_data"))
OUT = Path(os.environ.get("OUT_DIR", "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
SEED = int(os.environ.get("SEED", "0"))

N_REPEATS = 3       # repeated 5-fold patient-level cross-validation
N_FOLDS = 5
N_REMOVE = (1, 2, 3)  # number of valves removed in the simulated-removal test
N_DRAWS = 5           # random draws per removal level


def load_patients():
    return pd.read_csv(OUT / "patients_splits.csv", dtype={"id": str})


def load_features():
    return pd.read_csv(OUT / "features_recording.csv", dtype={"id": str})


def feature_cols(F):
    return [c for c in F.columns if c not in ("rec", "id", "site")]


def valve_tensor(patients, F):
    """X[n_patients, 4 valves, n_features] (NaN where missing) and mask M[n_patients, 4].

    Several recordings of the same valve are averaged. Recordings at the extra 'Phc' site are ignored.
    """
    cols = feature_cols(F)
    Fv = F[F.site.isin(VALVES)].groupby(["id", "site"])[cols].mean()
    X = np.full((len(patients), 4, len(cols)), np.nan)
    M = np.zeros((len(patients), 4), bool)
    pos = {pid: k for k, pid in enumerate(patients.id)}
    for (pid, site), row in Fv.iterrows():
        X[pos[pid], VALVES.index(site)] = row.values
        M[pos[pid], VALVES.index(site)] = True
    return X, M, cols


def removal_keep(M, gidx, n_remove, draw, seed=None):
    """Keep-mask after randomly removing up to n_remove observed valves (always keeps >= 1).

    Deterministic per (patient, n_remove, draw) so every method sees identical removals.
    gidx: global patient row indices of the rows of M.
    """
    seed = SEED if seed is None else seed
    keep = M.copy()
    for j, g in enumerate(gidx):
        obs = np.flatnonzero(M[j])
        n_eff = min(n_remove, len(obs) - 1)
        if n_eff > 0:
            rng = np.random.default_rng([seed, n_remove, draw, int(g)])
            keep[j, rng.choice(obs, n_eff, replace=False)] = False
    return keep


def cluster_resamples(groups, B, rng):
    """B bootstrap resamples that draw whole children (clusters), not single encounters.

    groups: one child id per row. Returns a list of B integer index arrays (lengths can differ a little,
    because children have one or two encounters). The same resamples must be used for every method."""
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(inv.max() + 1)]
    m = len(members)
    return [np.concatenate([members[k] for k in rng.integers(0, m, m)]) for _ in range(B)]


def conditions():
    """(name, n_remove, draw) for the natural condition and every simulated removal."""
    out = [("natural", 0, 0)]
    for n in N_REMOVE:
        for d in range(N_DRAWS):
            out.append((f"remove{n}_draw{d}", n, d))
    return out
