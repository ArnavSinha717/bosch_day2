"""Load prediction samples and build feature matrices for a named feature set.

Feature sets
    U    universal statistics (log ratios to own 24 h baseline, growth, shares, nodes, novelty, entropy)
    S    semantic: 3 drift features + PCA(16) of the hour's mean embedding + PCA(16) of its error-line embedding
    US   U + S              (the transferable model)
    P    system-specific template counts (top 150 training templates, last hour and last 15 min)
    USP  U + S + P          (in-domain flagship)
PCA is fitted on the *source* training split only and reused unchanged on any target system.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import common as C

META = ("bin", "e", "split")
SEM_DRIFT = ("sem_drift_1h", "sem_drift_15m", "sem_err_drift")
N_PCA = 16


@dataclass
class SysData:
    system: str
    df: object = None
    emb: np.ndarray = None
    err: np.ndarray = None
    onsets: np.ndarray = None
    info: dict = field(default_factory=dict)

    @classmethod
    def load(cls, system: str) -> "SysData":
        import polars as pl
        df = pl.read_parquet(C.FEATURES / f"{system}_samples.parquet")
        z = np.load(C.FEATURES / f"{system}_semvec.npz")
        info = json.loads((C.REPORTS / f"features_{system}.json").read_text())
        return cls(system, df, z["emb_h1"].astype(np.float32), z["err_h1"].astype(np.float32),
                   np.load(C.FEATURES / f"{system}_onsets.npy"), info)

    @property
    def u_cols(self) -> list[str]:
        return [c for c in self.df.columns if c not in META and not c.startswith(("y", "base_", "sem_", "p1_", "p15_"))]

    @property
    def p_cols(self) -> list[str]:
        return [c for c in self.df.columns if c.startswith(("p1_", "p15_"))]

    def idx(self, split: str) -> np.ndarray:
        return np.flatnonzero((self.df["split"] == split).to_numpy())

    def col(self, name: str, idx=None) -> np.ndarray:
        v = self.df[name].to_numpy()
        return v if idx is None else v[idx]

    def e(self, idx) -> np.ndarray:
        return self.col("e", idx).astype(np.int64)

    def y(self, H: int, idx) -> np.ndarray:
        return self.col(f"y{H}", idx).astype(int)

    def window(self, split: str) -> tuple[int, int]:
        """(start, end) unix seconds of a split, from the bins recorded at feature build time."""
        a, b = self.info["split_bins"][split]
        return a * C.BIN_S, (b + 1) * C.BIN_S

    def onsets_in(self, split: str) -> np.ndarray:
        a, b = self.window(split)
        return self.onsets[(self.onsets >= a) & (self.onsets < b)]

    def days(self, split: str) -> float:
        a, b = self.window(split)
        return (b - a) / 86400


class SemPCA:
    """PCA of hour-mean embeddings, fitted on source training samples."""

    def __init__(self, src: SysData, idx: np.ndarray, seed: int = 0):
        from sklearn.decomposition import PCA
        self.pe = PCA(N_PCA, random_state=seed).fit(src.emb[idx])
        self.pr = PCA(N_PCA, random_state=seed).fit(src.err[idx])

    def transform(self, d: SysData, idx: np.ndarray) -> np.ndarray:
        return np.hstack([self.pe.transform(d.emb[idx]), self.pr.transform(d.err[idx])])


def matrix(d: SysData, fs: str, idx: np.ndarray, pca: SemPCA | None, p_cols: list[str] | None = None):
    """Feature matrix and column names for feature set fs on samples idx."""
    parts, names = [], []
    if "U" in fs:
        cols = d.u_cols
        parts.append(np.column_stack([d.col(c, idx) for c in cols]))
        names += cols
    if "S" in fs:
        parts.append(np.column_stack([d.col(c, idx) for c in SEM_DRIFT]))
        names += list(SEM_DRIFT)
        parts.append(pca.transform(d, idx))
        names += [f"sem_pc{i}" for i in range(N_PCA)] + [f"err_pc{i}" for i in range(N_PCA)]
    if "P" in fs:
        cols = p_cols if p_cols is not None else d.p_cols
        parts.append(np.column_stack([d.col(c, idx) if c in d.df.columns else np.zeros(idx.size) for c in cols]))
        names += cols
    X = np.hstack(parts).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0), names
