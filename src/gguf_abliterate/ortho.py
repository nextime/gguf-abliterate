"""Directional ablation of weight matrices.

A matrix that writes into the residual stream produces vectors in R^n_embd.
Removing a unit direction d from everything it writes means replacing every
output vector y with y - (d . y) d.  For a writer stored as rows of outputs
(GGUF/ggml {in, out}, numpy shape (out, in)) that is W' = W - d (d^T W); for a
matrix whose rows ARE residual vectors (the token embedding, numpy shape
(n_vocab, n_embd)) it is E' = E - (E d) d^T.

Several directions (an orthonormal basis D, shape (k, n_embd)) are removed the
same way with D^T D in place of d d^T.
"""

from __future__ import annotations

import numpy as np


def orthonormal_basis(dirs: np.ndarray) -> np.ndarray:
    """Return an orthonormal basis (k, n) for the rows of ``dirs`` (Gram-Schmidt via QR).

    Rows that are (numerically) zero or dependent are dropped.
    """
    dirs = np.atleast_2d(np.asarray(dirs, dtype=np.float64))
    q, r = np.linalg.qr(dirs.T)
    keep = np.abs(np.diag(r)) > 1e-10 * max(1.0, float(np.abs(r).max(initial=0.0)))
    return q[:, keep].T


def ablate_rows_are_outputs(w: np.ndarray, basis: np.ndarray, scale: float = 1.0,
                            norm_preserving: bool = False) -> np.ndarray:
    """Remove ``basis`` from the outputs of a writer stored as (out, in).

    ``scale`` < 1 removes only part of the component (a weight kernel can vary it per layer).
    ``norm_preserving`` rescales every input column back to its original norm afterwards
    (the "norm-preserving" variant: the direction is removed, the column's magnitude kept).
    """
    w64 = np.asarray(w, dtype=np.float64)
    b = np.atleast_2d(basis).astype(np.float64)           # (k, out)
    proj = b.T @ (b @ w64)                                 # (out, in)
    out = w64 - scale * proj
    if norm_preserving:
        n0 = np.linalg.norm(w64, axis=0)
        n1 = np.linalg.norm(out, axis=0)
        out *= np.where(n1 > 0, n0 / np.where(n1 > 0, n1, 1.0), 1.0)
    return out.astype(np.float32)


def ablate_rows_are_residual(e: np.ndarray, basis: np.ndarray, scale: float = 1.0,
                             norm_preserving: bool = False) -> np.ndarray:
    """Remove ``basis`` from every row of a matrix whose rows are residual vectors (n_rows, n_embd)."""
    e64 = np.asarray(e, dtype=np.float64)
    b = np.atleast_2d(basis).astype(np.float64)           # (k, n_embd)
    out = e64 - scale * ((e64 @ b.T) @ b)
    if norm_preserving:
        n0 = np.linalg.norm(e64, axis=1, keepdims=True)
        n1 = np.linalg.norm(out, axis=1, keepdims=True)
        out *= np.where(n1 > 0, n0 / np.where(n1 > 0, n1, 1.0), 1.0)
    return out.astype(np.float32)
