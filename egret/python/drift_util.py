# python/drift_util.py
#
# Copyright (C) 2025 Hirokazu Maesaka (RIKEN SPring-8 Center)
#
# This file is part of Egret: Engine for General Research in
# Energetic-beam Tracking.
#
# Egret is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Exact drift map and Jacobian in canonical 6D coordinates (strict second-order Hamiltonian).

The drift Hamiltonian is H = (px^2 + py^2) / 2, giving
    x1 = x + L px,  px1 = px,  z1 = z,  delta1 = delta.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

STATE_DIM = 6
IDX_X, IDX_PX, IDX_Y, IDX_PY, IDX_Z, IDX_DELTA = range(STATE_DIM)
ZERO_VECTOR = np.zeros(STATE_DIM)


def _broadcast(length, vec) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], bool]:
    '''
    Broadcast a length (scalar or (N,)) and a vector ((6,) or (6, N)) to (6, N) and (N,).

    Returns:
        Tuple of the (6, N) vectors, the (N,) lengths, and True if both inputs were scalar-like.
    '''
    length = np.asarray(length, dtype=float)
    vec = np.asarray(vec, dtype=float)
    single = length.ndim == 0 and vec.ndim == 1
    n = max(length.size if length.ndim else 1, vec.shape[1] if vec.ndim == 2 else 1)
    vecs = np.broadcast_to(vec[:, np.newaxis] if vec.ndim == 1 else vec, (STATE_DIM, n))
    lengths = np.broadcast_to(length, (n,))
    return vecs, lengths, single


def drift_map(length, vec: npt.NDArray[np.floating], geometric: bool = False) -> npt.NDArray[np.floating]:
    '''
    Map a canonical vector through a drift.

    Args:
        length: Drift length [m] (scalar or shape (N,)).
        vec npt.NDArray[np.floating]: Canonical vector(s), shape (6,) or (6, N).
        geometric bool: If True, use the geometric drift x += L px / (1 + delta).

    Returns:
        npt.NDArray[np.floating]: Mapped vector(s), shape (6,) for scalar inputs and (6, N) otherwise.
    '''
    vecs, lengths, single = _broadcast(length, vec)
    out = vecs.copy()
    slope_scale = 1.0 / (1.0 + vecs[IDX_DELTA]) if geometric else 1.0
    out[IDX_X] += lengths * slope_scale * vecs[IDX_PX]
    out[IDX_Y] += lengths * slope_scale * vecs[IDX_PY]
    return out[:, 0] if single else out


def drift_jacobian(length, vec: npt.NDArray[np.floating], geometric: bool = False) -> npt.NDArray[np.floating]:
    '''
    Jacobian d(vec1)/d(vec) of the drift map at the given vector(s).

    Args:
        length: Drift length [m] (scalar or shape (N,)).
        vec npt.NDArray[np.floating]: Canonical vector(s), shape (6,) or (6, N).
        geometric bool: If True, differentiate the geometric drift x += L px / (1 + delta).

    Returns:
        npt.NDArray[np.floating]: Jacobian, shape (6, 6) for scalar inputs and (N, 6, 6) otherwise.
    '''
    vecs, lengths, single = _broadcast(length, vec)
    n = vecs.shape[1]
    jac = np.repeat(np.eye(STATE_DIM)[np.newaxis, :, :], n, axis=0)
    if geometric:
        inv_scale = 1.0 / (1.0 + vecs[IDX_DELTA])
        jac[:, IDX_X, IDX_PX] = lengths * inv_scale
        jac[:, IDX_Y, IDX_PY] = lengths * inv_scale
        jac[:, IDX_X, IDX_DELTA] = -lengths * vecs[IDX_PX] * inv_scale**2
        jac[:, IDX_Y, IDX_DELTA] = -lengths * vecs[IDX_PY] * inv_scale**2
        return jac[0] if single else jac
    jac[:, IDX_X, IDX_PX] = lengths
    jac[:, IDX_Y, IDX_PY] = lengths
    return jac[0] if single else jac
