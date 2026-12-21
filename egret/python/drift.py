# python/drift.py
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

from __future__ import annotations
from ..base.drift import Drift as DriftABC
from .element import Element
from .coordinate import Coordinate
from .drift_util import drift_map, drift_jacobian
import numpy as np
import numpy.typing as npt
from typing import Tuple

class Drift(DriftABC, Element):
    '''
    Drift space element class.
    '''

    def __init__(self, name: str, length: float,
                 dx: float = 0., dy: float = 0., ds: float = 0.,
                 tilt: float = 0., info: str = ''):
        '''
        Args:
            name str: Name of the element.
            length float: Length of the element [m].
            dx float: Horizontal offset of the element [m].
            dy float: Vertical offset of the element [m].
            ds float: Longitudinal offset of the element [m].
            tilt float: Tilt angle of the element [rad].
            info str: Additional information.
        '''
        super().__init__(name, length, 0.0, dx, dy, ds, tilt, info)

    def copy(self) -> Drift:
        '''
        Return a copy of the element.

        Returns:
            Drift: A copy of the element.
        '''
        return self._with_tracking_settings(Drift(self._name, self._length, self._dx, self._dy, self._ds,
                     self._tilt, self._info))

    def _rigor_fixed_delta_drift(self) -> bool:
        '''
        A drift keeps the exact drift under canonical_fixed_delta.
        '''
        return False

    def _rigor_exact_body(self) -> bool:
        '''
        A drift is the exact force-free body, so the canonical_rigor map needs no stepping.
        '''
        return True

    def _canonical2_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the drift map) of the element.

        Args:
            cood0 Coordinate: Initial coordinate. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration. (not used in the drift class).

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        return Drift.transfer_matrix_from_length(self._length, None if cood0 is None else cood0.vector)

    def _canonical2_local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the element.

        Args:
            cood0 Coordinate: Initial coordinate. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        return Drift.transfer_matrix_array_from_length(self._length, ds, endpoint, None if cood0 is None else cood0.vector)

    def _canonical2_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Canonical map of the drift.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] (not used in the drift class).

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the drift.
        '''
        return drift_map(self._length, vec0)

    def _canonical2_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array along the drift.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        '''
        return drift_map(self.s_array(ds, endpoint), vec0)

    @staticmethod
    def _geometric_drift_matrix(length) -> npt.NDArray[np.floating]:
        '''
        Drift matrices of (x, x', y, y'): shape (4, 4) for a scalar length and (N, 4, 4) for an array.
        '''
        lengths = np.asarray(length, dtype=float)
        tmat = np.repeat(np.eye(4)[np.newaxis, :, :], lengths.size, axis=0)
        tmat[:, 0, 1] = lengths.reshape(-1)
        tmat[:, 2, 3] = lengths.reshape(-1)
        return tmat[0] if lengths.ndim == 0 else tmat

    def _geometric_map_vector(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Geometric map of the drift: x += L x', y += L y'.
        '''
        return self._geometric_drift_matrix(self._length) @ geometric[:4]

    def _geometric_map_vector_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                    endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Geometric map array along the drift, shape (4, N).
        '''
        return (self._geometric_drift_matrix(self.s_array(ds, endpoint)) @ geometric[:4]).T

    def _geometric_local_transfer_matrix(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrix of the drift (no additive dispersion).
        '''
        return self._geometric_drift_matrix(self._length), np.zeros(4)

    def _geometric_local_transfer_matrix_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                               endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrices along the drift (no additive dispersion).
        '''
        s_ary = self.s_array(ds, endpoint)
        return self._geometric_drift_matrix(s_ary), np.zeros((len(s_ary), 4)), s_ary

    @classmethod
    def transfer_matrix_from_length(cls, length: float, vec0: npt.NDArray[np.floating] | None = None) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the drift map) of the drift space.

        Args:
            length float: Length of the drift space [m].
            vec0 npt.NDArray[np.floating]: Initial canonical vector. Zero vector if omitted.

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        return drift_jacobian(length, np.zeros(6) if vec0 is None else vec0)

    @classmethod
    def transfer_matrix_array_from_length(cls, length: float, ds: float = 0.1, endpoint: bool = False,
                                          vec0: npt.NDArray[np.floating] | None = None) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the drift space.

        Args:
            length float: Length of the drift space [m].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.
            vec0 npt.NDArray[np.floating]: Initial canonical vector. Zero vector if omitted.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        s = cls.s_array_from_length(length, ds, endpoint)
        return drift_jacobian(s, np.zeros(6) if vec0 is None else vec0), s
