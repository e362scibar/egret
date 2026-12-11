# python/coordinatearray.py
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
from ..base.coordinatearray import CoordinateArray as CoordinateArrayABC
from .basearray import BaseArray, read_only_view
from .coordinate import Coordinate
import numpy as np
import numpy.typing as npt

class CoordinateArray(CoordinateArrayABC, BaseArray):
    '''
    Phase-space coordinate array class.
    '''

    def __init__(self, vector: npt.NDArray[np.floating], s: npt.NDArray[np.floating]):
        '''
        Args:
            vector npt.NDArray[np.floating]: 6xN array of 6D vectors [x, px, y, py, z, delta].
            s npt.NDArray[np.floating]: Longitudinal position array [m] with shape (N,).

        Raises:
            ValueError: If s is not non-decreasing or vector is not 6xN.
        '''
        super().__init__(s)
        self._check_vector(vector)
        self._vector = np.array(vector, dtype=float)

    @property
    def vector(self) -> npt.NDArray[np.floating]:
        '''
        6xN array of 6D vectors [x, px, y, py, z, delta] (read-only view).
        '''
        return read_only_view(self._vector)

    @property
    def x(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal position [m].
        '''
        return self._vector[0, :].copy()

    @property
    def px(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal canonical momentum px/P0.
        '''
        return self._vector[1, :].copy()

    @property
    def y(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical position [m].
        '''
        return self._vector[2, :].copy()

    @property
    def py(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical canonical momentum py/P0.
        '''
        return self._vector[3, :].copy()

    @property
    def z(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Longitudinal displacement z = s - c t [m].
        '''
        return self._vector[4, :].copy()

    @property
    def delta(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Canonical energy deviation (E - E0)/(c P0).
        '''
        return self._vector[5, :].copy()

    @property
    def xp(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal angle x' = px/(1+delta) [rad].
        '''
        return self._vector[1, :] / (1.0 + self._vector[5, :])

    @property
    def yp(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical angle y' = py/(1+delta) [rad].
        '''
        return self._vector[3, :] / (1.0 + self._vector[5, :])

    @vector.setter
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6xN array of 6D vectors.

        Raises:
            ValueError: If vector is not 6xN.
        '''
        self._check_vector(vector)
        self._vector = np.array(vector, dtype=float)

    @x.setter
    def x(self, x: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal position [m].
        '''
        self._check_length(len(x), "x")
        self._vector[0, :] = x

    @px.setter
    def px(self, px: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal canonical momentum px/P0.
        '''
        self._check_length(len(px), "px")
        self._vector[1, :] = px

    @y.setter
    def y(self, y: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical position [m].
        '''
        self._check_length(len(y), "y")
        self._vector[2, :] = y

    @py.setter
    def py(self, py: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical canonical momentum py/P0.
        '''
        self._check_length(len(py), "py")
        self._vector[3, :] = py

    @z.setter
    def z(self, z: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Longitudinal displacement z = s - c t [m].
        '''
        self._check_length(len(z), "z")
        self._vector[4, :] = z

    @delta.setter
    def delta(self, delta: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Canonical energy deviation (E - E0)/(c P0).
        '''
        self._check_length(len(delta), "delta")
        self._vector[5, :] = delta

    @xp.setter
    def xp(self, xp: npt.NDArray[np.floating]) -> None:
        '''
        Set Horizontal angle x' = px/(1+delta) [rad]. Uses the current delta.
        '''
        self._check_length(len(xp), "xp")
        self._vector[1, :] = xp * (1.0 + self._vector[5, :])

    @yp.setter
    def yp(self, yp: npt.NDArray[np.floating]) -> None:
        '''
        Set Vertical angle y' = py/(1+delta) [rad]. Uses the current delta.
        '''
        self._check_length(len(yp), "yp")
        self._vector[3, :] = yp * (1.0 + self._vector[5, :])

    def copy(self) -> CoordinateArray:
        '''
        Returns:
            CoordinateArray: A copy of the object.
        '''
        return CoordinateArray(self._vector, self._s)

    def append(self, other: CoordinateArray) -> None:
        '''
        Append another array to this one.

        Args:
            other CoordinateArray: Array to append.
        '''
        BaseArray.append(self, other)
        self._vector = np.hstack((self._vector, other._vector))

    def from_s(self, s: float) -> Coordinate:
        '''
        Get the value at the longitudinal position s by linear interpolation.

        Args:
            s float: Longitudinal position [m]

        Returns:
            Coordinate: Interpolated value.

        Raises:
            ValueError: If the array has fewer than two elements or s is out of range.
        '''
        if len(self._s) < 2:
            raise ValueError("Array must have at least two elements for interpolation.")
        idx = self.index_from_s(s)
        s0, s1 = self._s[idx], self._s[idx+1]
        ds = s1 - s0
        if ds == 0.0:
            a = np.array([0.5, 0.5])
        else:
            a = np.array([(s1-s)/ds, (s-s0)/ds])
        vec = np.sum(self._vector[:, idx:idx+2] * a[np.newaxis, :], axis=1)
        return Coordinate(vec, s)
