# python/dispersionarray.py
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
from ..base.dispersionarray import DispersionArray as DispersionArrayABC
from .basearray import BaseArray, read_only_view
from .dispersion import Dispersion
import numpy as np
import numpy.typing as npt

class DispersionArray(DispersionArrayABC, BaseArray):
    '''
    Energy dispersion array class.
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
        Array with shape (N,): Horizontal dispersion [m].
        '''
        return self._vector[0, :].copy()

    @property
    def px(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal momentum dispersion d(px)/d(delta).
        '''
        return self._vector[1, :].copy()

    @property
    def y(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical dispersion [m].
        '''
        return self._vector[2, :].copy()

    @property
    def py(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical momentum dispersion d(py)/d(delta).
        '''
        return self._vector[3, :].copy()

    @property
    def z(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Longitudinal dispersion d(z)/d(delta) [m].
        '''
        return self._vector[4, :].copy()

    @property
    def delta(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Energy deviation derivative d(delta)/d(delta).
        '''
        return self._vector[5, :].copy()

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
        Set array with shape (N,): Horizontal dispersion [m].
        '''
        self._check_length(len(x), "x")
        self._vector[0, :] = x

    @px.setter
    def px(self, px: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal momentum dispersion d(px)/d(delta).
        '''
        self._check_length(len(px), "px")
        self._vector[1, :] = px

    @y.setter
    def y(self, y: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical dispersion [m].
        '''
        self._check_length(len(y), "y")
        self._vector[2, :] = y

    @py.setter
    def py(self, py: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical momentum dispersion d(py)/d(delta).
        '''
        self._check_length(len(py), "py")
        self._vector[3, :] = py

    @z.setter
    def z(self, z: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Longitudinal dispersion d(z)/d(delta) [m].
        '''
        self._check_length(len(z), "z")
        self._vector[4, :] = z

    @delta.setter
    def delta(self, delta: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Energy deviation derivative d(delta)/d(delta).
        '''
        self._check_length(len(delta), "delta")
        self._vector[5, :] = delta

    def copy(self) -> DispersionArray:
        '''
        Returns:
            DispersionArray: A copy of the object.
        '''
        return DispersionArray(self._vector, self._s)

    def append(self, other: DispersionArray) -> None:
        '''
        Append another array to this one.

        Args:
            other DispersionArray: Array to append.
        '''
        BaseArray.append(self, other)
        self._vector = np.hstack((self._vector, other._vector))

    def from_s(self, s: float) -> Dispersion:
        '''
        Get the value at the longitudinal position s by linear interpolation.

        Args:
            s float: Longitudinal position [m]

        Returns:
            Dispersion: Interpolated value.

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
        return Dispersion(vec, s)
