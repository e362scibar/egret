# cpp/coordinatearray.py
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
from egret.cppegret import CoordinateArray as CoordinateArrayCPP
from .basearray import BaseArray
from .coordinate import Coordinate
import numpy as np
import numpy.typing as npt

class CoordinateArray(CoordinateArrayABC, BaseArray):
    '''
    Phase-space coordinate array class.
    '''

    def __init__(self, vector: npt.NDArray[np.floating] | None = None,
                 s: npt.NDArray[np.floating] | None = None, **kwargs):
        '''
        Args:
            vector npt.NDArray[np.floating]: 6xN array of 6D vectors [x, px, y, py, z, delta].
            s npt.NDArray[np.floating]: Longitudinal position array [m] with shape (N,).
        '''
        if 'instance' in kwargs:
            self.instance = kwargs['instance']
        else:
            self.instance = CoordinateArrayCPP(vector, s)
        super().__init__(None, instance=self.instance)

    @property
    def vector(self) -> npt.NDArray[np.floating]:
        '''
        6xN array of 6D vectors [x, px, y, py, z, delta].
        '''
        return self.instance.vector_array

    @property
    def x(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal position [m].
        '''
        return self.instance.x_array

    @property
    def px(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal canonical momentum px/P0.
        '''
        return self.instance.px_array

    @property
    def y(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical position [m].
        '''
        return self.instance.y_array

    @property
    def py(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical canonical momentum py/P0.
        '''
        return self.instance.py_array

    @property
    def z(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Longitudinal displacement z = s - c t [m].
        '''
        return self.instance.z_array

    @property
    def delta(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Canonical energy deviation (E - E0)/(c P0).
        '''
        return self.instance.delta_array

    @property
    def xp(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal angle x' = px/(1+delta) [rad].
        '''
        return self.instance.xp_array

    @property
    def yp(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical angle y' = py/(1+delta) [rad].
        '''
        return self.instance.yp_array

    @vector.setter
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6xN array of 6D vectors.
        '''
        self.instance.vector_array = vector

    @x.setter
    def x(self, x: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal position [m].
        '''
        self.instance.x_array = x

    @px.setter
    def px(self, px: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal canonical momentum px/P0.
        '''
        self.instance.px_array = px

    @y.setter
    def y(self, y: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical position [m].
        '''
        self.instance.y_array = y

    @py.setter
    def py(self, py: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical canonical momentum py/P0.
        '''
        self.instance.py_array = py

    @z.setter
    def z(self, z: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Longitudinal displacement z = s - c t [m].
        '''
        self.instance.z_array = z

    @delta.setter
    def delta(self, delta: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Canonical energy deviation (E - E0)/(c P0).
        '''
        self.instance.delta_array = delta

    @xp.setter
    def xp(self, xp: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal angle x' = px/(1+delta) [rad].
        '''
        self.instance.xp_array = xp

    @yp.setter
    def yp(self, yp: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical angle y' = py/(1+delta) [rad].
        '''
        self.instance.yp_array = yp

    def copy(self) -> CoordinateArray:
        '''
        Returns:
            CoordinateArray: A copy of the object.
        '''
        return CoordinateArray(self.instance.vector_array, self.instance.s_array)

    def append(self, other: CoordinateArray) -> None:
        '''
        Append another array to this one.
        '''
        self.instance.append(other.instance)

    def from_s(self, s: float) -> Coordinate:
        '''
        Get the value at the longitudinal position s by linear interpolation.

        Args:
            s float: Longitudinal position [m]

        Returns:
            Coordinate: Interpolated value.
        '''
        return Coordinate(None, None, instance=self.instance.from_s(s))
