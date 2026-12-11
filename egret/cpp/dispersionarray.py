# cpp/dispersionarray.py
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
from egret.cppegret import DispersionArray as DispersionArrayCPP
from .basearray import BaseArray
from .dispersion import Dispersion
import numpy as np
import numpy.typing as npt

class DispersionArray(DispersionArrayABC, BaseArray):
    '''
    Energy dispersion array class.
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
            self.instance = DispersionArrayCPP(vector, s)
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
        Array with shape (N,): Horizontal dispersion [m].
        '''
        return self.instance.x_array

    @property
    def px(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal momentum dispersion d(px)/d(delta).
        '''
        return self.instance.px_array

    @property
    def y(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical dispersion [m].
        '''
        return self.instance.y_array

    @property
    def py(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical momentum dispersion d(py)/d(delta).
        '''
        return self.instance.py_array

    @property
    def z(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Longitudinal dispersion d(z)/d(delta) [m].
        '''
        return self.instance.z_array

    @property
    def delta(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Energy deviation derivative d(delta)/d(delta).
        '''
        return self.instance.delta_array

    @vector.setter
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6xN array of 6D vectors.
        '''
        self.instance.vector_array = vector

    @x.setter
    def x(self, x: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal dispersion [m].
        '''
        self.instance.x_array = x

    @px.setter
    def px(self, px: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal momentum dispersion d(px)/d(delta).
        '''
        self.instance.px_array = px

    @y.setter
    def y(self, y: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical dispersion [m].
        '''
        self.instance.y_array = y

    @py.setter
    def py(self, py: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical momentum dispersion d(py)/d(delta).
        '''
        self.instance.py_array = py

    @z.setter
    def z(self, z: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Longitudinal dispersion d(z)/d(delta) [m].
        '''
        self.instance.z_array = z

    @delta.setter
    def delta(self, delta: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Energy deviation derivative d(delta)/d(delta).
        '''
        self.instance.delta_array = delta

    def copy(self) -> DispersionArray:
        '''
        Returns:
            DispersionArray: A copy of the object.
        '''
        return DispersionArray(self.instance.vector_array, self.instance.s_array)

    def append(self, other: DispersionArray) -> None:
        '''
        Append another array to this one.
        '''
        self.instance.append(other.instance)

    def from_s(self, s: float) -> Dispersion:
        '''
        Get the value at the longitudinal position s by linear interpolation.

        Args:
            s float: Longitudinal position [m]

        Returns:
            Dispersion: Interpolated value.
        '''
        return Dispersion(None, None, instance=self.instance.from_s(s))
