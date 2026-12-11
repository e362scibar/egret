# base/coordinatearray.py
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
from abc import abstractmethod
from .basearray import BaseArray
from .coordinate import Coordinate
import numpy as np
import numpy.typing as npt

class CoordinateArray(BaseArray):
    '''
    Base class for phase-space coordinate arrays.
    '''
    index = {'x': 0, 'px': 1, 'y': 2, 'py': 3, 'z': 4, 'delta': 5}

    @property
    @abstractmethod
    def vector(self) -> npt.NDArray[np.floating]:
        '''
        6xN array of 6D vectors [x, px, y, py, z, delta].
        '''
        pass

    @property
    @abstractmethod
    def x(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal position [m].
        '''
        pass

    @property
    @abstractmethod
    def px(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal canonical momentum px/P0.
        '''
        pass

    @property
    @abstractmethod
    def y(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical position [m].
        '''
        pass

    @property
    @abstractmethod
    def py(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical canonical momentum py/P0.
        '''
        pass

    @property
    @abstractmethod
    def z(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Longitudinal displacement z = s - c t [m].
        '''
        pass

    @property
    @abstractmethod
    def delta(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Canonical energy deviation (E - E0)/(c P0).
        '''
        pass

    @property
    @abstractmethod
    def xp(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Horizontal angle x' = px/(1+delta) [rad].
        '''
        pass

    @property
    @abstractmethod
    def yp(self) -> npt.NDArray[np.floating]:
        '''
        Array with shape (N,): Vertical angle y' = py/(1+delta) [rad].
        '''
        pass

    @vector.setter
    @abstractmethod
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6xN array of 6D vectors.
        '''
        pass

    @x.setter
    @abstractmethod
    def x(self, x: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal position [m].
        '''
        pass

    @px.setter
    @abstractmethod
    def px(self, px: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal canonical momentum px/P0.
        '''
        pass

    @y.setter
    @abstractmethod
    def y(self, y: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical position [m].
        '''
        pass

    @py.setter
    @abstractmethod
    def py(self, py: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical canonical momentum py/P0.
        '''
        pass

    @z.setter
    @abstractmethod
    def z(self, z: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Longitudinal displacement z = s - c t [m].
        '''
        pass

    @delta.setter
    @abstractmethod
    def delta(self, delta: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Canonical energy deviation (E - E0)/(c P0).
        '''
        pass

    @xp.setter
    @abstractmethod
    def xp(self, xp: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Horizontal angle x' = px/(1+delta) [rad].
        '''
        pass

    @yp.setter
    @abstractmethod
    def yp(self, yp: npt.NDArray[np.floating]) -> None:
        '''
        Set array with shape (N,): Vertical angle y' = py/(1+delta) [rad].
        '''
        pass

    @abstractmethod
    def copy(self) -> CoordinateArray:
        '''
        Returns:
            CoordinateArray: A copy of the object.
        '''
        pass

    @abstractmethod
    def append(self, other: CoordinateArray) -> None:
        '''
        Append another array to this one.
        '''
        pass

    @abstractmethod
    def from_s(self, s: float) -> Coordinate:
        '''
        Get the value at the longitudinal position s by linear interpolation.

        Args:
            s float: Longitudinal position [m]

        Returns:
            Coordinate: Interpolated value.
        '''
        pass
