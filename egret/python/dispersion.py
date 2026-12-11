# python/dispersion.py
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
from ..base.dispersion import Dispersion as DispersionABC
import numpy as np
import numpy.typing as npt

STATE_DIM = 6

class Dispersion(DispersionABC):
    '''
    Energy dispersion.
    '''

    def __init__(self, vector: npt.NDArray[np.floating] | None = None, s: float = 0.0):
        '''
        Args:
            vector npt.NDArray[np.floating]: 6D vector [x, px, y, py, z, delta]. Zeros if omitted.
            s float: Longitudinal position along the reference orbit [m].

        Raises:
            ValueError: If vector does not have 6 elements.
        '''
        if vector is None:
            vector = np.zeros(STATE_DIM)
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (STATE_DIM,):
            raise ValueError(f"vector must have shape ({STATE_DIM},); got {vector.shape}.")
        self._vector = vector.copy()
        self._s = s

    @property
    def vector(self) -> npt.NDArray[np.floating]:
        '''
        6D vector [x, px, y, py, z, delta].
        '''
        return self._vector

    @property
    def s(self) -> float:
        '''
        Longitudinal position along the reference orbit [m].
        '''
        return self._s

    @property
    def x(self) -> float:
        '''
        Horizontal dispersion [m].
        '''
        return self._vector[0]

    @property
    def px(self) -> float:
        '''
        Horizontal momentum dispersion d(px)/d(delta).
        '''
        return self._vector[1]

    @property
    def y(self) -> float:
        '''
        Vertical dispersion [m].
        '''
        return self._vector[2]

    @property
    def py(self) -> float:
        '''
        Vertical momentum dispersion d(py)/d(delta).
        '''
        return self._vector[3]

    @property
    def z(self) -> float:
        '''
        Longitudinal dispersion d(z)/d(delta) [m].
        '''
        return self._vector[4]

    @property
    def delta(self) -> float:
        '''
        Energy deviation derivative d(delta)/d(delta).
        '''
        return self._vector[5]

    @vector.setter
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6D vector [x, px, y, py, z, delta].

        Raises:
            ValueError: If vector does not have 6 elements.
        '''
        vector = np.asarray(vector, dtype=float)
        if vector.shape != (STATE_DIM,):
            raise ValueError(f"vector must have shape ({STATE_DIM},); got {vector.shape}.")
        self._vector = vector.copy()

    @s.setter
    def s(self, s: float) -> None:
        '''
        Set the longitudinal position [m].
        '''
        self._s = s

    @x.setter
    def x(self, x: float) -> None:
        '''
        Set: Horizontal dispersion [m].
        '''
        self._vector[0] = x

    @px.setter
    def px(self, px: float) -> None:
        '''
        Set: Horizontal momentum dispersion d(px)/d(delta).
        '''
        self._vector[1] = px

    @y.setter
    def y(self, y: float) -> None:
        '''
        Set: Vertical dispersion [m].
        '''
        self._vector[2] = y

    @py.setter
    def py(self, py: float) -> None:
        '''
        Set: Vertical momentum dispersion d(py)/d(delta).
        '''
        self._vector[3] = py

    @z.setter
    def z(self, z: float) -> None:
        '''
        Set: Longitudinal dispersion d(z)/d(delta) [m].
        '''
        self._vector[4] = z

    @delta.setter
    def delta(self, delta: float) -> None:
        '''
        Set: Energy deviation derivative d(delta)/d(delta).
        '''
        self._vector[5] = delta

    def copy(self) -> Dispersion:
        '''
        Returns:
            Dispersion: A copy of the object.
        '''
        return Dispersion(self._vector, self._s)
