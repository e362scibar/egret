# python/coordinate.py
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
from ..base.coordinate import Coordinate as CoordinateABC
import numpy as np
import numpy.typing as npt

STATE_DIM = 6

class Coordinate(CoordinateABC):
    '''
    Phase-space coordinates.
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
        Horizontal position [m].
        '''
        return self._vector[0]

    @property
    def px(self) -> float:
        '''
        Horizontal canonical momentum px/P0.
        '''
        return self._vector[1]

    @property
    def y(self) -> float:
        '''
        Vertical position [m].
        '''
        return self._vector[2]

    @property
    def py(self) -> float:
        '''
        Vertical canonical momentum py/P0.
        '''
        return self._vector[3]

    @property
    def z(self) -> float:
        '''
        Longitudinal displacement z = s - c t [m].
        '''
        return self._vector[4]

    @property
    def delta(self) -> float:
        '''
        Canonical energy deviation (E - E0)/(c P0).
        '''
        return self._vector[5]

    @property
    def xp(self) -> float:
        '''
        Horizontal angle x' = px/(1+delta) [rad].
        '''
        return self._vector[1] / (1.0 + self._vector[5])

    @property
    def yp(self) -> float:
        '''
        Vertical angle y' = py/(1+delta) [rad].
        '''
        return self._vector[3] / (1.0 + self._vector[5])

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
        Set: Horizontal position [m].
        '''
        self._vector[0] = x

    @px.setter
    def px(self, px: float) -> None:
        '''
        Set: Horizontal canonical momentum px/P0.
        '''
        self._vector[1] = px

    @y.setter
    def y(self, y: float) -> None:
        '''
        Set: Vertical position [m].
        '''
        self._vector[2] = y

    @py.setter
    def py(self, py: float) -> None:
        '''
        Set: Vertical canonical momentum py/P0.
        '''
        self._vector[3] = py

    @z.setter
    def z(self, z: float) -> None:
        '''
        Set: Longitudinal displacement z = s - c t [m].
        '''
        self._vector[4] = z

    @delta.setter
    def delta(self, delta: float) -> None:
        '''
        Set: Canonical energy deviation (E - E0)/(c P0).
        '''
        self._vector[5] = delta

    @xp.setter
    def xp(self, xp: float) -> None:
        '''
        Set Horizontal angle x' = px/(1+delta) [rad]. Uses the current delta.
        '''
        self._vector[1] = xp * (1.0 + self._vector[5])

    @yp.setter
    def yp(self, yp: float) -> None:
        '''
        Set Vertical angle y' = py/(1+delta) [rad]. Uses the current delta.
        '''
        self._vector[3] = yp * (1.0 + self._vector[5])

    def copy(self) -> Coordinate:
        '''
        Returns:
            Coordinate: A copy of the object.
        '''
        return Coordinate(self._vector, self._s)
