# cpp/coordinate.py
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
from egret.cppegret import Coordinate as CoordinateCPP
import numpy as np
import numpy.typing as npt

class Coordinate(CoordinateABC):
    '''
    Phase-space coordinates.
    '''

    def __init__(self, vector: npt.NDArray[np.floating] | None = None, s: float = 0.0, **kwargs):
        '''
        Args:
            vector npt.NDArray[np.floating]: 6D vector [x, px, y, py, z, delta]. Zeros if omitted.
            s float: Longitudinal position along the reference orbit [m].
        '''
        if 'instance' in kwargs:
            self.instance = kwargs['instance']
        else:
            if vector is None:
                vector = np.zeros(6)
            self.instance = CoordinateCPP(vector, s)

    @property
    def vector(self) -> npt.NDArray[np.floating]:
        '''
        6D vector [x, px, y, py, z, delta].
        '''
        return self.instance.vector

    @property
    def s(self) -> float:
        '''
        Longitudinal position [m].
        '''
        return self.instance.s

    @property
    def x(self) -> float:
        '''
        Horizontal position [m].
        '''
        return self.instance.x

    @property
    def px(self) -> float:
        '''
        Horizontal canonical momentum px/P0.
        '''
        return self.instance.px

    @property
    def y(self) -> float:
        '''
        Vertical position [m].
        '''
        return self.instance.y

    @property
    def py(self) -> float:
        '''
        Vertical canonical momentum py/P0.
        '''
        return self.instance.py

    @property
    def z(self) -> float:
        '''
        Longitudinal displacement z = s - c t [m].
        '''
        return self.instance.z

    @property
    def delta(self) -> float:
        '''
        Canonical energy deviation (E - E0)/(c P0).
        '''
        return self.instance.delta

    @property
    def xp(self) -> float:
        '''
        Horizontal angle x' = px/(1+delta) [rad].
        '''
        return self.instance.xp

    @property
    def yp(self) -> float:
        '''
        Vertical angle y' = py/(1+delta) [rad].
        '''
        return self.instance.yp

    @vector.setter
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6D vector [x, px, y, py, z, delta].
        '''
        self.instance.vector = vector

    @s.setter
    def s(self, s: float) -> None:
        '''
        Set the longitudinal position [m].
        '''
        self.instance.s = s

    @x.setter
    def x(self, x: float) -> None:
        '''
        Set: Horizontal position [m].
        '''
        self.instance.x = x

    @px.setter
    def px(self, px: float) -> None:
        '''
        Set: Horizontal canonical momentum px/P0.
        '''
        self.instance.px = px

    @y.setter
    def y(self, y: float) -> None:
        '''
        Set: Vertical position [m].
        '''
        self.instance.y = y

    @py.setter
    def py(self, py: float) -> None:
        '''
        Set: Vertical canonical momentum py/P0.
        '''
        self.instance.py = py

    @z.setter
    def z(self, z: float) -> None:
        '''
        Set: Longitudinal displacement z = s - c t [m].
        '''
        self.instance.z = z

    @delta.setter
    def delta(self, delta: float) -> None:
        '''
        Set: Canonical energy deviation (E - E0)/(c P0).
        '''
        self.instance.delta = delta

    @xp.setter
    def xp(self, xp: float) -> None:
        '''
        Set: Horizontal angle x' = px/(1+delta) [rad].
        '''
        self.instance.xp = xp

    @yp.setter
    def yp(self, yp: float) -> None:
        '''
        Set: Vertical angle y' = py/(1+delta) [rad].
        '''
        self.instance.yp = yp

    def copy(self) -> Coordinate:
        '''
        Returns:
            Coordinate: A copy of the object.
        '''
        return Coordinate(self.instance.vector, self.instance.s)
