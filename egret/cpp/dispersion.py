# cpp/dispersion.py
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
from egret.cppegret import Dispersion as DispersionCPP
import numpy as np
import numpy.typing as npt

class Dispersion(DispersionABC):
    '''
    Energy dispersion.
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
            self.instance = DispersionCPP(vector, s)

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
        Horizontal dispersion [m].
        '''
        return self.instance.x

    @property
    def px(self) -> float:
        '''
        Horizontal momentum dispersion d(px)/d(delta).
        '''
        return self.instance.px

    @property
    def y(self) -> float:
        '''
        Vertical dispersion [m].
        '''
        return self.instance.y

    @property
    def py(self) -> float:
        '''
        Vertical momentum dispersion d(py)/d(delta).
        '''
        return self.instance.py

    @property
    def z(self) -> float:
        '''
        Longitudinal dispersion d(z)/d(delta) [m].
        '''
        return self.instance.z

    @property
    def delta(self) -> float:
        '''
        Energy deviation derivative d(delta)/d(delta).
        '''
        return self.instance.delta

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
        Set: Horizontal dispersion [m].
        '''
        self.instance.x = x

    @px.setter
    def px(self, px: float) -> None:
        '''
        Set: Horizontal momentum dispersion d(px)/d(delta).
        '''
        self.instance.px = px

    @y.setter
    def y(self, y: float) -> None:
        '''
        Set: Vertical dispersion [m].
        '''
        self.instance.y = y

    @py.setter
    def py(self, py: float) -> None:
        '''
        Set: Vertical momentum dispersion d(py)/d(delta).
        '''
        self.instance.py = py

    @z.setter
    def z(self, z: float) -> None:
        '''
        Set: Longitudinal dispersion d(z)/d(delta) [m].
        '''
        self.instance.z = z

    @delta.setter
    def delta(self, delta: float) -> None:
        '''
        Set: Energy deviation derivative d(delta)/d(delta).
        '''
        self.instance.delta = delta

    def copy(self) -> Dispersion:
        '''
        Returns:
            Dispersion: A copy of the object.
        '''
        return Dispersion(self.instance.vector, self.instance.s)
