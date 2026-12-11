# base/coordinate.py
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
from abc import ABC, abstractmethod
import numpy as np
import numpy.typing as npt

class Coordinate(ABC):
    '''
    Base class of phase-space coordinates.
    '''
    index = {'x': 0, 'px': 1, 'y': 2, 'py': 3, 'z': 4, 'delta': 5}

    @property
    @abstractmethod
    def vector(self) -> npt.NDArray[np.floating]:
        '''
        6D vector [x, px, y, py, z, delta].
        '''
        pass

    @property
    @abstractmethod
    def s(self) -> float:
        '''
        Longitudinal position along the reference orbit [m].
        '''
        pass

    @property
    @abstractmethod
    def x(self) -> float:
        '''
        Horizontal position [m].
        '''
        pass

    @property
    @abstractmethod
    def px(self) -> float:
        '''
        Horizontal canonical momentum px/P0.
        '''
        pass

    @property
    @abstractmethod
    def y(self) -> float:
        '''
        Vertical position [m].
        '''
        pass

    @property
    @abstractmethod
    def py(self) -> float:
        '''
        Vertical canonical momentum py/P0.
        '''
        pass

    @property
    @abstractmethod
    def z(self) -> float:
        '''
        Longitudinal displacement z = s - c t [m].
        '''
        pass

    @property
    @abstractmethod
    def delta(self) -> float:
        '''
        Canonical energy deviation (E - E0)/(c P0).
        '''
        pass

    @property
    @abstractmethod
    def xp(self) -> float:
        '''
        Horizontal angle x' = px/(1+delta) [rad].
        '''
        pass

    @property
    @abstractmethod
    def yp(self) -> float:
        '''
        Vertical angle y' = py/(1+delta) [rad].
        '''
        pass

    @vector.setter
    @abstractmethod
    def vector(self, vector: npt.NDArray[np.floating]) -> None:
        '''
        Set the 6D vector [x, px, y, py, z, delta].
        '''
        pass

    @s.setter
    @abstractmethod
    def s(self, s: float) -> None:
        '''
        Set the longitudinal position [m].
        '''
        pass

    @x.setter
    @abstractmethod
    def x(self, x: float) -> None:
        '''
        Set: Horizontal position [m].
        '''
        pass

    @px.setter
    @abstractmethod
    def px(self, px: float) -> None:
        '''
        Set: Horizontal canonical momentum px/P0.
        '''
        pass

    @y.setter
    @abstractmethod
    def y(self, y: float) -> None:
        '''
        Set: Vertical position [m].
        '''
        pass

    @py.setter
    @abstractmethod
    def py(self, py: float) -> None:
        '''
        Set: Vertical canonical momentum py/P0.
        '''
        pass

    @z.setter
    @abstractmethod
    def z(self, z: float) -> None:
        '''
        Set: Longitudinal displacement z = s - c t [m].
        '''
        pass

    @delta.setter
    @abstractmethod
    def delta(self, delta: float) -> None:
        '''
        Set: Canonical energy deviation (E - E0)/(c P0).
        '''
        pass

    @xp.setter
    @abstractmethod
    def xp(self, xp: float) -> None:
        '''
        Set: Horizontal angle x' = px/(1+delta) [rad].
        '''
        pass

    @yp.setter
    @abstractmethod
    def yp(self, yp: float) -> None:
        '''
        Set: Vertical angle y' = py/(1+delta) [rad].
        '''
        pass

    @abstractmethod
    def copy(self) -> Coordinate:
        '''
        Returns:
            Coordinate: A copy of the object.
        '''
        pass
