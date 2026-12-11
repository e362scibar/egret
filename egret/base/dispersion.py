# base/dispersion.py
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

class Dispersion(ABC):
    '''
    Base class of energy dispersion.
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
        Horizontal dispersion [m].
        '''
        pass

    @property
    @abstractmethod
    def px(self) -> float:
        '''
        Horizontal momentum dispersion d(px)/d(delta).
        '''
        pass

    @property
    @abstractmethod
    def y(self) -> float:
        '''
        Vertical dispersion [m].
        '''
        pass

    @property
    @abstractmethod
    def py(self) -> float:
        '''
        Vertical momentum dispersion d(py)/d(delta).
        '''
        pass

    @property
    @abstractmethod
    def z(self) -> float:
        '''
        Longitudinal dispersion d(z)/d(delta) [m].
        '''
        pass

    @property
    @abstractmethod
    def delta(self) -> float:
        '''
        Energy deviation derivative d(delta)/d(delta).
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
        Set: Horizontal dispersion [m].
        '''
        pass

    @px.setter
    @abstractmethod
    def px(self, px: float) -> None:
        '''
        Set: Horizontal momentum dispersion d(px)/d(delta).
        '''
        pass

    @y.setter
    @abstractmethod
    def y(self, y: float) -> None:
        '''
        Set: Vertical dispersion [m].
        '''
        pass

    @py.setter
    @abstractmethod
    def py(self, py: float) -> None:
        '''
        Set: Vertical momentum dispersion d(py)/d(delta).
        '''
        pass

    @z.setter
    @abstractmethod
    def z(self, z: float) -> None:
        '''
        Set: Longitudinal dispersion d(z)/d(delta) [m].
        '''
        pass

    @delta.setter
    @abstractmethod
    def delta(self, delta: float) -> None:
        '''
        Set: Energy deviation derivative d(delta)/d(delta).
        '''
        pass

    @abstractmethod
    def copy(self) -> Dispersion:
        '''
        Returns:
            Dispersion: A copy of the object.
        '''
        pass
