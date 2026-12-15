# base/quadrupole.py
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
from ..base.quadrupole import Quadrupole as QuadrupoleABC
from egret.cppegret import Quadrupole as QuadrupoleCPP
from .element import Element

class Quadrupole(QuadrupoleABC, Element):
    '''
    Quadrupole magnet class.
    '''

    def __init__(self, name: str, length: float, k1: float,
                 dx: float = 0.0, dy: float = 0.0, ds: float = 0.0,
                 tilt: float = 0.0, info: str = '',
                 kick_x: float = 0.0, kick_y: float = 0.0, **kwargs) -> None:
        '''
        Initialize a quadrupole magnet.

        Args:
            name (str): Name of the quadrupole magnet.
            length (float): Length [m].
            k1 (float): Normalized gradient [1/m^2]. (k1 > 0: focusing in horizontal plane)
            dx (float, optional): Horizontal offset [m]. Defaults to 0.0.
            dy (float, optional): Vertical offset [m]. Defaults to 0.0.
            ds (float, optional): Longitudinal offset [m]. Defaults to 0.0.
            tilt (float, optional): Tilt angle [rad]. Defaults to 0.0.
            info (str, optional): Additional information. Defaults to ''.
            kick_x (float, optional): Horizontal kick angle of the steering coil [rad]. Defaults to 0.0.
            kick_y (float, optional): Vertical kick angle of the steering coil [rad]. Defaults to 0.0.

        Raises:
            TypeError: If an unexpected keyword argument is given.
        '''
        unexpected = set(kwargs) - {'instance'}
        if unexpected:
            raise TypeError(f"Unexpected keyword arguments: {sorted(unexpected)}")
        if 'instance' in kwargs:
            self.instance = kwargs['instance']
        else:
            self.instance = QuadrupoleCPP(name, length, k1, dx, dy, ds, tilt, info, kick_x, kick_y)
        super().__init__(None, None, None, instance=self.instance)

    @property
    def kick_x(self) -> float:
        '''
        Horizontal kick angle of the steering coil [rad], realized by a magnetic-center offset.
        '''
        return self.instance.kick_x

    @kick_x.setter
    def kick_x(self, kick_x: float) -> None:
        '''
        Set horizontal kick angle of the steering coil [rad].

        Args:
            kick_x (float): Horizontal kick angle [rad].
        '''
        self.instance.kick_x = kick_x

    @property
    def kick_y(self) -> float:
        '''
        Vertical kick angle of the steering coil [rad], realized by a magnetic-center offset.
        '''
        return self.instance.kick_y

    @kick_y.setter
    def kick_y(self, kick_y: float) -> None:
        '''
        Set vertical kick angle of the steering coil [rad].

        Args:
            kick_y (float): Vertical kick angle [rad].
        '''
        self.instance.kick_y = kick_y

    @property
    def k0x(self) -> float:
        '''
        Horizontal steering strength [1/m], k0x = -kick_x / length.
        '''
        return self.instance.k0x

    @k0x.setter
    def k0x(self, k0x: float) -> None:
        '''
        Set horizontal steering strength [1/m]; sets kick_x = -k0x * length.

        Args:
            k0x (float): Horizontal steering strength [1/m].
        '''
        self.instance.k0x = k0x

    @property
    def k0y(self) -> float:
        '''
        Vertical steering strength [1/m], k0y = -kick_y / length.
        '''
        return self.instance.k0y

    @k0y.setter
    def k0y(self, k0y: float) -> None:
        '''
        Set vertical steering strength [1/m]; sets kick_y = -k0y * length.

        Args:
            k0y (float): Vertical steering strength [1/m].
        '''
        self.instance.k0y = k0y

    @property
    def k1(self) -> float:
        '''
        Normalized gradient [1/m^2]. (k1 > 0: focusing in horizontal plane)
        '''
        return self.instance.k1

    @k1.setter
    def k1(self, k1: float) -> None:
        '''
        Set normalized gradient [1/m^2]. (k1 > 0: focusing in horizontal plane)

        Args:
            k1 (float): Normalized gradient [1/m^2].
        '''
        self.instance.k1 = k1

    def set_steering(self, kick_x: float = None, kick_y: float = None) -> None:
        '''
        Set steering coil kick angles.

        Args:
            kick_x (float): Horizontal kick angle [rad], or None to leave unchanged.
            kick_y (float): Vertical kick angle [rad], or None to leave unchanged.
        '''
        self.instance.set_steering(kick_x, kick_y)

    def copy(self) -> Quadrupole:
        '''
        Create a copy of this quadrupole magnet.

        Returns:
            Quadrupole: A copy of this quadrupole magnet.
        '''
        return self._with_integration_method(Quadrupole(self.instance.name, self.instance.length, self.instance.k1,
                          self.instance.dx, self.instance.dy, self.instance.ds,
                          self.instance.tilt, self.instance.info,
                          self.instance.kick_x, self.instance.kick_y))