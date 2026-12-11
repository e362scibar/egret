# python/dipole.py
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
from ..base.dipole import Dipole as DipoleABC
from .element import Element
from .coordinate import Coordinate
from .coordinatearray import CoordinateArray
from .envelope import Envelope
from .envelopearray import EnvelopeArray
from .dispersion import Dispersion
from .dispersionarray import DispersionArray
from .drift import Drift
from .linear_magnet_util import STATE_DIM, PlaneStrength, linear_magnet_map
import numpy as np
import numpy.typing as npt
from typing import Final, Tuple
import scipy

class Dipole(DipoleABC, Element):
    '''
    Dipole magnet class.
    '''

    def __init__(self, name: str, length: float, angle: float, k1: float = 0.,
                 e1: float = 0., e2: float = 0., h1: float = 0., h2: float = 0.,
                 dx: float = 0., dy: float = 0., ds: float = 0.,
                 tilt: float = 0., info: str = ''):
        '''
        Args:
            name str: Name of the element.
            length float: Length of the element [m].
            angle float: Bending angle of the dipole [rad].
            k1 float: Quadrupole component [1/m^2].
            e1 float: Entrance edge angle [rad].
            e2 float: Exit edge angle [rad].
            h1 float: Entrance pole-face curvature [1/m].
            h2 float: Exit pole-face curvature [1/m].
            dx float: Horizontal offset of the element [m].
            dy float: Vertical offset of the element [m].
            ds float: Longitudinal offset of the element [m].
            tilt float: Tilt angle of the element [rad].
            info str: Additional information.
        '''
        if angle == 0.:
            raise ValueError(f'Angle is zero.')
        super().__init__(name, length, angle, dx, dy, ds, tilt, info)
        self._k1 = k1
        self._e1 = e1
        self._e2 = e2
        self._h1 = h1
        self._h2 = h2

    @property
    def rho(self) -> float:
        '''
        Bending radius of the dipole [m], computed from the current length and angle.
        '''
        return self._length / self._angle

    @Element.angle.setter
    def angle(self, angle: float) -> None:
        '''
        Set the bending angle of the dipole. The bending radius follows from the length and this angle.

        Args:
            angle float: Bending angle of the dipole [rad].

        Raises:
            ValueError: If angle is zero.
        '''
        if angle == 0.:
            raise ValueError(f'Angle is zero.')
        Element.angle.fset(self, angle)

    @property
    def k1(self) -> float:
        '''
        Quadrupole component [1/m^2].
        '''
        return self._k1

    @property
    def e1(self) -> float:
        '''
        Entrance edge angle [rad].
        '''
        return self._e1

    @property
    def e2(self) -> float:
        '''
        Exit edge angle [rad].
        '''
        return self._e2

    @property
    def h1(self) -> float:
        '''
        Entrance pole-face curvature [1/m].
        '''
        return self._h1

    @property
    def h2(self) -> float:
        '''
        Exit pole-face curvature [1/m].
        '''
        return self._h2

    @k1.setter
    def k1(self, k1: float) -> None:
        '''
        Set quadrupole component.

        Args:
            k1 float: Quadrupole component [1/m^2].
        '''
        self._k1 = k1

    @e1.setter
    def e1(self, e1: float) -> None:
        '''
        Set entrance edge angle.

        Args:
            e1 float: Entrance edge angle [rad].
        '''
        self._e1 = e1

    @e2.setter
    def e2(self, e2: float) -> None:
        '''
        Set exit edge angle.

        Args:
            e2 float: Exit edge angle [rad].
        '''
        self._e2 = e2

    @h1.setter
    def h1(self, h1: float) -> None:
        '''
        Set entrance pole-face curvature.

        Args:
            h1 float: Entrance pole-face curvature [1/m].
        '''
        self._h1 = h1

    @h2.setter
    def h2(self, h2: float) -> None:
        '''
        Set exit pole-face curvature.

        Args:
            h2 float: Exit pole-face curvature [1/m].
        '''
        self._h2 = h2

    def copy(self) -> Dipole:
        '''
        Return a copy of the dipole element.

        Returns:
            Dipole: Copied dipole element.
        '''
        return Dipole(self._name, self._length, self._angle, self._k1,
                      self._e1, self._e2, self._h1, self._h2,
                      self._dx, self._dy, self._ds, self._tilt, self._info)

    def _plane_strengths(self, delta: float) -> Tuple[PlaneStrength, PlaneStrength]:
        '''
        Plane strengths of the dipole at a relative momentum deviation.

        With h = 1 / rho, the strict second-order Hamiltonian has K = k1 + h^2 and the bending force f = h delta in the
        horizontal plane, and K = -k1 in the vertical plane. The focusing does not depend on delta (no chromaticity).

        Args:
            delta float: Relative momentum deviation.

        Returns:
            Tuple[PlaneStrength, PlaneStrength]: Horizontal and vertical strengths.
        '''
        curvature = 1. / self.rho
        strength_x = PlaneStrength(k=self._k1 + curvature * curvature, f=curvature * delta, f_d=curvature)
        return strength_x, PlaneStrength(k=-self._k1)

    def _map_vector(self, vec0: npt.NDArray[np.floating], s: npt.NDArray[np.floating]) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Canonical vectors (6, N) and Jacobians (N, 6, 6) at the positions s. The edge angles and the tilt do not enter.
        '''
        strength_x, strength_y = self._plane_strengths(vec0[5])
        return linear_magnet_map(vec0, s, strength_x, strength_y)

    def transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1, method: str = 'symplectic4') -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the map at cood0) of the dipole element.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration. (not used in the dipole class).
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}'). (not used in the dipole class).

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        vec0 = np.zeros(STATE_DIM) if cood0 is None else cood0.vector
        return self._map_vector(vec0, np.array([self._length]))[1][0]

    def transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False, method: str = 'symplectic4') \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the dipole element.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}'). (not used in the dipole class).

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        vec0 = np.zeros(STATE_DIM) if cood0 is None else cood0.vector
        s = self.s_array(ds, endpoint)
        return self._map_vector(vec0, s)[1], s

    def map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, method: str = 'symplectic4') -> npt.NDArray[np.floating]:
        '''
        Canonical map of the dipole.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] (not used in the dipole class).
            method str: Integration method (not used in the dipole class).

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the dipole.
        '''
        return self._map_vector(vec0, np.array([self._length]))[0][:, 0]

    def map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True,
                         method: str = 'symplectic4') -> npt.NDArray[np.floating]:
        '''
        Canonical map array along the dipole.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.
            method str: Integration method (not used in the dipole class).

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        '''
        return self._map_vector(vec0, self.s_array(ds, endpoint))[0]

    def radiation_integrals(self, cood0: Coordinate, evlp0: Envelope, disp0: Dispersion, ds: float = 0.1, method: str = 'symplectic4') \
        -> Tuple[float, float, float]:
        '''
        Calculate radiation integrals.

        Args:
            beta0 BetaFunc: Initial Twiss parameters.
            eta0 npt.NDArray[np.floating]: Initial dispersion [eta_x, eta_x', eta_y, eta_y'].
            ds float: Step size for numerical integration.
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            Tuple[float, float, float, float, float, float]: Radiation integrals I2, I4, I5u, I5v, I4u, and I4v.
        '''
        kappa = 1./self.rho
        k = self._k1
        _, evlp, disp = self.transfer_array(cood0, evlp0, disp0, ds, endpoint=True, method=method)
        dispuv = np.matvec(evlp.T_matrix(), disp.vector[:4].T).T
        I2 = self._length * kappa**2
        I4 = scipy.integrate.simpson(disp.x * kappa * (kappa**2 + 2. * k), x=disp.s)
        I4u = scipy.integrate.simpson(evlp.tau * dispuv[0] * kappa * (kappa**2 + 2. * k), x=disp.s)
        I4v = I4 - I4u
        I5u = scipy.integrate.simpson(kappa**3 * (evlp.bu * dispuv[1]**2 + 2. * evlp.au * dispuv[0] * dispuv[1] + evlp.gu * dispuv[0]**2), x=disp.s)
        I5v = scipy.integrate.simpson(kappa**3 * (evlp.bv * dispuv[3]**2 + 2. * evlp.av * dispuv[2] * dispuv[3] + evlp.gv * dispuv[2]**2), x=disp.s)
        return I2, I4, I5u, I5v, I4u, I4v

    def partial_element_from_s(self, s: float) -> Dipole:
        '''
        Return a partial element from the given longitudinal position.

        Args:
            s float: Longitudinal position [m] from the entrance of the element.

        Returns:
            Dipole: Partial dipole element starting from the specified longitudinal position.
        '''
        if s < 0. or s > self._length:
            raise ValueError(f'Longitudinal position out of range. s={s}, length={self._length}')
        length = self._length - s
        angle = self._angle * length / self._length
        return Dipole(self._name + f'_part_from_{s:.3f}', length, angle, self._k1, self._e1, self._e2, self._h1, self._h2,
                      self._dx, self._dy, self._ds + s, self._tilt, self._info)
