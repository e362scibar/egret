# python/quadrupole.py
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
from ..base.quadrupole import Quadrupole as QuadruopoleABC
from .element import Element
from .coordinate import Coordinate
from .coordinatearray import CoordinateArray
from .envelope import Envelope
from .envelopearray import EnvelopeArray
from .dispersion import Dispersion
from .dispersionarray import DispersionArray
from .drift import Drift
from .rigor_util import RigorForce
from .linear_magnet_util import STATE_DIM, PlaneStrength, linear_magnet_map, rotation6
import numpy as np
import numpy.typing as npt
from typing import Final, Tuple

# Quadrupole gradients below this magnitude [1/m^2] are treated as zero (same threshold as the C++ backend)
K1_IGNORE_THRESHOLD: Final = 1.0e-15

class Quadrupole(QuadruopoleABC, Element):
    '''
    Quadrupole magnet class.
    '''

    def __init__(self, name: str, length: float, k1: float,
                 dx: float = 0., dy: float = 0., ds: float = 0.,
                 tilt: float = 0., info: float = '', kick_x: float = 0.0, kick_y: float = 0.0):
        '''
        Args:
            name str: Name of the quadrupole.
            length float: Length of the quadrupole [m].
            k1 float: Normalized gradient [1/m^2]. (k1 > 0: focusing in horizontal plane)
            dx float: Horizontal offset of the quadrupole [m].
            dy float: Vertical offset of the quadrupole [m].
            ds float: Longitudinal offset of the quadrupole [m].
            tilt float: Tilt angle of the quadrupole [rad]. (+pi/4: skew quadrupole)
            info str: Additional information.
            kick_x float: Horizontal kick angle of the steering coil [rad].
            kick_y float: Vertical kick angle of the steering coil [rad].
        '''
        super().__init__(name, length, 0.0, dx, dy, ds, tilt, info)
        self._k1 = k1
        self._kick_x = kick_x
        self._kick_y = kick_y

    @property
    def k1(self) -> float:
        '''
        Normalized gradient [1/m^2]. (k1 > 0: focusing in horizontal plane)
        '''
        return self._k1

    @k1.setter
    def k1(self, k1: float) -> None:
        '''
        Set normalized gradient [1/m^2]. (k1 > 0: focusing in horizontal plane)

        Args:
            k1 (float): Normalized gradient [1/m^2].
        '''
        self._k1 = k1

    @property
    def k0x(self) -> float:
        '''
        Horizontal steering strength [1/m].
        '''
        return -self._kick_x / self._length

    @property
    def k0y(self) -> float:
        '''
        Vertical steering strength [1/m].
        '''
        return -self._kick_y / self._length

    @property
    def kick_x(self) -> float:
        '''
        Horizontal kick angle of the steering coil [rad].
        '''
        return self._kick_x

    @property
    def kick_y(self) -> float:
        '''
        Vertical kick angle of the steering coil [rad].
        '''
        return self._kick_y

    @k0x.setter
    def k0x(self, k0x: float) -> None:
        '''
        Set horizontal steering strength.

        Args:
            k0x float: Horizontal steering strength [1/m].
        '''
        self._kick_x = -k0x * self._length

    @k0y.setter
    def k0y(self, k0y: float) -> None:
        '''
        Set vertical steering strength.

        Args:
            k0y float: Vertical steering strength [1/m].
        '''
        self._kick_y = -k0y * self._length

    @kick_x.setter
    def kick_x(self, kick_x: float) -> None:
        '''
        Set horizontal kick angle of the steering coil.

        Args:
            kick_x float: Horizontal kick angle [rad].
        '''
        self._kick_x = kick_x

    @kick_y.setter
    def kick_y(self, kick_y: float) -> None:
        '''
        Set vertical kick angle of the steering coil.

        Args:
            kick_y float: Vertical kick angle [rad].
        '''
        self._kick_y = kick_y

    def copy(self) -> Quadrupole:
        '''
        Return a copy of the quadrupole element.

        Returns:
            Quadrupole: Copied quadrupole element.
        '''
        return self._with_tracking_settings(Quadrupole(self._name, self._length, self._k1,
                          self._dx, self._dy, self._ds, self._tilt, self._info, self._kick_x, self._kick_y))

    def _is_zero_gradient(self) -> bool:
        '''
        Whether the quadrupole gradient is negligible, so that the steering kick is a distributed dipole kick.

        Returns:
            bool: True if |k1| is below the threshold.
        '''
        return abs(self._k1) < K1_IGNORE_THRESHOLD

    def rotation_matrix(self) -> npt.NDArray[np.floating]:
        '''
        Rotation matrix of the quadrupole acting on (x, y) and (px, py) (identity on z and delta).

        Returns:
            npt.NDArray[np.floating]: 6x6 rotation matrix.
        '''
        return rotation6(self._tilt)

    def _steering_force(self) -> Tuple[float, float]:
        '''
        Constant canonical force (fx, fy) in the frame rotated by the tilt that realizes the steering kick.

        The kick is produced by a transverse offset c of the magnetic center, fixed at the reference momentum so that
        a particle entering on axis at delta = 0 leaves with the angle change +kick. In the rotated frame the force is
        f = diag(k1, -k1) R c with c = -B^-1 kick, where B is the (px, py) x (x, y) block of the transfer matrix.
        For a negligible gradient the kick is a uniform force kick / L. A zero-length quadrupole has no kick.

        Returns:
            Tuple[float, float]: Force (fx, fy) [1/m] in the rotated frame.

        Raises:
            ValueError: If the transfer block is singular and a kick is requested.
        '''
        kick = np.array([self._kick_x, self._kick_y])
        if not np.any(kick) or self._length == 0.:
            return 0., 0.
        rmat = self.rotation_matrix()
        if self._is_zero_gradient():
            force = rmat[0:4:2, 0:4:2] @ (kick / self._length)
            return float(force[0]), float(force[1])
        strength_x, strength_y = PlaneStrength(k=self._k1), PlaneStrength(k=-self._k1)
        _, jac = linear_magnet_map(np.zeros(STATE_DIM), np.array([self._length]), strength_x, strength_y, self._tilt)
        block = jac[0][1:4:2, 0:3:2]
        if abs(np.linalg.det(block)) < K1_IGNORE_THRESHOLD:
            raise ValueError('Steering kick cannot be realized: the quadrupole transfer block is singular.')
        offset = -np.linalg.solve(block, kick)
        force = np.array([self._k1, -self._k1]) * (rmat[0:4:2, 0:4:2] @ offset)
        return float(force[0]), float(force[1])

    def _plane_strengths(self) -> Tuple[PlaneStrength, PlaneStrength]:
        '''
        Plane strengths of the quadrupole in the frame rotated by the tilt.

        Returns:
            Tuple[PlaneStrength, PlaneStrength]: Horizontal and vertical strengths.
        '''
        force_x, force_y = self._steering_force()
        return PlaneStrength(k=self._k1, f=force_x), PlaneStrength(k=-self._k1, f=force_y)

    def _rigor_field(self, x: float, y: float) -> RigorForce:
        '''
        Quadrupole force with the constant steering force, in the element frame.

        In the frame rotated by the tilt, u = R (x, y), the force is diag(-k, k) u + f; it is rotated back by R^T.
        '''
        strength_x, strength_y = self._plane_strengths()
        cos_tilt, sin_tilt = np.cos(self._tilt), np.sin(self._tilt)
        rot = np.array([[cos_tilt, sin_tilt], [-sin_tilt, cos_tilt]])
        pos_u = rot @ np.array([x, y])
        force_u = np.array([-strength_x.k * pos_u[0] + strength_x.f, -strength_y.k * pos_u[1] + strength_y.f])
        force_xy = rot.T @ force_u
        grad = rot.T @ np.diag([-strength_x.k, -strength_y.k]) @ rot
        return RigorForce(fx=float(force_xy[0]), fy=float(force_xy[1]), gxx=float(grad[0, 0]), gxy=float(grad[0, 1]),
                          gyy=float(grad[1, 1]))

    def _canonical2_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the map at cood0) of the quadrupole.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration. (Not used in the Quadrupole class.)

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        return self._map(cood0, np.array([self._length]))[1][0]

    def _canonical2_local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the quadrupole.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        s = self.s_array(ds, endpoint)
        return self._map(cood0, s)[1], s

    def _map(self, cood0: Coordinate | None, s: npt.NDArray[np.floating]) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Canonical vectors and Jacobians at the positions s, starting from cood0 (zero coordinate if None).

        Args:
            cood0 Coordinate | None: Initial coordinate in the element frame.
            s npt.NDArray[np.floating]: Positions from the entrance [m].

        Returns:
            Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]: Vectors (6, N) and Jacobians (N, 6, 6).
        '''
        vec0 = np.zeros(STATE_DIM) if cood0 is None else cood0.vector
        return self._map_vector(vec0, s)

    def _map_vector(self, vec0: npt.NDArray[np.floating], s: npt.NDArray[np.floating]) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Canonical vectors and Jacobians at the positions s, starting from the vector vec0.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector in the element frame.
            s npt.NDArray[np.floating]: Positions from the entrance [m].

        Returns:
            Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]: Vectors (6, N) and Jacobians (N, 6, 6).
        '''
        strength_x, strength_y = self._plane_strengths()
        return linear_magnet_map(vec0, s, strength_x, strength_y, self._tilt)

    def _canonical2_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Canonical map of the quadrupole.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] (not used in the Quadrupole class).

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the quadrupole.
        '''
        return self._map_vector(vec0, np.array([self._length]))[0][:, 0]

    def _canonical2_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array along the quadrupole.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        '''
        return self._map_vector(vec0, self.s_array(ds, endpoint))[0]

    def set_steering(self, kick_x: float = None, kick_y: float = None) -> None:
        '''
        Set steering coil kick angles.

        Args:
            kick_x float: Horizontal kick angle of the steering coil [rad] or None to leave unchanged.
            kick_y float: Vertical kick angle of the steering coil [rad] or None to leave unchanged.
        '''
        if kick_x is not None:
            self._kick_x = kick_x
        if kick_y is not None:
            self._kick_y = kick_y
