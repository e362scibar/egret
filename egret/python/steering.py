# python/steering.py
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
from ..base.steering import Steering as SteeringABC
from .element import Element
from .coordinate import Coordinate
from .coordinatearray import CoordinateArray
from .envelope import Envelope
from .envelopearray import EnvelopeArray
from .dispersion import Dispersion
from .dispersionarray import DispersionArray
from .drift import Drift
from .drift_util import STATE_DIM
from .rigor_util import RigorForce, rigor_steering_jacobian, rigor_steering_map
import numpy as np
import numpy.typing as npt
from typing import Tuple

class Steering(SteeringABC, Element):
    '''
    Steering magnet class.
    '''

    def __init__(self, name: str, length: float,
                 kick_x: float = 0., kick_y: float = 0.,
                 dx: float = 0., dy: float = 0., ds: float = 0.,
                 tilt: float = 0., info: str = ''):
        '''
        Args:
            name str: Name of the element.
            length float: Length of the element [m].
            kick_x float: Horizontal kick angle [rad].
            kick_y float: Vertical kick angle [rad].
            dx float: Horizontal offset of the element [m].
            dy float: Vertical offset of the element [m].
            ds float: Longitudinal offset of the element [m].
            tilt float: Tilt angle of the element [rad].
            info str: Additional information.
        '''
        super().__init__(name, length, 0.0, dx, dy, ds, tilt, info)
        self._kick_x = kick_x
        self._kick_y = kick_y

    @property
    def kick_x(self) -> float:
        '''
        Horizontal kick angle [rad].
        '''
        return self._kick_x

    @property
    def kick_y(self) -> float:
        '''
        Vertical kick angle [rad].
        '''
        return self._kick_y

    @property
    def kick(self) -> Tuple[float, float]:
        '''
        Return a tuple of horizontal and vertical kick angles [rad].
        '''
        return self._kick_x, self._kick_y

    @kick_x.setter
    def kick_x(self, kick_x: float) -> None:
        '''
        Set horizontal kick angle.

        Args:
            kick_x float: Horizontal kick angle [rad].
        '''
        self._kick_x = kick_x

    @kick_y.setter
    def kick_y(self, kick_y: float) -> None:
        '''
        Set vertical kick angle.

        Args:
            kick_y float: Vertical kick angle [rad].
        '''
        self._kick_y = kick_y

    @kick.setter
    def kick(self, kick: Tuple[float, float]) -> None:
        '''
        Set the steering angles.

        Args:
            kick Tuple[float, float]: Horizontal and vertical kick angles (kick_x, kick_y) [rad].
        '''
        self._kick_x, self._kick_y = kick

    def copy(self) -> Steering:
        '''
        Return a copy of the steering magnet.

        Returns:
            Steering: Copied steering magnet.
        '''
        return self._with_tracking_settings(Steering(self._name, self.length, self._kick_x, self._kick_y,
                        self._dx, self._dy, self._ds, self._tilt, self._info))

    def _tilted_kick(self) -> Tuple[float, float]:
        '''
        Get the tilted kick: the canonical momentum kick (dpx, dpy) over the whole magnet.

        Returns:
            Tuple[float, float]: Tilted kick (dpx, dpy).
        '''
        cosphi, sinphi = np.cos(self.tilt), np.sin(self.tilt)
        return (cosphi * self.kick_x - sinphi * self.kick_y, sinphi * self.kick_x + cosphi * self.kick_y)

    def _rigor_field(self, x: float, y: float) -> RigorForce:
        '''
        Constant kick force (kick / length; the whole kick for a zero-length magnet) in the element frame.
        '''
        kick_x, kick_y = self._tilted_kick()
        inv_length = 1. / self._length if self._length > 0. else 1.
        return RigorForce(fx=kick_x * inv_length, fy=kick_y * inv_length)

    def _rigor_exact_body(self) -> bool:
        '''
        A thick steering magnet (constant force) has a closed-form map.
        '''
        return True

    def _rigor_fixed_delta_drift(self) -> bool:
        '''
        A steering magnet keeps the exact drift under canonical_fixed_delta.
        '''
        return False

    def _rigor_exact_map(self, vec: npt.NDArray[np.floating], length: float, beta0_sq: float, want_jacobian: bool) \
            -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Closed-form map over the given length (see rigor_steering_map).
        '''
        kick_x, kick_y = self._tilted_kick()
        fx, fy = kick_x / self._length, kick_y / self._length
        jac = rigor_steering_jacobian(vec, fx, fy, length, beta0_sq) if want_jacobian else np.eye(STATE_DIM)
        return rigor_steering_map(vec, fx, fy, length, beta0_sq), jac

    def _rigor_acts_on_zero_length(self) -> bool:
        '''
        A zero-length steering magnet applies its kick as a thin kick.
        '''
        return True

    def _fraction(self, s: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Fraction of the kick applied up to s (1 for a zero-length magnet, i.e. a thin kick).
        '''
        if self._length > 0.:
            return s / self._length
        return np.ones_like(s)

    def _map_array(self, vec0: npt.NDArray[np.floating], s: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Exact map of H = (px^2 + py^2) / 2 - (kx x + ky y) / L up to the positions s.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            s npt.NDArray[np.floating]: Positions from the entrance [m], shape (N,).

        Returns:
            npt.NDArray[np.floating]: Canonical vectors of shape (6, N).
        '''
        kx, ky = self._tilted_kick()
        u = self._fraction(s)
        out = np.repeat(np.asarray(vec0, dtype=float)[:, np.newaxis], len(s), axis=1)
        out[0] += vec0[1] * s + 0.5 * kx * s * u
        out[1] += kx * u
        out[2] += vec0[3] * s + 0.5 * ky * s * u
        out[3] += ky * u
        return out

    def _jacobian_array(self, vec0: npt.NDArray[np.floating], s: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Jacobian of the map up to the positions s (the map does not depend on delta).

        Returns:
            npt.NDArray[np.floating]: Jacobians of shape (N, 6, 6).
        '''
        jac = np.repeat(np.eye(6)[np.newaxis, :, :], len(s), axis=0)
        jac[:, 0, 1] = s
        jac[:, 2, 3] = s
        return jac

    def _canonical2_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the map at cood0) of the steering magnet.

        Args:
            cood0 Coordinate: Initial coordinate. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration. (not used in the steering magnet).

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        vec0 = np.zeros(6) if cood0 is None else cood0.vector
        return self._jacobian_array(vec0, np.array([self._length]))[0]

    def _canonical2_local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the steering magnet.

        Args:
            cood0 Coordinate: Initial coordinate. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        vec0 = np.zeros(6) if cood0 is None else cood0.vector
        s = self.s_array(ds, endpoint)
        return self._jacobian_array(vec0, s), s

    def _canonical2_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Canonical map of the steering magnet (uniform transverse kick over its length).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] (not used in the steering magnet).

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the magnet.
        '''
        return self._map_array(vec0, np.array([self._length]))[:, 0]

    def _canonical2_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array along the steering magnet.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        '''
        return self._map_array(vec0, self.s_array(ds, endpoint))

    def _geometric_kick(self, geometric: npt.NDArray[np.floating], s: npt.NDArray[np.floating]) \
        -> npt.NDArray[np.floating]:
        '''
        Kick vectors (0.5 kx s u, kx u, 0.5 ky s u, ky u) over the first s meters at the momentum deviation of the
        geometric state, with the kick scaled by 1 / (1 + delta). Shape (4, N).
        '''
        kx, ky = self._tilted_kick()
        inv_scale = 1.0 / (1.0 + geometric[5])
        u = self._fraction(s)
        kx, ky = kx * inv_scale, ky * inv_scale
        return np.array([0.5 * kx * s * u, kx * u, 0.5 * ky * s * u, ky * u])

    def _geometric_map_vector(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Geometric map of the steering magnet: a uniform kick kick / (1 + delta) over its length.
        '''
        s = np.array([self._length])
        return Drift._geometric_drift_matrix(self._length) @ geometric[:4] + self._geometric_kick(geometric, s)[:, 0]

    def _geometric_map_vector_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                    endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Geometric map array along the steering magnet, shape (4, N).
        '''
        s_ary = self.s_array(ds, endpoint)
        return (Drift._geometric_drift_matrix(s_ary) @ geometric[:4]).T + self._geometric_kick(geometric, s_ary)

    def _geometric_local_transfer_matrix(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrix (drift) and additive dispersion -kick / (1 + delta)^2 of the magnet
        (the exact delta derivative of the kick / (1 + delta) map).
        '''
        s = np.array([self._length])
        return Drift._geometric_drift_matrix(self._length), -self._geometric_kick(geometric, s)[:, 0] / (1. + geometric[5])

    def _geometric_local_transfer_matrix_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                               endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrices and additive dispersions along the steering magnet.
        '''
        s_ary = self.s_array(ds, endpoint)
        return (Drift._geometric_drift_matrix(s_ary), -self._geometric_kick(geometric, s_ary).T / (1. + geometric[5]),
                s_ary)

    def partial_element_from_s(self, s: float) -> Element:
        '''
        Get partial element starting from the specified longitudinal position.
        The kick is the total angle of the magnet, so the remaining part keeps the same field per unit length.

        Args:
            s float: Longitudinal start position [m].

        Returns:
            Element: Partial element starting from the specified longitudinal position.
        '''
        elem = super().partial_element_from_s(s)
        ratio = elem._length / self._length if self._length > 0. else 1.
        elem._kick_x *= ratio
        elem._kick_y *= ratio
        return elem

    def set_steering(self, kick_x: float | None = None, kick_y: float | None = None) -> None:
        '''
        Set the steering angles.

        Args:
            kick_x float: Horizontal deflection angle [rad].
            kick_y float: Vertical deflection angle [rad].
        '''
        if kick_x is not None:
            self._kick_x = kick_x
        if kick_y is not None:
            self._kick_y = kick_y
