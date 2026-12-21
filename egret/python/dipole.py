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
from .fixed_delta_util import FixedDeltaPlane, fixed_delta_jacobian, fixed_delta_map
from .rigor_util import RigorForce
from .coordinate import Coordinate
from .coordinatearray import CoordinateArray
from .envelope import Envelope
from .envelopearray import EnvelopeArray
from .dispersion import Dispersion
from .dispersionarray import DispersionArray
from .drift import Drift
from .linear_magnet_util import STATE_DIM, PlaneStrength, linear_magnet_map
from .geometric_util import (dipole_inhomogeneous_dispersion, dipole_inhomogeneous_dispersion_derivative,
                             dipole_matrix, dipole_matrix_derivative)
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
        return self._with_tracking_settings(Dipole(self._name, self._length, self._angle, self._k1,
                      self._e1, self._e2, self._h1, self._h2,
                      self._dx, self._dy, self._ds, self._tilt, self._info))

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

    def _rigor_curvature(self) -> float:
        '''
        Curvature h = angle / length of the reference path.
        '''
        return self._angle / self._length

    def _rigor_exact_body(self) -> bool:
        '''
        A dipole without a quadrupole component is the exact bend body; under canonical_fixed_delta a
        combined-function dipole has a closed form as well.
        '''
        return self._k1 == 0.0 or self._fixed_delta()

    def _rigor_fixed_delta_closed_form(self) -> bool:
        '''
        A combined-function dipole uses the fixed-delta closed form under canonical_fixed_delta.
        '''
        return self._k1 != 0.0 and self._fixed_delta()

    def _rigor_fixed_delta_drift(self) -> bool:
        '''
        A dipole keeps the exact drift (angle = 0) under canonical_fixed_delta.
        '''
        return False

    def _rigor_exact_map(self, vec: npt.NDArray[np.floating], length: float, beta0_sq: float, want_jacobian: bool) \
            -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Exact bend body for k1 = 0, the fixed-delta closed form (Memo 2026-012) for k1 != 0.
        '''
        if self._k1 == 0.0:
            return self._rigor_body(vec, length, beta0_sq, want_jacobian)
        curvature = self._rigor_curvature()
        plane_x = FixedDeltaPlane(stiffness=curvature * curvature + self._k1, curvature=curvature)
        plane_y = FixedDeltaPlane(stiffness=-self._k1)
        jac = fixed_delta_jacobian(vec, length, beta0_sq, plane_x, plane_y) if want_jacobian else np.eye(STATE_DIM)
        return fixed_delta_map(vec, length, beta0_sq, plane_x, plane_y), jac

    def _rigor_field(self, x: float, y: float) -> RigorForce:
        '''
        Quadrupole component force (-k1 x, k1 y) of the combined-function dipole, in the element frame.
        '''
        return RigorForce(fx=-self._k1 * x, fy=self._k1 * y, gxx=-self._k1, gyy=self._k1)

    def _canonical2_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the map at cood0) of the dipole element.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration. (not used in the dipole class).

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        vec0 = np.zeros(STATE_DIM) if cood0 is None else cood0.vector
        return self._map_vector(vec0, np.array([self._length]))[1][0]

    def _canonical2_local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the dipole element.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        vec0 = np.zeros(STATE_DIM) if cood0 is None else cood0.vector
        s = self.s_array(ds, endpoint)
        return self._map_vector(vec0, s)[1], s

    def _geometric_bend(self) -> Tuple[float, float, float]:
        '''
        Parameters (length, angle, k1) of the geometric dipole formulas.
        '''
        return self._length, self._angle, self._k1

    def _geometric_section_map(self, geometric: npt.NDArray[np.floating], length: float) -> npt.NDArray[np.floating]:
        '''
        Geometric map over a section: M(delta) v + eta0(delta) delta.
        '''
        delta = geometric[5]
        return (dipole_matrix(*self._geometric_bend(), length, delta) @ geometric[:4]
                + dipole_inhomogeneous_dispersion(*self._geometric_bend(), length, delta) * delta)

    def _geometric_section_dispersion(self, geometric: npt.NDArray[np.floating], length: float) \
        -> npt.NDArray[np.floating]:
        '''
        Additive dispersion over a section, the exact delta derivative of the map: eta0 + delta eta0' + M' v.
        '''
        delta = geometric[5]
        return (dipole_inhomogeneous_dispersion(*self._geometric_bend(), length, delta)
                + delta * dipole_inhomogeneous_dispersion_derivative(*self._geometric_bend(), length, delta)
                + dipole_matrix_derivative(*self._geometric_bend(), length, delta) @ geometric[:4])

    def _geometric_map_vector(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Geometric map of the dipole: the v0.3.3 map M(delta) v + eta0(delta) delta.
        '''
        return self._geometric_section_map(geometric, self._length)

    def _geometric_map_vector_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                    endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Geometric map array along the dipole, shape (4, N).
        '''
        return np.array([self._geometric_section_map(geometric, s) for s in self.s_array(ds, endpoint)]).T

    def _geometric_local_transfer_matrix(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrix and additive dispersion (v0.3.3) of the dipole.
        '''
        return (dipole_matrix(*self._geometric_bend(), self._length, geometric[5]),
                self._geometric_section_dispersion(geometric, self._length))

    def _geometric_local_transfer_matrix_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                               endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrices and additive dispersions along the dipole.
        '''
        s_ary = self.s_array(ds, endpoint)
        tmat = np.array([dipole_matrix(*self._geometric_bend(), s, geometric[5]) for s in s_ary])
        disp = np.array([self._geometric_section_dispersion(geometric, s) for s in s_ary])
        return tmat, disp, s_ary

    def _canonical2_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Canonical map of the dipole.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] (not used in the dipole class).

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the dipole.
        '''
        return self._map_vector(vec0, np.array([self._length]))[0][:, 0]

    def _canonical2_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array along the dipole.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        '''
        return self._map_vector(vec0, self.s_array(ds, endpoint))[0]

    def radiation_integrals(self, cood0: Coordinate, evlp0: Envelope, disp0: Dispersion, ds: float = 0.1) \
        -> Tuple[float, float, float]:
        '''
        Calculate radiation integrals.

        Args:
            beta0 BetaFunc: Initial Twiss parameters.
            eta0 npt.NDArray[np.floating]: Initial dispersion [eta_x, eta_x', eta_y, eta_y'].
            ds float: Step size for numerical integration.

        Returns:
            Tuple[float, float, float, float, float, float]: Radiation integrals I2, I4, I5u, I5v, I4u, and I4v.
        '''
        kappa = 1./self.rho
        k = self._k1
        cood, evlp, disp = self.transfer_array(cood0, evlp0, disp0, ds, endpoint=True)
        disp_vec = np.array(disp.vector[:4], dtype=float)
        if self._tracking_method == 'geometric':
            # The geometric dispersion is the derivative of (x, x', y, y') with x' = px / (1 + delta): remove the
            # slope of the orbit from the canonical eta_px = (1 + delta) eta_x' + x'.
            delta = cood.vector[5]
            for idx in (1, 3):
                disp_vec[idx] = (disp_vec[idx] - cood.vector[idx] / (1. + delta)) / (1. + delta)
        dispuv = np.matvec(evlp.T_matrix(), disp_vec.T).T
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
        return self._with_tracking_settings(Dipole(self._name + f'_part_from_{s:.3f}', length, angle, self._k1, self._e1, self._e2, self._h1, self._h2,
                      self._dx, self._dy, self._ds + s, self._tilt, self._info))
