# base/nonlinearmultipole.py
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
from ..base.nonlinearmultipole import NonlinearMultipole as NonlinearMultipoleABC
from .element import Element
from .linear_magnet_util import PlaneStrength, linear_magnet_map
from .coordinate import Coordinate
from .envelope import Envelope
from .dispersion import Dispersion
from .coordinatearray import CoordinateArray
from .envelopearray import EnvelopeArray
from .dispersionarray import DispersionArray
from .rigor_util import RigorForce
from .geometric_util import quadrupole_matrix
import numpy as np
import numpy.typing as npt
from typing import Callable, Tuple

GEOMETRIC_IGNORE_THRESHOLD = 1.0e-15
GEOMETRIC_FD_STEP = 1.0e-6  # step of the central differences of the midpoint and rk4 steps

STATE_DIM = 6
MIN_QUAD_STRENGTH = 1.0e-20
YOSHIDA_CBRT2 = 2.0 ** (1.0 / 3.0)


def linear_step(
    vec0: npt.NDArray[np.floating], length: float, k0: complex, k1: complex
) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Exact map and Jacobian of a thick quadrupole with a constant dipole force, expanded about the particle.
    The kick per length is  dpx + j dpy = - k0 - k1 (x - j y)  with x, y measured from the initial position.

    Args:
        vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
        length float: Step length [m].
        k0 complex: Dipole strength [1/m].
        k1 complex: Complex quadrupole strength [1/m^2].

    Returns:
        npt.NDArray[np.floating]: Final canonical vector.
        npt.NDArray[np.floating]: 6x6 Jacobian.
    """
    tilt = 0.5 * np.angle(k1)
    kabs = np.abs(k1)
    force = -k0 * np.exp(-1.0j * tilt)
    rel = np.array(vec0, dtype=float)
    rel[0] = rel[2] = 0.0
    out, jac = linear_magnet_map(
        rel, np.array([length]), PlaneStrength(k=kabs, f=force.real), PlaneStrength(k=-kabs, f=force.imag), tilt
    )
    vec1 = out[:, 0]
    vec1[0] += vec0[0]
    vec1[2] += vec0[2]
    return vec1, jac[0]


class NonlinearMultipole(NonlinearMultipoleABC, Element):
    """
    Base class for nonlinear multipole magnets.
    """

    def __init__(
        self,
        name: str,
        length: float,
        kick_x: float = 0.0,
        kick_y: float = 0.0,
        dx: float = 0.0,
        dy: float = 0.0,
        ds: float = 0.0,
        tilt: float = 0.0,
        info: float = "",
    ) -> None:
        """
        Initialize nonlinear multipole magnet class.

        Args:
            name str: Element name.
            length float: Element length [m].
            kick_x float: Horizontal kick angle of the steering coil [rad].
            kick_y float: Vertical kick angle of the steering coil [rad].
            dx float: Horizontal offset of the element center [m].
            dy float: Vertical offset of the element center [m].
            ds float: Longitudinal offset of the element center [m].
            tilt float: Tilt angle around the beam axis [rad].
            info str: Additional information.
        """
        super().__init__(name, length, 0.0, dx, dy, ds, tilt, info)
        self._kick_x = kick_x
        self._kick_y = kick_y

    @property
    def k0x(self) -> float:
        """
        Horizontal steering strength [1/m].
        """
        return -self._kick_x / self._length

    @property
    def k0y(self) -> float:
        """
        Vertical steering strength [1/m].
        """
        return -self._kick_y / self._length

    @property
    def kick_x(self) -> float:
        """
        Horizontal kick angle of the steering coil [rad].
        """
        return self._kick_x

    @property
    def kick_y(self) -> float:
        """
        Vertical kick angle of the steering coil [rad].
        """
        return self._kick_y

    @k0x.setter
    def k0x(self, k0x: float) -> None:
        """
        Set horizontal steering strength.

        Args:
            k0x float: Horizontal steering strength [1/m].
        """
        self._kick_x = -k0x * self._length

    @k0y.setter
    def k0y(self, k0y: float) -> None:
        """
        Set vertical steering strength.

        Args:
            k0y float: Vertical steering strength [1/m].
        """
        self._kick_y = -k0y * self._length

    @kick_x.setter
    def kick_x(self, kick_x: float) -> None:
        """
        Set horizontal kick angle of the steering coil.

        Args:
            kick_x float: Horizontal kick angle [rad].
        """
        self._kick_x = kick_x

    @kick_y.setter
    def kick_y(self, kick_y: float) -> None:
        """
        Set vertical kick angle of the steering coil.

        Args:
            kick_y float: Vertical kick angle [rad].
        """
        self._kick_y = kick_y

    def partial_element_from_s(self, s: float) -> Element:
        """
        Get partial element starting from the specified longitudinal position.
        The kick is the total angle of the magnet, so the remaining part keeps the same field per unit length.

        Args:
            s float: Longitudinal start position [m].

        Returns:
            Element: Partial element starting from the specified longitudinal position.
        """
        elem = super().partial_element_from_s(s)
        ratio = elem._length / self._length if self._length > 0.0 else 1.0
        elem._kick_x *= ratio
        elem._kick_y *= ratio
        return elem

    def set_steering(self, kick_x: float = None, kick_y: float = None) -> None:
        """
        Set steering coil kick angles.

        Args:
            kick_x float: Horizontal kick angle of the steering coil [rad] or None to leave unchanged.
            kick_y float: Vertical kick angle of the steering coil [rad] or None to leave unchanged.
        """
        if kick_x is not None:
            self._kick_x = kick_x
        if kick_y is not None:
            self._kick_y = kick_y

    def get_k(self, cood: Coordinate) -> Tuple[complex, complex]:
        """
        Calculate the local dipole and quadrupole strengths at the given coordinate.
        The canonical kick per length is  dpx + j dpy = - k0 - k1 (x - j y)  (no dependence on delta).

        Args:
            cood Coordinate: Particle Coordinate.

        Returns:
            complex: Dipole strength [1/m].
            complex: Quadrupole strength [1/m^2].
        """
        raise NotImplementedError("get_k method is not implemented in NonlinearMultipole base class.")

    def _k_at(self, vec: npt.NDArray[np.floating]) -> Tuple[complex, complex]:
        """
        Local strengths at a canonical vector.
        """
        return self.get_k(Coordinate(vec))

    def _rigor_field(self, x: float, y: float) -> RigorForce:
        """
        Force and gradient from get_k() (sextupole, octupole, steering coil), in the element frame.

        The kick per length is dpx + j dpy = -k0 - k1 (dx - j dy) about the point (x, y).
        """
        vec = np.zeros(STATE_DIM)
        vec[0], vec[2] = x, y
        k0, k1 = self._k_at(vec)
        return RigorForce(fx=-k0.real, fy=-k0.imag, gxx=-k1.real, gxy=-k1.imag, gyy=k1.real)

    def step_by_midpoint_method(
        self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True
    ) -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        """
        Single step by the midpoint method.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        """
        k0a, k1a = self._k_at(vec0)
        vec1, _ = linear_step(vec0, ds, k0a, k1a)
        k0b, k1b = self._k_at(vec1)
        vec2, tmat = linear_step(vec0, ds, 0.5 * (k0a + k0b), 0.5 * (k1a + k1b))
        return (tmat if tmatflag else None), vec2

    def step_by_rk4_method(
        self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True
    ) -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        """
        Single step by the 4th-order Runge-Kutta method (strengths averaged with RK4 weights).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        """
        ka = self._k_at(vec0)
        vec1, _ = linear_step(vec0, 0.5 * ds, *ka)
        kb = self._k_at(vec1)
        vec2, _ = linear_step(vec0, 0.5 * ds, *kb)
        kc = self._k_at(vec2)
        vec3, _ = linear_step(vec0, ds, *kc)
        kd = self._k_at(vec3)
        k0 = (ka[0] + 2.0 * kb[0] + 2.0 * kc[0] + kd[0]) / 6.0
        k1 = (ka[1] + 2.0 * kb[1] + 2.0 * kc[1] + kd[1]) / 6.0
        vec4, tmat = linear_step(vec0, ds, k0, k1)
        return (tmat if tmatflag else None), vec4

    def step_by_symplectic1_method(
        self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True
    ) -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        """
        Single step by the 1st-order symplectic integration (kick, then drift).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        """
        k0, k1 = self._k_at(vec0)
        vec1 = np.array(vec0, dtype=float)
        vec1[1] -= k0.real * ds
        vec1[3] -= k0.imag * ds
        vec1[0] += vec1[1] * ds
        vec1[2] += vec1[3] * ds
        tmat = linear_step(vec0, ds, 0.0, k1)[1] if tmatflag else None
        return tmat, vec1

    def step_by_symplectic2_method(
        self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True
    ) -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        """
        Single step by the 2nd-order symplectic integration (drift, kick, drift).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        """
        ds_half = 0.5 * ds
        vec1 = np.array(vec0, dtype=float)
        vec1[0] += vec1[1] * ds_half
        vec1[2] += vec1[3] * ds_half
        k0, k1 = self._k_at(vec1)
        vec1[1] -= k0.real * ds
        vec1[3] -= k0.imag * ds
        vec1[0] += vec1[1] * ds_half
        vec1[2] += vec1[3] * ds_half
        tmat = linear_step(vec0, ds, 0.0, k1)[1] if tmatflag else None
        return tmat, vec1

    def step_by_symplectic4_method(
        self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True
    ) -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        """
        Single step by the 4th-order symplectic integration (Yoshida composition of 2nd-order steps).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        """
        ds_1 = ds / (2.0 - YOSHIDA_CBRT2)
        ds_0 = ds - 2.0 * ds_1
        tmat1, vec1 = self.step_by_symplectic2_method(vec0, ds_1, tmatflag)
        tmat2, vec2 = self.step_by_symplectic2_method(vec1, ds_0, tmatflag)
        tmat3, vec3 = self.step_by_symplectic2_method(vec2, ds_1, tmatflag)
        tmat = tmat3 @ tmat2 @ tmat1 if tmatflag else None
        return tmat, vec3

    def get_step_method(self, method: str) -> Callable:
        """
        Get the single-step integration method.

        Args:
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            Callable: Step method with the signature (vec0, ds, tmatflag) -> (tmat, vec).
        """
        match method:
            case "midpoint":
                return self.step_by_midpoint_method
            case "rk4":
                return self.step_by_rk4_method
            case "symplectic1":
                return self.step_by_symplectic1_method
            case "symplectic2":
                return self.step_by_symplectic2_method
            case "symplectic4":
                return self.step_by_symplectic4_method
            case _:
                raise ValueError(f"Unknown integration method: {method}")

    def get_step(self, ds):
        """
        Calculate the number of steps and step size for integration.

        Args:
            ds float: Maximum step size [m] for integration.

        Returns:
            int: Number of steps.
            float: Step size [m].
        """
        if self._length == 0.0:
            return 0, 0.0
        n_step = int(np.ceil(self._length / ds))
        s_step = self._length / n_step
        return n_step, s_step

    def _n_loop(self, ds: float, endpoint: bool) -> int:
        """
        Number of steps taken for the arrays on the grid of s_array(ds, endpoint).
        """
        n_step, _ = self.get_step(ds)
        return max(n_step - int(not endpoint), 0)

    def _canonical2_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        """
        Transfer matrix (Jacobian of the integrated map) of the multipole magnet.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration.

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        """
        return (
            self._canonical2_local_transfer_matrix_array(cood0, ds, True)[0][-1]
            if self._length != 0.0
            else np.eye(STATE_DIM)
        )

    def _canonical2_local_transfer_matrix_array(
        self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """
        Transfer matrix array along the multipole magnet.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal position array of shape (N,).
        """
        vec = np.zeros(STATE_DIM) if cood0 is None else np.array(cood0.vector, dtype=float)
        _, s_step = self.get_step(ds)
        s = self.s_array(ds, endpoint)
        step_method = self.get_step_method(self._integration_method)
        tmat = np.eye(STATE_DIM)
        tmat_list = [tmat.copy()]
        for _ in range(self._n_loop(ds, endpoint)):
            tmat_step, vec = step_method(vec, s_step, True)
            tmat = tmat_step @ tmat
            tmat_list.append(tmat.copy())
        return np.array(tmat_list), s

    def _canonical2_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        """
        Canonical map of the multipole magnet in the element frame.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] for integration.

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the element.
        """
        n_step, s_step = self.get_step(ds)
        step_method = self.get_step_method(self._integration_method)
        vec = np.array(vec0, dtype=float)
        for _ in range(n_step):
            _, vec = step_method(vec, s_step, False)
        return vec

    def _canonical2_map_vector_array(
        self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True
    ) -> npt.NDArray[np.floating]:
        """
        Canonical map array along the multipole magnet in the element frame.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        """
        _, s_step = self.get_step(ds)
        step_method = self.get_step_method(self._integration_method)
        vec = np.array(vec0, dtype=float)
        vec_list = [vec]
        for _ in range(self._n_loop(ds, endpoint)):
            _, vec = step_method(vec, s_step, False)
            vec_list.append(vec)
        return np.array(vec_list).T

    def _geometric_k(self, vec: npt.NDArray[np.floating], delta: float) -> Tuple[complex, complex]:
        """
        Strengths of the geometric tracking method: get_k() scaled by 1 / (1 + delta) as in v0.3.3.

        Args:
            vec npt.NDArray[np.floating]: Geometric vector (x, x', y, y').
            delta float: Relative momentum deviation.

        Returns:
            complex: Dipole strength [1/m].
            complex: Quadrupole strength [1/m^2].
        """
        vec6 = np.zeros(STATE_DIM)
        vec6[0] = vec[0]
        vec6[2] = vec[2]
        k0, k1 = self.get_k(Coordinate(vec6))
        return k0 / (1.0 + delta), k1 / (1.0 + delta)

    @staticmethod
    def _geometric_quadrupole_step(
        vec0: npt.NDArray[np.floating], length: float, k1: float, k0: complex, tilt: float
    ) -> npt.NDArray[np.floating]:
        """
        Final vector of the v0.3.3 static quadrupole transfer(vec, length, |k1|, k0x, k0y, tilt) for x = y = 0.
        """
        if abs(k1) < GEOMETRIC_IGNORE_THRESHOLD:
            return np.array(
                [
                    vec0[0] + (vec0[1] - 0.5 * k0.real * length) * length,
                    vec0[1] - k0.real * length,
                    vec0[2] + (vec0[3] - 0.5 * k0.imag * length) * length,
                    vec0[3] - k0.imag * length,
                ]
            )
        offset = np.exp(2.0j * tilt) * np.conj(k0) / abs(k1)
        mat = quadrupole_matrix(length, abs(k1), tilt)
        moved = mat @ np.array([offset.real, vec0[1], offset.imag, vec0[3]])
        return np.array([moved[0] - offset.real + vec0[0], moved[1], moved[2] - offset.imag + vec0[2], moved[3]])

    @staticmethod
    def _geometric_drift4(length: float) -> npt.NDArray[np.floating]:
        """
        Drift matrix of (x, x', y, y').
        """
        mat = np.eye(4)
        mat[0, 1] = length
        mat[2, 3] = length
        return mat

    def _geometric_symplectic_step(
        self, vec: npt.NDArray[np.floating], delta: float, ds: float, tmat_flag: bool, disp_flag: bool, half_drift: bool
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None, npt.NDArray[np.floating] | None]:
        """
        Kick-drift (1st order) or drift-kick-drift (2nd order) step of the geometric tracking method, with the exact
        Jacobian of the step and its exact delta derivative.
        """
        cur = np.array(vec, dtype=float)
        ds_half = 0.5 * ds
        if half_drift:
            cur[0] += cur[1] * ds_half
            cur[2] += cur[3] * ds_half
        k0, k1 = self._geometric_k(cur, delta)
        dxp = -k0.real * ds
        dyp = -k0.imag * ds
        cur[1] += dxp
        cur[3] += dyp
        lever = ds_half if half_drift else ds
        cur[0] += cur[1] * lever
        cur[2] += cur[3] * lever
        tmat = None
        if tmat_flag:
            # The force gradient of (k0x, k0y) is [[Re k1, Im k1], [Im k1, -Re k1]]
            kick = np.eye(4)
            kick[1, 0], kick[1, 2] = -ds * k1.real, -ds * k1.imag
            kick[3, 0], kick[3, 2] = -ds * k1.imag, ds * k1.real
            first = self._geometric_drift4(ds_half) if half_drift else np.eye(4)
            tmat = self._geometric_drift4(lever) @ kick @ first
        # d/d(delta) of the kick k0 / (1 + delta) is -kick / (1 + delta)
        disp = np.array([-dxp * lever, -dxp, -dyp * lever, -dyp]) / (1.0 + delta) if disp_flag else None
        return cur, tmat, disp

    def _geometric_strength_averaged_map(
        self, vec: npt.NDArray[np.floating], delta: float, ds: float
    ) -> npt.NDArray[np.floating]:
        """
        Final vector of the midpoint or rk4 step at the momentum deviation delta.
        """
        origin = np.array(vec, dtype=float)
        start = origin.copy()
        start[0] = 0.0
        start[2] = 0.0

        def moved(strength: Tuple[complex, complex], length: float) -> npt.NDArray[np.floating]:
            vec_out = self._geometric_quadrupole_step(
                start, length, abs(strength[1]), strength[0], 0.5 * np.angle(strength[1])
            )
            vec_out[0] += origin[0]
            vec_out[2] += origin[2]
            return vec_out

        k_a = self._geometric_k(origin, delta)
        if self._integration_method == "midpoint":
            k_b = self._geometric_k(moved(k_a, ds), delta)
            k0 = 0.5 * (k_a[0] + k_b[0])
            k1 = 0.5 * (k_a[1] + k_b[1])
        else:
            k_b = self._geometric_k(moved(k_a, 0.5 * ds), delta)
            k_c = self._geometric_k(moved(k_b, 0.5 * ds), delta)
            k_d = self._geometric_k(moved(k_c, ds), delta)
            k0 = (k_a[0] + k_d[0]) / 6.0 + (k_b[0] + k_c[0]) / 3.0
            k1 = (k_a[1] + k_d[1]) / 6.0 + (k_b[1] + k_c[1]) / 3.0
        vec_out = self._geometric_quadrupole_step(start, ds, abs(k1), k0, 0.5 * np.angle(k1))
        vec_out[0] += origin[0]
        vec_out[2] += origin[2]
        return vec_out

    def _geometric_step(
        self, vec: npt.NDArray[np.floating], delta: float, ds: float, tmat_flag: bool, disp_flag: bool
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating] | None, npt.NDArray[np.floating] | None]:
        """
        One integration step of the geometric tracking method with the current integration method (v0.3.3).

        The Jacobian and the additive dispersion (the delta derivative at fixed vector) are those of the step map:
        analytic for the symplectic methods, central differences of the step map for midpoint and rk4 (their
        strengths depend on the intermediate positions, whose derivatives are not available from get_k()).

        Args:
            vec npt.NDArray[np.floating]: Geometric vector (x, x', y, y') at the entrance of the step.
            delta float: Relative momentum deviation.
            ds float: Step size [m].
            tmat_flag bool: Compute the transfer matrix if True.
            disp_flag bool: Compute the additive dispersion if True.

        Returns:
            Final vector, transfer matrix (or None) and additive dispersion (or None).
        """
        method = self._integration_method
        if method == "symplectic1":
            return self._geometric_symplectic_step(vec, delta, ds, tmat_flag, disp_flag, False)
        if method == "symplectic2":
            return self._geometric_symplectic_step(vec, delta, ds, tmat_flag, disp_flag, True)
        if method == "symplectic4":
            a1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
            a0 = 1.0 - 2.0 * a1
            need_tmat = tmat_flag or disp_flag
            vec1, t1, d1 = self._geometric_symplectic_step(vec, delta, a1 * ds, need_tmat, disp_flag, True)
            vec2, t2, d2 = self._geometric_symplectic_step(vec1, delta, a0 * ds, need_tmat, disp_flag, True)
            vec3, t3, d3 = self._geometric_symplectic_step(vec2, delta, a1 * ds, need_tmat, disp_flag, True)
            tmat = t3 @ t2 @ t1 if tmat_flag else None
            disp = t3 @ (t2 @ d1 + d2) + d3 if disp_flag else None
            return vec3, tmat, disp
        if method not in ("midpoint", "rk4"):
            raise ValueError(f"Unknown integration method: {method}")
        vec_out = self._geometric_strength_averaged_map(vec, delta, ds)
        tmat = None
        if tmat_flag:
            tmat = np.zeros((4, 4))
            for column in range(4):
                shift = np.zeros(4)
                shift[column] = GEOMETRIC_FD_STEP
                tmat[:, column] = (
                    self._geometric_strength_averaged_map(vec + shift, delta, ds)
                    - self._geometric_strength_averaged_map(vec - shift, delta, ds)
                ) / (2.0 * GEOMETRIC_FD_STEP)
        disp = None
        if disp_flag:
            disp = (
                self._geometric_strength_averaged_map(vec, delta + GEOMETRIC_FD_STEP, ds)
                - self._geometric_strength_averaged_map(vec, delta - GEOMETRIC_FD_STEP, ds)
            ) / (2.0 * GEOMETRIC_FD_STEP)
        return vec_out, tmat, disp

    def _geometric_map_vector(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        """
        Geometric map of the multipole magnet, integrated step by step.
        """
        n_step, s_step = self.get_step(ds)
        vec = np.array(geometric[:4], dtype=float)
        for _ in range(n_step):
            vec = self._geometric_step(vec, geometric[5], s_step, False, False)[0]
        return vec

    def _geometric_map_vector_array(
        self, geometric: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True
    ) -> npt.NDArray[np.floating]:
        """
        Geometric map array along the multipole magnet, shape (4, N).
        """
        _, s_step = self.get_step(ds)
        vec = np.array(geometric[:4], dtype=float)
        vec_list = [vec]
        for _ in range(self._n_loop(ds, endpoint)):
            vec = self._geometric_step(vec, geometric[5], s_step, False, False)[0]
            vec_list.append(vec)
        return np.array(vec_list).T

    def _geometric_local_transfer_matrix(
        self, geometric: npt.NDArray[np.floating], ds: float = 0.1
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """
        Geometric transfer matrix and additive dispersion (v0.3.3) of the multipole magnet.
        """
        tmat_list, disp_list, _ = self._geometric_local_transfer_matrix_array(geometric, ds, True)
        return tmat_list[-1], disp_list[-1]

    def _geometric_local_transfer_matrix_array(
        self, geometric: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = False
    ) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        """
        Geometric transfer matrices and additive dispersions along the multipole magnet.
        """
        _, s_step = self.get_step(ds)
        s_ary = self.s_array(ds, endpoint)
        vec = np.array(geometric[:4], dtype=float)
        tmat = np.eye(4)
        disp = np.zeros(4)
        tmat_list = [tmat.copy()]
        disp_list = [disp.copy()]
        for _ in range(self._n_loop(ds, endpoint)):
            vec, tmat_step, disp_step = self._geometric_step(vec, geometric[5], s_step, True, True)
            disp = tmat_step @ disp + disp_step
            tmat = tmat_step @ tmat
            tmat_list.append(tmat.copy())
            disp_list.append(disp.copy())
        return np.array(tmat_list), np.array(disp_list), s_ary
