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
import numpy as np
import numpy.typing as npt
from typing import Callable, Tuple

STATE_DIM = 6
MIN_QUAD_STRENGTH = 1.e-20
YOSHIDA_CBRT2 = 2.0**(1.0/3.0)


def linear_step(vec0: npt.NDArray[np.floating], length: float, k0: complex, k1: complex) \
    -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    '''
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
    '''
    tilt = 0.5 * np.angle(k1)
    kabs = np.abs(k1)
    force = -k0 * np.exp(-1.j * tilt)
    rel = np.array(vec0, dtype=float)
    rel[0] = rel[2] = 0.0
    out, jac = linear_magnet_map(rel, np.array([length]), PlaneStrength(k=kabs, f=force.real),
                                 PlaneStrength(k=-kabs, f=force.imag), tilt)
    vec1 = out[:, 0]
    vec1[0] += vec0[0]
    vec1[2] += vec0[2]
    return vec1, jac[0]

class NonlinearMultipole(NonlinearMultipoleABC, Element):
    '''
    Base class for nonlinear multipole magnets.
    '''

    def __init__(self, name: str, length: float, kick_x: float = 0.0, kick_y: float = 0.0,
                 dx: float = 0.0, dy: float = 0.0, ds: float = 0.0,
                 tilt: float = 0., info: float = '') -> None:
        '''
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
        '''
        super().__init__(name, length, 0.0, dx, dy, ds, tilt, info)
        self._kick_x = kick_x
        self._kick_y = kick_y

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

    def get_k(self, cood: Coordinate) -> Tuple[complex, complex]:
        '''
        Calculate the local dipole and quadrupole strengths at the given coordinate.
        The canonical kick per length is  dpx + j dpy = - k0 - k1 (x - j y)  (no dependence on delta).

        Args:
            cood Coordinate: Particle Coordinate.

        Returns:
            complex: Dipole strength [1/m].
            complex: Quadrupole strength [1/m^2].
        '''
        raise NotImplementedError('get_k method is not implemented in NonlinearMultipole base class.')

    def _k_at(self, vec: npt.NDArray[np.floating]) -> Tuple[complex, complex]:
        '''
        Local strengths at a canonical vector.
        '''
        return self.get_k(Coordinate(vec))

    def step_by_midpoint_method(self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True) \
        -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        '''
        Single step by the midpoint method.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        '''
        k0a, k1a = self._k_at(vec0)
        vec1, _ = linear_step(vec0, ds, k0a, k1a)
        k0b, k1b = self._k_at(vec1)
        vec2, tmat = linear_step(vec0, ds, 0.5 * (k0a + k0b), 0.5 * (k1a + k1b))
        return (tmat if tmatflag else None), vec2

    def step_by_rk4_method(self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True) \
        -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        '''
        Single step by the 4th-order Runge-Kutta method (strengths averaged with RK4 weights).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        '''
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

    def step_by_symplectic1_method(self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True) \
        -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        '''
        Single step by the 1st-order symplectic integration (kick, then drift).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        '''
        k0, k1 = self._k_at(vec0)
        vec1 = np.array(vec0, dtype=float)
        vec1[1] -= k0.real * ds
        vec1[3] -= k0.imag * ds
        vec1[0] += vec1[1] * ds
        vec1[2] += vec1[3] * ds
        tmat = linear_step(vec0, ds, 0.0, k1)[1] if tmatflag else None
        return tmat, vec1

    def step_by_symplectic2_method(self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True) \
        -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        '''
        Single step by the 2nd-order symplectic integration (drift, kick, drift).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        '''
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

    def step_by_symplectic4_method(self, vec0: npt.NDArray[np.floating], ds: float, tmatflag: bool = True) \
        -> Tuple[npt.NDArray[np.floating] | None, npt.NDArray[np.floating]]:
        '''
        Single step by the 4th-order symplectic integration (Yoshida composition of 2nd-order steps).

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector.
            ds float: Step size [m].
            tmatflag bool: Return the 6x6 transfer matrix if True, else None.

        Returns:
            6x6 transfer matrix or None, and the final canonical vector.
        '''
        ds_1 = ds / (2.0 - YOSHIDA_CBRT2)
        ds_0 = ds - 2.0 * ds_1
        tmat1, vec1 = self.step_by_symplectic2_method(vec0, ds_1, tmatflag)
        tmat2, vec2 = self.step_by_symplectic2_method(vec1, ds_0, tmatflag)
        tmat3, vec3 = self.step_by_symplectic2_method(vec2, ds_1, tmatflag)
        tmat = tmat3 @ tmat2 @ tmat1 if tmatflag else None
        return tmat, vec3

    def get_step_method(self, method: str) -> Callable:
        '''
        Get the single-step integration method.

        Args:
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            Callable: Step method with the signature (vec0, ds, tmatflag) -> (tmat, vec).
        '''
        match method:
            case 'midpoint':
                return self.step_by_midpoint_method
            case 'rk4':
                return self.step_by_rk4_method
            case 'symplectic1':
                return self.step_by_symplectic1_method
            case 'symplectic2':
                return self.step_by_symplectic2_method
            case 'symplectic4':
                return self.step_by_symplectic4_method
            case _:
                raise ValueError(f'Unknown integration method: {method}')

    def get_step(self, ds):
        '''
        Calculate the number of steps and step size for integration.

        Args:
            ds float: Maximum step size [m] for integration.

        Returns:
            int: Number of steps.
            float: Step size [m].
        '''
        if self._length == 0.:
            return 0, 0.0
        n_step = int(np.ceil(self._length / ds))
        s_step = self._length / n_step
        return n_step, s_step

    def _n_loop(self, ds: float, endpoint: bool) -> int:
        '''
        Number of steps taken for the arrays on the grid of s_array(ds, endpoint).
        '''
        n_step, _ = self.get_step(ds)
        return max(n_step - int(not endpoint), 0)

    def transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1, method: str = 'symplectic4') -> npt.NDArray[np.floating]:
        '''
        Transfer matrix (Jacobian of the integrated map) of the multipole magnet.

        Args:
            cood0 Coordinate: Initial coordinate in the lab frame (offsets are applied). Zero element-frame coordinate if omitted.
            ds float: Maximum step size [m] for integration.
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        return self.transfer_matrix_array(cood0, ds, True, method)[0][-1] if self._length != 0.0 else np.eye(STATE_DIM)

    def transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False, method: str = 'symplectic4') \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the multipole magnet.

        Args:
            cood0 Coordinate: Initial coordinate in the lab frame (offsets are applied). Zero element-frame coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal position array of shape (N,).
        '''
        vec = np.zeros(STATE_DIM)
        if cood0 is not None:
            # Evaluate the Jacobian at the point in the element frame: apply the longitudinal and transverse offsets
            cood, _, _ = self.drift_transfer(self._ds, cood0, None, None)
            cood.x -= self._dx
            cood.y -= self._dy
            vec = np.array(cood.vector, dtype=float)
        _, s_step = self.get_step(ds)
        s = self.s_array(ds, endpoint)
        step_method = self.get_step_method(method)
        tmat = np.eye(STATE_DIM)
        tmat_list = [tmat.copy()]
        for _ in range(self._n_loop(ds, endpoint)):
            tmat_step, vec = step_method(vec, s_step, True)
            tmat = tmat_step @ tmat
            tmat_list.append(tmat.copy())
        return np.array(tmat_list), s

    def map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, method: str = 'symplectic4') -> npt.NDArray[np.floating]:
        '''
        Canonical map of the multipole magnet in the element frame.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] for integration.
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the element.
        '''
        n_step, s_step = self.get_step(ds)
        step_method = self.get_step_method(method)
        vec = np.array(vec0, dtype=float)
        for _ in range(n_step):
            _, vec = step_method(vec, s_step, False)
        return vec

    def map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True,
                         method: str = 'symplectic4') -> npt.NDArray[np.floating]:
        '''
        Canonical map array along the multipole magnet in the element frame.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N).
        '''
        _, s_step = self.get_step(ds)
        step_method = self.get_step_method(method)
        vec = np.array(vec0, dtype=float)
        vec_list = [vec]
        for _ in range(self._n_loop(ds, endpoint)):
            _, vec = step_method(vec, s_step, False)
            vec_list.append(vec)
        return np.array(vec_list).T
