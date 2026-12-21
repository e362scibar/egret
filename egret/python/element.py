# python/element.py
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
from ..base.element import Element as ElementABC
from .object import Object
from .coordinate import Coordinate
from .coordinatearray import CoordinateArray
from .envelope import Envelope
from .envelopearray import EnvelopeArray
from .dispersion import Dispersion
from .dispersionarray import DispersionArray
from .fixed_delta_util import fixed_delta_drift_jacobian, fixed_delta_drift_map
from .rigor_util import RigorForce, ZERO_FORCE, rigor_body, rigor_step, rigor_thin_kick, step_count
from .drift_util import drift_map, drift_jacobian, IDX_DELTA, IDX_Z, STATE_DIM, ZERO_VECTOR
from .geometric_util import (TRANSVERSE_DIM, geometric_jacobian, geometric_jacobian_to_canonical, to_canonical,
                             to_geometric)
import numpy as np
import numpy.typing as npt
from typing import List, Tuple

INTEGRATION_METHODS = ('midpoint', 'rk4', 'symplectic1', 'symplectic2', 'symplectic4')
DEFAULT_INTEGRATION_METHOD = 'symplectic4'
TRACKING_METHODS = ('canonical2', 'canonical_rigor', 'geometric', 'canonical_fixed_delta')
DEFAULT_TRACKING_METHOD = 'canonical_fixed_delta'
ELECTRON_REST_ENERGY_EV = 510998.95

class Element(ElementABC, Object):
    '''
    Base class of an accelerator element.
    '''

    def __init__(self, name: str, length: float, angle: float,
                 dx: float = 0., dy: float = 0., ds: float = 0.,
                 tilt: float = 0., info: str = ''):
        '''
        Initialize the element.

        Args:
            name str: Name of the element.
            length float: Length of the element [m].
            angle float: Bending angle of the element [rad].
            dx float: Horizontal offset of the element [m].
            dy float: Vertical offset of the element [m].
            ds float: Longitudinal offset of the element [m].
            tilt float: Tilt angle of the element [rad].
            info str: Additional information.
        '''
        super().__init__(name)
        self._length = length
        self._angle = angle
        self._dx = dx
        self._dy = dy
        self._ds = ds
        self._tilt = tilt
        self._info = info
        self._indices = None
        self._elements = None
        self._integration_method = DEFAULT_INTEGRATION_METHOD
        self._tracking_method = DEFAULT_TRACKING_METHOD
        self._beam_energy = None

    @property
    def integration_method(self) -> str:
        '''
        Integration method used by the tracking and transfer-matrix functions of this element.

        For a composite element, the value last given to the setter.
        '''
        return self._integration_method

    @integration_method.setter
    def integration_method(self, method: str) -> None:
        '''
        Set the integration method of this element and, for a composite element, of all its descendants.

        Quantities cached by a Ring (closed orbit, optics) are not recomputed; call Ring.update() again.

        Args:
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Raises:
            ValueError: If the method name is unknown.
        '''
        self.set_integration_method(method)

    def set_integration_method(self, method: str) -> None:
        '''
        Set the integration method of this element and all its descendants.

        Args:
            method str: Integration method ('midpoint', 'rk4', 'symplectic{1,2,4}').

        Raises:
            ValueError: If the method name is unknown.
        '''
        if method not in INTEGRATION_METHODS:
            raise ValueError(f'Unknown integration method: {method}')
        self._integration_method = method
        if self._elements is not None:
            for elem in self._elements:
                elem.set_integration_method(method)

    @property
    def tracking_method(self) -> str:
        '''
        Tracking method ('canonical2', 'canonical_rigor', 'canonical_fixed_delta' or 'geometric') of this element.

        For a composite element, the value last given to the setter.
        '''
        return self._tracking_method

    @tracking_method.setter
    def tracking_method(self, method: str) -> None:
        self.set_tracking_method(method)

    def set_tracking_method(self, method: str) -> None:
        '''
        Set the tracking method of this element and all its descendants.

        Quantities cached by a Ring (closed orbit, optics) are not recomputed; call Ring.update() again.

        Args:
            method str: Tracking method ('canonical2', 'canonical_rigor', 'canonical_fixed_delta' or 'geometric').

        Raises:
            ValueError: If the method name is unknown.
        '''
        if method not in TRACKING_METHODS:
            raise ValueError(f'Unknown tracking method: {method}')
        self._tracking_method = method
        if self._elements is not None:
            for elem in self._elements:
                elem.set_tracking_method(method)

    @property
    def beam_energy(self) -> float | None:
        '''
        Beam energy [eV] used to derive beta0 for the canonical_rigor tracking method; None means beta0 = 1.
        '''
        return self._beam_energy

    @beam_energy.setter
    def beam_energy(self, energy: float | None) -> None:
        self.set_beam_energy(energy)

    def set_beam_energy(self, energy: float | None) -> None:
        '''
        Set the beam energy of this element and all its descendants.

        Args:
            energy float | None: Beam energy [eV], or None for beta0 = 1.
        '''
        self._beam_energy = energy
        if self._elements is not None:
            for elem in self._elements:
                elem.set_beam_energy(energy)

    @property
    def beta0(self) -> float:
        '''
        Velocity of the reference particle in units of c, derived from the beam energy (1 if it is unset).

        Raises:
            ValueError: If the beam energy is not larger than the electron rest energy.
        '''
        if self._beam_energy is None:
            return 1.0
        if not self._beam_energy > ELECTRON_REST_ENERGY_EV:
            raise ValueError('The beam energy must exceed the electron rest energy.')
        gamma0 = self._beam_energy / ELECTRON_REST_ENERGY_EV
        return float(np.sqrt(1.0 - 1.0 / (gamma0 * gamma0)))

    @property
    def phase_slip(self) -> float:
        '''
        Phase-slip coefficient 1 - beta0^2 = 1 / gamma0^2: z' = (1 - beta0^2) delta per unit length in canonical2.

        Returns:
            float: (m_e / E)^2, or 0 if the beam energy is unset.

        Raises:
            ValueError: If the beam energy is not larger than the electron rest energy.
        '''
        if self._beam_energy is None:
            return 0.0
        if not self._beam_energy > ELECTRON_REST_ENERGY_EV:
            raise ValueError('The beam energy must exceed the electron rest energy.')
        return float((ELECTRON_REST_ENERGY_EV / self._beam_energy) ** 2)

    def _with_tracking_settings(self, elem: Element) -> Element:
        '''
        Give a newly built element the integration method, tracking method, and beam energy of this element.

        Args:
            elem Element: Newly built element.

        Returns:
            Element: The same element.
        '''
        elem._integration_method = self._integration_method
        elem._tracking_method = self._tracking_method
        elem._beam_energy = self._beam_energy
        return elem

    @property
    def length(self) -> float:
        '''
        Length of the element [m].
        '''
        return self._length

    @property
    def angle(self) -> float:
        '''
        Bending angle of the element [rad].
        '''
        return self._angle

    @property
    def dx(self) -> float:
        '''
        Horizontal offset of the element [m].
        '''
        return self._dx

    @property
    def dy(self) -> float:
        '''
        Vertical offset of the element [m].
        '''
        return self._dy

    @property
    def ds(self) -> float:
        '''
        Longitudinal offset of the element [m].
        '''
        return self._ds

    @property
    def tilt(self) -> float:
        '''
        Tilt angle of the element [rad].
        '''
        return self._tilt

    @property
    def info(self) -> str:
        '''
        Additional information.
        '''
        return self._info

    @property
    def indices(self) -> Tuple[int, ...] | None:
        '''
        Index tuple representing the position of the element in the lattice.
        None for the top element.
        '''
        return self._indices

    @property
    def elements(self) -> List[Element] | None:
        '''
        List of elements (None for single element).
        '''
        return self._elements

    @length.setter
    def length(self, length: float) -> None:
        '''
        Set the length of the element.

        Args:
            length float: Length of the element [m].
        '''
        self._length = length

    @angle.setter
    def angle(self, angle: float) -> None:
        '''
        Set the bending angle of the element.

        Args:
            angle float: Bending angle of the element [rad].
        '''
        self._angle = angle

    @dx.setter
    def dx(self, dx: float) -> None:
        '''
        Set the horizontal offset of the element.

        Args:
            dx float: Horizontal offset of the element [m].
        '''
        self._dx = dx

    @dy.setter
    def dy(self, dy: float) -> None:
        '''
        Set the vertical offset of the element.

        Args:
            dy float: Vertical offset of the element [m].
        '''
        self._dy = dy

    @ds.setter
    def ds(self, ds: float) -> None:
        '''
        Set the longitudinal offset of the element.

        Args:
            ds float: Longitudinal offset of the element [m].
        '''
        self._ds = ds

    @tilt.setter
    def tilt(self, tilt: float) -> None:
        '''
        Set the tilt angle of the element.

        Args:
            tilt float: Tilt angle of the element [rad].
        '''
        self._tilt = tilt

    @info.setter
    def info(self, info: str) -> None:
        '''
        Set the additional information.

        Args:
            info str: Additional information.
        '''
        self._info = info

    def copy(self) -> Element:
        '''
        Create a copy of the element.

        Returns:
            Element: A copy of the element.
        '''
        return self._with_tracking_settings(Element(self._name, self._length, self._angle, self._dx, self._dy, self._ds,
                       self._tilt, self._info))

    def set_indices(self, indices: Tuple[int, ...] | None = None) -> None:
        '''
        Set the index of the element in the lattice.

        Args:
            indices Tuple[int, ...] | None: Index tuple representing the position of the element in the lattice.
        '''
        self._indices = indices
        if self._elements is not None:
            for i, elem in enumerate(self._elements):
                next_indices = indices + (i,) if indices is not None else (i,)
                elem.set_indices(next_indices)

    @classmethod
    def s_array_from_length(cls, length: float, ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Generate longitudinal position array from length.

        Args:
            length float: Length of the element [m].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.
        '''
        if length == 0.0:
            return np.array([0.])
        n = int(np.ceil(length / ds)) + int(endpoint)
        return np.linspace(0., length, n, endpoint)

    def s_array(self, ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Generate longitudinal position array of the element.

        Args:
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Longitudinal position array [m].
        '''
        return self.s_array_from_length(self._length, ds, endpoint)

    def transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix of the element.
        Start point is always the beginning of the element, and the end point is always the end of the element.

        Args:
            cood0 Coordinate: Initial coordinate (not used in the base class).
            ds float: Maximum step size [m] for integration (not used in the base class).

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        cood = self._to_element_frame(cood0)
        vec_parent_in = cood0.vector if cood0 is not None else ZERO_VECTOR
        if self._elements is None:
            tmat_leaf = self._local_transfer_matrix(cood, ds)
            # The exit coordinate is only needed by the geometric offset drift
            vec_out = self.map_vector(cood.vector, ds) if self._ds != 0.0 and self._geometric_offsets() else None
            return self._to_parent_frame(tmat_leaf, vec_parent_in, vec_out)
        tmat = np.eye(6)
        for elem in self._elements:
            tmat = np.dot(elem.transfer_matrix(cood, ds), tmat)
            cood, _, _ = elem.transfer(cood, None, None, ds)
        return self._to_parent_frame(tmat, vec_parent_in, cood.vector)

    def _rigor_curvature(self) -> float:
        '''
        Curvature h [1/m] of the reference path in the element (0 except for a bend).
        '''
        return 0.0

    def _rigor_field(self, x: float, y: float) -> RigorForce:
        '''
        Transverse force F = -grad V per unit length (and its gradient) at (x, y) in the element frame.
        Zero in the base class; leaf classes override it.
        '''
        return ZERO_FORCE

    def _fixed_delta(self) -> bool:
        '''
        Whether the tracking method is canonical_fixed_delta.
        '''
        return self._tracking_method == 'canonical_fixed_delta'

    def _uses_rigor_machinery(self) -> bool:
        '''
        Whether the tracking runs through the rigor machinery (canonical_rigor or canonical_fixed_delta).
        '''
        return self._tracking_method == 'canonical_rigor' or self._fixed_delta()

    def _rigor_fixed_delta_drift(self) -> bool:
        '''
        Whether the straight body of a stepped element is the fixed-delta drift x += L px / P. True under
        canonical_fixed_delta; Drift, Steering and Dipole override it to keep the exact drift.
        '''
        return self._fixed_delta()

    def _rigor_fixed_delta_closed_form(self) -> bool:
        '''
        Whether the element uses the fixed-delta closed form (so its array APIs evaluate it at every position).
        '''
        return False

    def _rigor_body(self, vec: npt.NDArray[np.floating], length: float, beta0_sq: float, want_jacobian: bool) \
            -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Force-free body: a drift, or a bend body for h != 0. Under canonical_fixed_delta a straight body of a stepped
        element is the fixed-delta drift.
        '''
        if self._rigor_curvature() == 0. and self._rigor_fixed_delta_drift():
            jac = fixed_delta_drift_jacobian(vec, length, beta0_sq) if want_jacobian else np.eye(STATE_DIM)
            return fixed_delta_drift_map(vec, length, beta0_sq), jac
        return rigor_body(vec, self._rigor_curvature(), length, beta0_sq, want_jacobian)

    def _rigor_exact_map(self, vec: npt.NDArray[np.floating], length: float, beta0_sq: float, want_jacobian: bool) \
            -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Closed-form map over the given length (the element length for a full pass; used when _rigor_exact_body is
        True) and its Jacobian. The base class is the force-free body.
        '''
        return self._rigor_body(vec, length, beta0_sq, want_jacobian)

    def _rigor_exact_body(self) -> bool:
        '''
        Whether the element-level canonical_rigor map has a closed form (force-free body, or constant force). If so,
        map_vector and transfer_matrix evaluate it in one call and ignore ds and the integration method; trajectories
        inside the element (the array APIs) still follow ds.
        '''
        return False

    def _rigor_supported(self) -> bool:
        '''
        Whether the canonical_rigor tracking method is implemented for this leaf class.
        '''
        return True

    def _rigor_acts_on_zero_length(self) -> bool:
        '''
        Whether a zero-length element still applies its field as a single thin kick.
        '''
        return False

    def _rigor_beta0_sq(self) -> float:
        '''
        Square of the reference velocity, 1 - 1 / gamma0^2 (1 if the beam energy is unset).
        '''
        return 1.0 - self.phase_slip

    def _rigor_check_supported(self, name: str) -> None:
        '''
        Raise if the canonical_rigor tracking method is not implemented for this leaf class.
        '''
        if not self._rigor_supported():
            raise NotImplementedError(
                f'{name}: the canonical_rigor tracking method is not implemented for {self._name} yet.')

    def _rigor_step(self, vec: npt.NDArray[np.floating], ds: float, beta0_sq: float, want_jacobian: bool) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        One canonical_rigor step with the integration method of this element.
        '''
        return rigor_step(vec, ds, beta0_sq, want_jacobian, self._integration_method, self._rigor_curvature(),
                          self._rigor_field, self._rigor_curvature() == 0. and self._rigor_fixed_delta_drift())

    def _rigor_map_vector(self, vec0: npt.NDArray[np.floating], ds: float) -> npt.NDArray[np.floating]:
        '''
        Canonical map of a leaf for the canonical_rigor tracking method.
        '''
        self._rigor_check_supported('map_vector')
        vec = np.array(vec0, dtype=float)
        if self._length == 0.:
            if not self._rigor_acts_on_zero_length():
                return vec
            return rigor_thin_kick(vec, self._rigor_field, False)[0]
        beta0_sq = self._rigor_beta0_sq()
        if self._rigor_exact_body():
            return self._rigor_exact_map(vec, self._length, beta0_sq, False)[0]
        n_step = step_count(self._length, ds)
        step = self._length / n_step
        for _ in range(n_step):
            vec = self._rigor_step(vec, step, beta0_sq, False)[0]
        return vec

    def _rigor_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float, endpoint: bool) \
        -> npt.NDArray[np.floating]:
        '''
        Canonical map array of a leaf for the canonical_rigor tracking method, shape (6, N).
        '''
        self._rigor_check_supported('map_vector_array')
        beta0_sq = self._rigor_beta0_sq()
        s_ary = self.s_array(ds, endpoint)
        vec = np.array(vec0, dtype=float)
        if self._length == 0. and self._rigor_acts_on_zero_length():
            vec = rigor_thin_kick(vec, self._rigor_field, False)[0]
        out = np.empty((STATE_DIM, len(s_ary)))
        out[:, 0] = vec
        if self._rigor_fixed_delta_closed_form():
            # The closed form is evaluated from the entrance at every position, so no step error accumulates
            for i in range(1, len(s_ary)):
                out[:, i] = self._rigor_exact_map(np.array(vec0, dtype=float), s_ary[i], beta0_sq, False)[0]
            return out
        for i in range(len(s_ary) - 1):
            vec = self._rigor_step(vec, s_ary[i + 1] - s_ary[i], beta0_sq, False)[0]
            out[:, i + 1] = vec
        return out

    def _rigor_local_transfer_matrix(self, cood0: Coordinate | None, ds: float) -> npt.NDArray[np.floating]:
        '''
        Element-frame transfer matrix of a leaf for the canonical_rigor tracking method.
        '''
        self._rigor_check_supported('_local_transfer_matrix')
        vec = np.array(cood0.vector if cood0 is not None else np.zeros(STATE_DIM), dtype=float)
        if self._length == 0.:
            if not self._rigor_acts_on_zero_length():
                return np.eye(STATE_DIM)
            return rigor_thin_kick(vec, self._rigor_field, True)[1]
        beta0_sq = self._rigor_beta0_sq()
        if self._rigor_exact_body():
            return self._rigor_exact_map(vec, self._length, beta0_sq, True)[1]
        n_step = step_count(self._length, ds)
        step = self._length / n_step
        tmat = np.eye(STATE_DIM)
        for _ in range(n_step):
            vec, tmat_step = self._rigor_step(vec, step, beta0_sq, True)
            tmat = tmat_step @ tmat
        return tmat

    def _rigor_local_transfer_matrix_array(self, cood0: Coordinate | None, ds: float, endpoint: bool) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Element-frame transfer matrices of a leaf for the canonical_rigor tracking method, shape (N, 6, 6).
        '''
        self._rigor_check_supported('_local_transfer_matrix_array')
        beta0_sq = self._rigor_beta0_sq()
        s_ary = self.s_array(ds, endpoint)
        vec = np.array(cood0.vector if cood0 is not None else np.zeros(STATE_DIM), dtype=float)
        tmat = np.eye(STATE_DIM)
        if self._length == 0. and self._rigor_acts_on_zero_length():
            tmat = rigor_thin_kick(vec, self._rigor_field, True)[1]
        tmats = [tmat]
        if self._rigor_fixed_delta_closed_form():
            for i in range(1, len(s_ary)):
                tmats.append(self._rigor_exact_map(vec, s_ary[i], beta0_sq, True)[1])
            return np.array(tmats), s_ary
        for i in range(len(s_ary) - 1):
            vec, tmat_step = self._rigor_step(vec, s_ary[i + 1] - s_ary[i], beta0_sq, True)
            tmat = tmat_step @ tmat
            tmats.append(tmat)
        return np.array(tmats), s_ary

    def _local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Transfer matrix of an element without sub-elements, in the element frame (no alignment offsets).
        Dispatches on the tracking method; transfer_matrix() adds the offset handling.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m] for integration.

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix.
        '''
        if self._uses_rigor_machinery():
            return self._rigor_local_transfer_matrix(cood0, ds)
        if self._tracking_method == 'geometric':
            return self._geometric_canonical_local_transfer_matrix(cood0, ds)
        tmat = np.array(self._canonical2_local_transfer_matrix(cood0, ds), dtype=float)
        tmat[IDX_Z, IDX_DELTA] += self.phase_slip * self._length
        return tmat

    def _local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array of an element without sub-elements, in the element frame (no alignment offsets).
        Dispatches on the tracking method; transfer_matrix_array() adds the offset handling.

        Args:
            cood0 Coordinate: Initial coordinate in the element frame. Zero coordinate if omitted.
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        if self._uses_rigor_machinery():
            return self._rigor_local_transfer_matrix_array(cood0, ds, endpoint)
        if self._tracking_method == 'geometric':
            return self._geometric_canonical_local_transfer_matrix_array(cood0, ds, endpoint)
        tmat_array, s_array = self._canonical2_local_transfer_matrix_array(cood0, ds, endpoint)
        tmat_array = np.array(tmat_array, dtype=float)
        tmat_array[:, IDX_Z, IDX_DELTA] += self.phase_slip * np.asarray(s_array)
        return tmat_array, s_array

    def _canonical2_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) \
        -> npt.NDArray[np.floating]:
        '''
        Element-frame transfer matrix of a leaf for the canonical2 tracking method. Leaf classes override it.
        '''
        raise NotImplementedError('_local_transfer_matrix method not implemented in the base class.')

    def _canonical2_local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1,
                                                endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Element-frame transfer matrices of a leaf for the canonical2 tracking method. Leaf classes override it.
        '''
        raise NotImplementedError('_local_transfer_matrix_array method not implemented in the base class.')

    def _to_element_frame(self, cood0: Coordinate = None) -> Coordinate:
        '''
        Map a parent-frame coordinate into the element frame: longitudinal drift, then the transverse offsets.
        A zero coordinate is used if cood0 is omitted. The input is not modified.
        '''
        cood, _, _ = self.drift_transfer(self._ds, cood0 if cood0 is not None else Coordinate(), None, None, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        return cood

    def _geometric_offsets(self) -> bool:
        '''
        Whether the longitudinal offset ds is applied as the geometric drift x += L px / (1 + delta).
        '''
        return self._tracking_method == 'geometric'

    def _to_parent_frame(self, tmat: npt.NDArray[np.floating], vec_parent_in: npt.NDArray[np.floating] = None,
                         vec_local_out: npt.NDArray[np.floating] = None) -> npt.NDArray[np.floating]:
        '''
        Convert element-frame transfer matrices (shape (6, 6) or (N, 6, 6)) into parent-frame ones: D(-ds) M D(ds).

        The canonical drift Jacobian is constant; the geometric one depends on (px, py, delta), so the geometric
        conversion evaluates D(ds) at the parent-frame entrance and D(-ds) at the element-frame exit.

        Args:
            tmat npt.NDArray[np.floating]: Element-frame transfer matrices.
            vec_parent_in npt.NDArray[np.floating]: Canonical vector at the entrance in the parent frame, shape (6,)
                (geometric method only).
            vec_local_out npt.NDArray[np.floating]: Canonical vector(s) at the exit in the element frame, shape (6,)
                or (6, N) (geometric method only).
        '''
        if self._ds == 0.0:
            return tmat
        if not self._geometric_offsets():
            # The drift Jacobian is linear, so it does not depend on the coordinate
            return drift_jacobian(-self._ds, ZERO_VECTOR) @ tmat @ drift_jacobian(self._ds, ZERO_VECTOR)
        return (drift_jacobian(-self._ds, vec_local_out, True) @ tmat
                @ drift_jacobian(self._ds, vec_parent_in, True))

    def transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = True) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Transfer matrix array along the element.
        Start point is always the beginning of the element, and the end point is always the end of the element.

        Args:
            cood0 Coordinate: Initial coordinate (not used in the base class).
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Transfer matrix array of shape (N, 6, 6).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        cood = self._to_element_frame(cood0)
        vec_parent_in = cood0.vector if cood0 is not None else ZERO_VECTOR
        # Exit coordinates are only needed by the geometric offset drift
        need_exit_vectors = self._ds != 0.0 and self._geometric_offsets()
        if self._elements is None:
            tmat_leaf, s_leaf = self._local_transfer_matrix_array(cood, ds, endpoint)
            vec_out = self.map_vector_array(cood.vector, ds, endpoint) if need_exit_vectors else None
            return self._to_parent_frame(tmat_leaf, vec_parent_in, vec_out), s_leaf
        tmat = np.eye(6)
        tmat_arrays = []
        vec_out_arrays = []
        s_arrays = []
        s0 = 0.0
        for i, elem in enumerate(self._elements):
            tmat_elem, s_elem = elem.transfer_matrix_array(cood, ds, False)
            if tmat_elem.shape[0] != s_elem.shape[0]:
                raise ValueError(f'transfer_matrix_array: shape mismatch name={elem.name}, len(tmat)={tmat_elem.shape[0]}, len(s)={s_elem.shape[0]}')
            tmat_arrays.append(np.matmul(tmat_elem, tmat))
            if need_exit_vectors:
                vec_out_arrays.append(elem.transfer_array(cood, None, None, ds, False)[0].vector)
            s_arrays.append(s_elem + s0)
            s0 += elem.length
            tmat = elem.transfer_matrix(cood, ds) @ tmat
            cood, _, _ = elem.transfer(cood, None, None, ds)
        if endpoint:
            tmat_arrays.append(tmat[np.newaxis, :, :])
            vec_out_arrays.append(cood.vector[:, np.newaxis])
            s_arrays.append(np.array([s0]))
        vec_out = np.hstack(vec_out_arrays) if need_exit_vectors else None
        return self._to_parent_frame(np.concatenate(tmat_arrays, axis=0), vec_parent_in, vec_out), np.hstack(s_arrays)

    def dispersion(self, cood0: Coordinate = None, ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Additive dispersion vector of the element.
        Start point is always the beginning of the element, and the end point is always the end of the element.

        Args:
            cood0 Coordinate: Initial coordinate (optional).
            ds float: Maximum step size [m] for integration (optional).

        Returns:
            npt.NDArray[np.floating]: Dispersion vector [eta_x, eta_px, eta_y, eta_py, eta_z, 0].
                It is the delta column of the transfer matrix with the (trivial) delta component set to zero.
        '''
        cood = cood0 if cood0 is not None else Coordinate()
        if self._elements is None:
            return self._additive_dispersion(self.transfer_matrix(cood, ds))
        cood, _, _ = self.drift_transfer(self._ds, cood, None, None, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        disp = Dispersion()
        for elem in self._elements:
            cood, _, disp = elem.transfer(cood, None, disp, ds)
        cood.x += self._dx
        cood.y += self._dy
        _, _, disp = self.drift_transfer(-self._ds, cood, None, disp, geometric=self._geometric_offsets())
        return disp.vector

    def dispersion_array(self, cood0: Coordinate = None, ds: float = 0.1, endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Additive dispersion array along the element.
        Start point is always the beginning of the element, and the end point is always the end of the element.

        Args:
            cood0 Coordinate: Initial coordinate (not used in the base class).
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Dispersion array of shape (6, N).
            npt.NDArray[np.floating]: Longitudinal positions [m].
        '''
        cood = cood0 if cood0 is not None else Coordinate()
        if self._elements is None:
            tmat, s = self.transfer_matrix_array(cood, ds, endpoint)
            return self._additive_dispersion_array(tmat), s
        disp = Dispersion()
        cood, _, _ = self.drift_transfer(self._ds, cood, None, None, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        s0 = 0.
        disparray = None
        coodarray = None
        for elem in self._elements:
            # A leaf's additive dispersion is the delta column of its own transfer matrices, so one matrix array
            # serves both parts. A composite child also handles its own offsets in dispersion_array().
            tmat, s_elem = elem.transfer_matrix_array(cood, ds, False)
            if elem.elements is None:
                disp_elem = self._additive_dispersion_array(tmat)
            else:
                disp_elem, s_elem = elem.dispersion_array(cood, ds, False)
            dispvec = disp_elem + np.matmul(tmat, disp.vector).T
            if disparray is None:
                disparray = DispersionArray(dispvec, s_elem + s0)
            else:
                disparray.append(DispersionArray(dispvec, s_elem + s0))
            if self._ds != 0.:
                coodarray_elem, _, _ = elem.transfer_array(cood, None, None, ds, False)
                if coodarray is None:
                    coodarray = coodarray_elem
                else:
                    coodarray.append(coodarray_elem)
            s0 += elem.length
            cood, _, disp = elem.transfer(cood, None, disp, ds)
        if endpoint:
            disparray.append(DispersionArray(disp.vector[:, np.newaxis], np.array([s0])))
            if self._ds != 0.:
                coodarray.append(CoordinateArray(cood.vector[:, np.newaxis], np.array([cood.s])))
        if self._ds != 0.:
            coodarray = CoordinateArray(coodarray.vector + np.array([[self._dx], [0.], [self._dy], [0.], [0.], [0.]]),
                                        coodarray.s)
        _, _, disparray = self.drift_transfer_array(-self._ds, coodarray, None, disparray, geometric=self._geometric_offsets())
        return disparray.vector, disparray.s

    @staticmethod
    def _additive_dispersion(tmat: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Additive dispersion vector of a transfer matrix: its delta column with the trivial delta entry set to zero.

        Args:
            tmat npt.NDArray[np.floating]: 6x6 transfer matrix.

        Returns:
            npt.NDArray[np.floating]: Additive dispersion vector of shape (6,).
        '''
        disp = tmat[:, 5].copy()
        disp[5] = 0.
        return disp

    @staticmethod
    def _additive_dispersion_array(tmat: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Additive dispersion array of transfer matrices.

        Args:
            tmat npt.NDArray[np.floating]: Transfer matrices of shape (N, 6, 6).

        Returns:
            npt.NDArray[np.floating]: Additive dispersion array of shape (6, N).
        '''
        disp = tmat[:, :, 5].T.copy()
        disp[5, :] = 0.
        return disp

    @staticmethod
    def _propagate_dispersion_vector(tmat: npt.NDArray[np.floating], vec: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Propagate a dispersion vector: tmat[:, :5] @ vec[:5] + additive dispersion. The delta entry stays zero.
        '''
        out = tmat[:, :5] @ vec[:5] + tmat[:, 5]
        out[5] = 0.
        return out

    @staticmethod
    def _propagate_dispersion_array(tmat: npt.NDArray[np.floating], vec: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        '''
        Propagate dispersion vectors with per-point transfer matrices.

        Args:
            tmat npt.NDArray[np.floating]: Transfer matrices of shape (N, 6, 6).
            vec npt.NDArray[np.floating]: Dispersion vector of shape (6,) or array of shape (6, N).

        Returns:
            npt.NDArray[np.floating]: Dispersion array of shape (6, N); the delta row stays zero.
        '''
        if vec.ndim == 1:
            out = np.einsum('nij,j->in', tmat[:, :, :5], vec[:5]) + tmat[:, :, 5].T
        else:
            out = np.einsum('nij,jn->in', tmat[:, :, :5], vec[:5, :]) + tmat[:, :, 5].T
        out[5, :] = 0.
        return out

    @classmethod
    def drift_transfer(cls, length: float, cood0: Coordinate = None, evlp0: Envelope = None, disp0: Dispersion = None,
                       geometric: bool = False) \
        -> Tuple[Coordinate, Envelope, Dispersion]:
        '''
        Transfer the coordinate, envelope, and dispersion through a drift space of the specified length.
        This method is used internally for longitudinal offset (ds) of an element.

        Args:
            length float: Length of the drift space [m].
            cood0 Coordinate: Initial coordinate (optional).
            evlp0 Envelope: Initial beam envelope (optional).
            disp0 Dispersion: Initial dispersion (optional).
            geometric bool: If True, use the geometric drift x += L px / (1 + delta).

        Returns:
            Coordinate: Coordinate after the drift space (if cood0 is provided).
            Envelope: Beam envelope after the drift space (if evlp0 is provided).
            Dispersion: Dispersion after the drift space (if disp0 is provided).
        '''
        if length == 0.:
            cood = cood0.copy() if cood0 is not None else None
            evlp = evlp0.copy() if evlp0 is not None else None
            disp = disp0.copy() if disp0 is not None else None
            return cood, evlp, disp
        vec0 = cood0.vector if cood0 is not None else np.zeros(6)
        jac = drift_jacobian(length, vec0, geometric)
        if cood0 is None:
            cood1 = None
        else:
            cood1 = Coordinate(drift_map(length, vec0, geometric), cood0.s)
        if evlp0 is None:
            evlp1 = None
        else:
            tmat = jac[:4, :4]
            leff = tmat[0, 1]
            cov = tmat @ evlp0.cov @ tmat.T
            M = np.array([[1., leff], [0., 1.]])
            M_ = np.array([[1., -leff], [0., 1.]])
            T = M @ evlp0.T @ M_
            dpsix = np.arctan2(leff, evlp0.bu-evlp0.au*leff)
            dpsiy = np.arctan2(leff, evlp0.bv-evlp0.av*leff)
            psix = evlp0.psix + dpsix
            psiy = evlp0.psiy + dpsiy
            evlp1 = Envelope(cov, evlp0.s, T, psix, psiy)
        if disp0 is None:
            disp1 = None
        else:
            disp1 = Dispersion(cls._propagate_dispersion_vector(jac, disp0.vector), disp0.s)
        return cood1, evlp1, disp1

    @classmethod
    def drift_transfer_array(cls, length: float, cood0: CoordinateArray = None, evlp0: EnvelopeArray = None,
                             disp0: DispersionArray = None, geometric: bool = False) \
        -> Tuple[CoordinateArray, EnvelopeArray, DispersionArray]:
        '''
        Transfer the coordinate array, envelope array, and dispersion array through a drift space of the specified length.
        This method is used internally for longitudinal offset (ds) of an element.

        Args:
            length float: Length of the drift space [m].
            cood0 CoordinateArray: Initial coordinate array (optional).
            evlp0 EnvelopeArray: Initial beam envelope array (optional).
            disp0 DispersionArray: Initial dispersion array (optional).
            geometric bool: If True, use the geometric drift x += L px / (1 + delta).

        Returns:
            CoordinateArray: Coordinate array after the drift space (if cood0 is provided).
            EnvelopeArray: Beam envelope array after the drift space (if evlp0 is provided).
            DispersionArray: Dispersion array after the drift space (if disp0 is provided).
        '''
        if length == 0.:
            return cood0, evlp0, disp0
        n = len(evlp0.s) if evlp0 is not None else (len(disp0.s) if disp0 is not None else len(cood0.s))
        vecs = cood0.vector if cood0 is not None else np.zeros((6, n))
        jac = drift_jacobian(length, vecs, geometric)  # (N, 6, 6)
        if cood0 is None:
            cood1 = None
        else:
            cood1 = CoordinateArray(drift_map(length, vecs, geometric), cood0.s)
        if evlp0 is None:
            evlp1 = None
        else:
            tmat = jac[:, :4, :4]
            leff = tmat[:, 0, 1]
            cov = np.einsum('nij,njk,nlk->nil', tmat, evlp0.cov, tmat)
            M = np.zeros((n, 2, 2))
            M[:, 0, 0] = M[:, 1, 1] = 1.
            M[:, 0, 1] = leff
            M_ = M.copy()
            M_[:, 0, 1] = -leff
            T = np.einsum('nij,njk,nkl->nil', M, evlp0.T, M_)
            dpsix = np.arctan2(leff, evlp0.bu-evlp0.au*leff)
            dpsiy = np.arctan2(leff, evlp0.bv-evlp0.av*leff)
            psix = evlp0.psix + dpsix
            psiy = evlp0.psiy + dpsiy
            evlp1 = EnvelopeArray(cov, evlp0.s, T, psix, psiy)
        if disp0 is None:
            disp1 = None
        else:
            dispvec = cls._propagate_dispersion_array(jac, disp0.vector)
            disp1 = DispersionArray(dispvec, disp0.s)
        return cood1, evlp1, disp1

    def transfer(self, cood0: Coordinate, evlp0: Envelope = None, disp0: Dispersion = None, ds: float = 0.1) \
        -> Tuple[Coordinate, Envelope, Dispersion]:
        '''
        Calculate the coordinate, envelope, and dispersion after the element.
        The start point is always the beginning of the element, and the end point is always the end of the element.

        Args:
            cood0 Coordinate: Initial coordinate.
            evlp0 Envelope: Initial beam envelope (optional).
            disp0 Dispersion: Initial dispersion (optional).
            ds float: Maximum step size [m] for integration (not used in the base class).

        Returns:
            Coordinate: Coordinate after the element.
            Envelope: Beam envelope after the element (if evlp0 is provided).
            Dispersion: Dispersion after the element (if disp0 is provided).
        '''
        cood, evlp, disp = self.drift_transfer(self._ds, cood0, evlp0, disp0, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        if self._elements is not None:
            for elem in self._elements:
                cood, evlp, disp = elem.transfer(cood, evlp, disp, ds)
            cood1, evlp1, disp1 = cood, evlp, disp
        else:
            cood1, evlp1, disp1 = self._propagate_leaf(cood, evlp, disp, ds)
        cood1.x += self._dx
        cood1.y += self._dy
        cood1, evlp1, disp1 = self.drift_transfer(-self._ds, cood1, evlp1, disp1, geometric=self._geometric_offsets())
        return cood1, evlp1, disp1

    def map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Canonical map of an element without sub-elements, in the element frame (no alignment offsets).
        Dispatches on the tracking method; the transfer matrix at vec0 is the Jacobian of this map.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m] for integration.

        Returns:
            npt.NDArray[np.floating]: Canonical vector at the end of the element.
        '''
        if self._uses_rigor_machinery():
            return self._rigor_map_vector(vec0, ds)
        if self._tracking_method == 'geometric':
            return self._geometric_canonical_map_vector(vec0, ds)
        out = np.array(self._canonical2_map_vector(vec0, ds), dtype=float)
        out[IDX_Z] += self.phase_slip * self._length * vec0[IDX_DELTA]
        return out

    def _geometric_map_vector(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) \
        -> npt.NDArray[np.floating]:
        '''
        Geometric map of a leaf: (x, x', y, y') after the element. Leaf classes override it.

        Args:
            geometric npt.NDArray[np.floating]: Geometric state (x, x', y, y', z, delta) in the element frame.
            ds float: Maximum step size [m].

        Returns:
            npt.NDArray[np.floating]: Transverse vector (x, x', y, y') at the end of the element, shape (4,).
        '''
        raise NotImplementedError(f'map_vector: the geometric tracking method is not implemented for {self._name}.')

    def _geometric_map_vector_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                    endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Geometric map array of a leaf, shape (4, N). Leaf classes override it.
        '''
        raise NotImplementedError(
            f'map_vector_array: the geometric tracking method is not implemented for {self._name}.')

    def _geometric_local_transfer_matrix(self, geometric: npt.NDArray[np.floating], ds: float = 0.1) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric 4x4 transfer matrix at fixed delta and additive dispersion (shape (4,)) of a leaf.
        Leaf classes override it.
        '''
        raise NotImplementedError(
            f'local_transfer_matrix: the geometric tracking method is not implemented for {self._name}.')

    def _geometric_local_transfer_matrix_array(self, geometric: npt.NDArray[np.floating], ds: float = 0.1,
                                               endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Geometric transfer matrices (N, 4, 4), additive dispersions (N, 4), and positions (N,) of a leaf.
        Leaf classes override it.
        '''
        raise NotImplementedError(
            f'local_transfer_matrix_array: the geometric tracking method is not implemented for {self._name}.')

    @staticmethod
    def _with_transverse(geometric: npt.NDArray[np.floating], transverse: npt.NDArray[np.floating]) \
        -> npt.NDArray[np.floating]:
        '''
        Geometric state(s) with the transverse part replaced; z and delta are unchanged. transverse has shape (4,)
        or (4, N); the result has shape (6,) or (6, N).
        '''
        transverse = np.asarray(transverse, dtype=float)
        out = np.repeat(np.asarray(geometric, dtype=float)[:, np.newaxis], transverse.shape[-1], axis=1) \
            if transverse.ndim == 2 else np.array(geometric, dtype=float)
        out[:TRANSVERSE_DIM] = transverse
        return out

    def _geometric_canonical_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) \
        -> npt.NDArray[np.floating]:
        '''
        Canonical map of a leaf for the geometric tracking method (converts to geometric variables and back).
        '''
        geometric = to_geometric(vec0)
        return to_canonical(self._with_transverse(geometric, self._geometric_map_vector(geometric, ds)))

    def _geometric_canonical_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1,
                                              endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array of a leaf for the geometric tracking method, shape (6, N).
        '''
        geometric = to_geometric(vec0)
        return to_canonical(self._with_transverse(geometric, self._geometric_map_vector_array(geometric, ds, endpoint)))

    def _geometric_canonical_local_transfer_matrix(self, cood0: Coordinate = None, ds: float = 0.1) \
        -> npt.NDArray[np.floating]:
        '''
        Element-frame canonical Jacobian of a leaf for the geometric tracking method.
        '''
        geometric = to_geometric(cood0.vector if cood0 is not None else ZERO_VECTOR)
        tmat, disp = self._geometric_local_transfer_matrix(geometric, ds)
        geometric_out = self._with_transverse(geometric, self._geometric_map_vector(geometric, ds))
        return geometric_jacobian_to_canonical(geometric_jacobian(tmat, disp), geometric, geometric_out)

    def _geometric_canonical_local_transfer_matrix_array(self, cood0: Coordinate = None, ds: float = 0.1,
                                                         endpoint: bool = False) \
        -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
        '''
        Element-frame canonical Jacobians (N, 6, 6) and positions (N,) of a leaf for the geometric tracking method.
        '''
        geometric = to_geometric(cood0.vector if cood0 is not None else ZERO_VECTOR)
        tmat, disp, s_ary = self._geometric_local_transfer_matrix_array(geometric, ds, endpoint)
        geometric_out = self._with_transverse(geometric, self._geometric_map_vector_array(geometric, ds, endpoint))
        return geometric_jacobian_to_canonical(geometric_jacobian(tmat, disp), geometric, geometric_out), s_ary

    def _canonical2_map_vector(self, vec0: npt.NDArray[np.floating], ds: float = 0.1) -> npt.NDArray[np.floating]:
        '''
        Canonical map of a leaf for the canonical2 tracking method. Leaf classes override it.
        '''
        raise NotImplementedError('map_vector method not implemented in the base class.')

    def map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1, endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array along an element without sub-elements, in the element frame (no alignment offsets).
        Dispatches on the tracking method.

        Args:
            vec0 npt.NDArray[np.floating]: Initial canonical vector [x, px, y, py, z, delta].
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            npt.NDArray[np.floating]: Canonical vectors with shape (6, N) on the grid of s_array(ds, endpoint).
        '''
        if self._uses_rigor_machinery():
            return self._rigor_map_vector_array(vec0, ds, endpoint)
        if self._tracking_method == 'geometric':
            return self._geometric_canonical_map_vector_array(vec0, ds, endpoint)
        out = np.array(self._canonical2_map_vector_array(vec0, ds, endpoint), dtype=float)
        out[IDX_Z, :] += self.phase_slip * self.s_array(ds, endpoint) * vec0[IDX_DELTA]
        return out

    def _canonical2_map_vector_array(self, vec0: npt.NDArray[np.floating], ds: float = 0.1,
                                     endpoint: bool = True) -> npt.NDArray[np.floating]:
        '''
        Canonical map array of a leaf for the canonical2 tracking method. Leaf classes override it.
        '''
        raise NotImplementedError('map_vector_array method not implemented in the base class.')

    def _propagate_leaf(self, cood: Coordinate, evlp: Envelope | None, disp: Dispersion | None, ds: float) \
        -> Tuple[Coordinate, Envelope, Dispersion]:
        '''
        Propagate coordinate, envelope, and dispersion through an element without sub-elements (no alignment offsets).
        '''
        cood1 = Coordinate(self.map_vector(cood.vector, ds), cood.s + self._length)
        evlp1 = evlp
        disp1 = disp
        # The Jacobian is only needed for the envelope and the dispersion; skip it for pure tracking
        if evlp1 is not None or disp1 is not None:
            tmat = self._local_transfer_matrix(cood, ds)
            if evlp1 is not None:
                evlp1.transfer(tmat[:4, :4], self._length)
            if disp1 is not None:
                disp1 = Dispersion(self._propagate_dispersion_vector(tmat, disp1.vector), disp1.s + self._length)
        return cood1, evlp1, disp1

    def _propagate_leaf_array(self, cood: Coordinate, evlp: Envelope | None, disp: Dispersion | None,
                              ds: float, endpoint: bool) \
        -> Tuple[CoordinateArray, EnvelopeArray, DispersionArray]:
        '''
        Propagate arrays through an element without sub-elements (no alignment offsets).
        '''
        # The Jacobian array is only needed for the envelope and the dispersion; skip it for pure tracking
        if evlp is None and disp is None:
            s = self.s_array(ds, endpoint)
            return CoordinateArray(self.map_vector_array(cood.vector, ds, endpoint), s + cood.s), None, None
        tmat, s = self._local_transfer_matrix_array(cood, ds, endpoint)
        cood1 = CoordinateArray(self.map_vector_array(cood.vector, ds, endpoint), s + cood.s)
        evlp1 = EnvelopeArray.transport(evlp, tmat[:, :4, :4], s) if evlp is not None else None
        disp1 = None
        if disp is not None:
            disp1 = DispersionArray(self._propagate_dispersion_array(tmat, disp.vector), s + disp.s)
        return cood1, evlp1, disp1

    def transfer_array(self, cood0: Coordinate, evlp0: Envelope = None, disp0: Dispersion = None,
                       ds: float = 0.1, endpoint: bool = True) \
        -> Tuple[CoordinateArray, EnvelopeArray, DispersionArray]:
        '''
        Calculate the coordinate array along the element.
        The start point is always the beginning of the element, and the end point is always the end of the element.

        Args:
            cood0 Coordinate: Initial coordinate.
            evlp0 Envelope: Initial beam envelope (optional).
            disp0 Dispersion: Initial dispersion (optional).
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            CoordinateArray: Coordinate array along the element.
            EnvelopeArray: Beam envelope array along the element (if evlp0 is provided).
            DispersionArray: Dispersion array along the element (if disp0 is provided).
        '''
        cood, evlp, disp = self.drift_transfer(self._ds, cood0, evlp0, disp0, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        if self._elements is not None:
            cood1, evlp1, disp1 = None, None, None
            for elem in self._elements:
                coodarray, evlparray, disparray = elem.transfer_array(cood, evlp, disp, ds, False)
                if cood1 is None:
                    cood1 = coodarray
                else:
                    cood1.append(coodarray)
                    if cood1.vector.shape[1] != cood1.s.shape[0]:
                        raise ValueError(f'transfer_array: shape mismatch name={elem.name}, len(cood)={cood1.vector.shape[1]}, len(s)={cood1.s.shape[0]}')
                if evlp is not None:
                    if evlp1 is None:
                        evlp1 = evlparray
                    else:
                        evlp1.append(evlparray)
                        if evlp1.cov.shape[0] != evlp1.s.shape[0]:
                            raise ValueError(f'transfer_array: shape mismatch name={elem.name}, len(evlp)={evlp1.cov.shape[0]}, len(s)={evlp1.s.shape[0]}')
                if disp is not None:
                    if disp1 is None:
                        disp1 = disparray
                    else:
                        disp1.append(disparray)
                        if disp1.vector.shape[1] != disp1.s.shape[0]:
                            raise ValueError(f'transfer_array: shape mismatch name={elem.name}, len(disp)={disp1.vector.shape[1]}, len(s)={disp1.s.shape[0]}')
                cood, evlp, disp = elem.transfer(cood, evlp, disp, ds)
            if endpoint:
                cood1.append(CoordinateArray(cood.vector[:, np.newaxis], np.array([cood.s])))
                if evlp is not None:
                    evlp1.append(EnvelopeArray(evlp.cov[np.newaxis, :, :], np.array([evlp.s]), evlp.T[np.newaxis, :, :],
                                               np.array([evlp.psix]), np.array([evlp.psiy])))
                if disp is not None:
                    disp1.append(DispersionArray(disp.vector[:, np.newaxis], np.array([disp.s])))
        else:
            cood1, evlp1, disp1 = self._propagate_leaf_array(cood, evlp, disp, ds, endpoint)
        cood1.x += self._dx
        cood1.y += self._dy
        cood1, evlp1, disp1 = self.drift_transfer_array(-self._ds, cood1, evlp1, disp1, geometric=self._geometric_offsets())
        return cood1, evlp1, disp1

    def radiation_integrals(self, cood0: Coordinate, evlp0: Envelope, disp0: Dispersion, ds: float = 0.1) \
        -> Tuple[float, float, float]:
        '''
        Calculate radiation integrals.

        Args:
            cood0 Coordinate: Initial coordinate.
            evlp0 Envelope: Initial envelope.
            disp0 Dispersion: Initial dispersion.
            ds float: Maximum step size [m].

        Returns:
            Tuple[float, float, float, float, float, float]: Radiation integrals I2, I4, I5u, I5v, I4u, and I4v.
        '''
        if self._elements is None:
            return 0., 0., 0., 0., 0., 0.
        I2, I4, I5u, I5v, I4u, I4v = 0., 0., 0., 0., 0., 0.
        cood = cood0.copy()
        evlp = evlp0.copy()
        disp = disp0.copy()
        for elem in self._elements:
            if elem.length == 0.:
                continue
            i2, i4, i5u, i5v, i4u, i4v = elem.radiation_integrals(cood, evlp, disp, ds)
            I2 += i2
            I4 += i4
            I5u += i5u
            I5v += i5v
            I4u += i4u
            I4v += i4v
            cood, evlp, disp = elem.transfer(cood, evlp, disp, ds)
        return I2, I4, I5u, I5v, I4u, I4v

    def get_element_from_s(self, s: float) -> Tuple[Element, float]:
        '''
        Get element and local longitudinal position by longitudinal position.

        Args:
            s float: Longitudinal position [m].

        Returns:
            Element: Element at the specified longitudinal position.
            float: Local longitudinal position in the element [m].
        '''
        if s < 0. or s > self._length or (self._length > 0. and s == self._length):
            raise ValueError(f'Longitudinal position out of range. s={s}, length={self._length}')
        if self._elements is not None:
            s0 = 0.
            for elem in self._elements:
                if s < s0 + elem._length:
                    return elem.get_element_from_s(s - s0)
                s0 += elem._length
            raise ValueError(f'Longitudinal position out of range. s={s}, length={self._length}')
        else:
            return self, s

    def partial_element_from_s(self, s: float) -> Element:
        '''
        Get partial element starting from the specified longitudinal position.
        This method is only for elements without sub-elements.

        Args:
            s float: Longitudinal start position [m].

        Returns:
            Element: Partial element starting from the specified longitudinal position.
        '''
        if s < 0. or s > self._length:
            raise ValueError(f'Longitudinal position out of range. s={s}, length={self._length}')
        if self._elements is not None:
            raise RuntimeError("partial_element_from_s is only for elements without sub-elements.")
        elem = self.copy()
        elem._length -= s
        return elem

    def transfer_matrix_from_s(self, s: float, cood0: Coordinate = Coordinate(), ds: float = 0.1) \
        -> npt.NDArray[np.floating]:
        '''
        Transfer matrices from the given longitudinal position to the end of the element.

        Args:
            s float: Longitudinal position [m].
            cood0 Coordinate: Initial coordinate (not used in the base class).
            ds float: Maximum step size [m] for integration (not used in the base class).

        Returns:
            npt.NDArray[np.floating]: 6x6 transfer matrix from s to the end of the element.
        '''
        if s < 0. or s > self._length:
            raise ValueError(f'Longitudinal position out of range. s={s}, length={self._length}')
        cood, _, _ = self.drift_transfer(self._ds, cood0, None, None, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        if self._elements is not None:
            s0 = 0.
            for elem in self._elements:
                if s >= s0 and s < s0 + elem._length:
                    tmat = elem.transfer_matrix_from_s(s - s0, cood, ds)
                    cood, _, _ = elem.transfer_from_s(s - s0, cood, None, None, ds)
                elif s < s0:
                    tmat_elem = elem.transfer_matrix(cood, ds)
                    tmat = np.dot(tmat_elem, tmat)
                    cood, _, _ = elem.transfer(cood, ds=ds)
                s0 += elem._length
            return self._to_parent_frame(tmat, cood0.vector, cood.vector)
        else:
            elem = self.partial_element_from_s(s)
            vec_out = elem.map_vector(cood.vector, ds) if self._ds != 0.0 and self._geometric_offsets() else None
            return self._to_parent_frame(elem._local_transfer_matrix(cood, ds), cood0.vector, vec_out)

    def transfer_from_s(self, s: float, cood0: Coordinate, evlp0: Envelope = None, disp0: Dispersion = None, ds: float = 0.1) \
        -> Tuple[Coordinate, Envelope, Dispersion]:
        '''
        Calculate the coordinate, envelope, and dispersion from the specified start point to the end of the element.

        Args:
            s float: Longitudinal start position [m].
            cood0 Coordinate: Initial coordinate.
            evlp0 Envelope: Initial beam envelope (optional).
            disp0 Dispersion: Initial dispersion (optional).
            ds float: Maximum step size [m] for integration (not used in the base class).

        Returns:
            Coordinate: Coordinate after the element.
            Envelope: Beam envelope after the element (if evlp0 is provided).
            Dispersion: Dispersion after the element (if disp0 is provided).
        '''
        if s < 0. or s > self._length:
            raise ValueError(f'Initial coordinate s out of range. s={s}, length={self._length}')
        cood, evlp, disp = self.drift_transfer(self._ds, cood0, evlp0, disp0, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        if self._elements is not None:
            s0 = 0.
            for elem in self._elements:
                if s >= s0 and s < s0 + elem._length:
                    cood, evlp, disp = elem.transfer_from_s(s - s0, cood, evlp, disp, ds)
                elif s < s0:
                    cood, evlp, disp = elem.transfer(cood, evlp, disp, ds)
                s0 += elem._length
            cood1, evlp1, disp1 = cood, evlp, disp
        else:
            elem = self.partial_element_from_s(s)
            cood1, evlp1, disp1 = elem._propagate_leaf(cood, evlp, disp, ds)
        cood1.x += self._dx
        cood1.y += self._dy
        cood1, evlp1, disp1 = self.drift_transfer(-self._ds, cood1, evlp1, disp1, geometric=self._geometric_offsets())
        return cood1, evlp1, disp1

    def transfer_array_from_s(self, s: float, cood0: Coordinate, evlp0: Envelope = None, disp0: Dispersion = None,
                              ds: float = 0.1, endpoint: bool = True) \
        -> Tuple[CoordinateArray, EnvelopeArray, DispersionArray]:
        '''
        Calculate the coordinate array, envelope array, and dispersion array along the element from the specified start point to the end of the element.

        Args:
            s float: Longitudinal start position [m].
            cood0 Coordinate: Initial coordinate.
            evlp0 Envelope: Initial beam envelope (optional).
            disp0 Dispersion: Initial dispersion (optional).
            ds float: Maximum step size [m].
            endpoint bool: If True, include the endpoint.

        Returns:
            CoordinateArray: Coordinate array along the element.
            EnvelopeArray: Beam envelope array along the element (if evlp0 is provided).
            DispersionArray: Dispersion array along the element (if disp0 is provided).
        '''
        if s < 0. or s > self._length:
            raise ValueError(f'Initial coordinate s out of range. s={s}, length={self._length}')
        cood, evlp, disp = self.drift_transfer(self._ds, cood0, evlp0, disp0, geometric=self._geometric_offsets())
        cood.x -= self._dx
        cood.y -= self._dy
        if self._elements is not None:
            s0 = 0.
            for elem in self._elements:
                if s >= s0 and s < s0 + elem._length:
                    cood1, evlp1, disp1 = elem.transfer_array_from_s(s - s0, cood, evlp, disp, ds, False)
                    cood, evlp, disp = elem.transfer_from_s(s - s0, cood, evlp, disp, ds)
                elif s < s0:
                    coodarray, evlparray, disparray = elem.transfer_array(cood, evlp, disp, ds, False)
                    cood, evlp, disp = elem.transfer(cood, evlp, disp, ds)
                    cood1.append(coodarray)
                    if evlparray is not None:
                        evlp1.append(evlparray)
                    if disparray is not None:
                        disp1.append(disparray)
                s0 += elem._length
            if cood1 is None:
                cood1 = CoordinateArray(cood.vector[:, np.newaxis], np.array([cood.s]))
                if evlp is not None:
                    evlp1 = EnvelopeArray(evlp.cov[np.newaxis, :, :], np.array([evlp.s]), evlp.T[np.newaxis, :, :],
                                          np.array([evlp.psix]), np.array([evlp.psiy]))
                if disp is not None:
                    disp1 = DispersionArray(disp.vector[:, np.newaxis], np.array([disp.s]))
            elif endpoint:
                cood1.append(CoordinateArray(cood.vector[:, np.newaxis], np.array([cood.s])))
                if evlp is not None:
                    evlp1.append(EnvelopeArray(evlp.cov[np.newaxis, :, :], np.array([evlp.s]), evlp.T[np.newaxis, :, :],
                                               np.array([evlp.psix]), np.array([evlp.psiy])))
                if disp is not None:
                    disp1.append(DispersionArray(disp.vector[:, np.newaxis], np.array([disp.s])))
        else:
            elem = self.partial_element_from_s(s)
            cood1, evlp1, disp1 = elem._propagate_leaf_array(cood, evlp, disp, ds, endpoint)
        cood1.x += self._dx
        cood1.y += self._dy
        cood1, evlp1, disp1 = self.drift_transfer_array(-self._ds, cood1, evlp1, disp1, geometric=self._geometric_offsets())
        return cood1, evlp1, disp1

    def get_element(self, indices: int | Tuple[int, ...]) -> Element:
        '''
        Get element by index or tuple of indices.

        Args:
            indices int or tuple of int: Index or tuple of indices.

        Returns:
            Element: Element at the specified index.
        '''
        if isinstance(indices, int):
            return self._elements[indices]
        elif isinstance(indices, tuple):
            if not isinstance(indices[0], int):
                raise TypeError('Index must be int or tuple of int.')
            if len(indices) > 1 and self._elements[indices[0]]._elements is not None:
                return self._elements[indices[0]].get_element(indices[1:])
            else:
                return self._elements[indices[0]]
        else:
            raise TypeError('Index must be int or tuple of int.')

    def set_element(self, indices: int | Tuple[int, ...], element: Element) -> None:
        '''
        Set element by index or tuple of indices.

        Args:
            indices int or tuple of int: Index or tuple of indices.
            element Element: Element to set.
        '''
        if isinstance(indices, int):
            if element.indices is None or len(element.indices) <= 1:
                element.set_indices((indices,))
            self._elements[indices] = element
        elif isinstance(indices, tuple):
            if not isinstance(indices[0], int):
                raise TypeError('Index must be int or tuple of int.')
            if element.indices is None or len(element.indices) <= len(indices):
                element.set_indices(indices)
            if len(indices) > 1 and self._elements[indices[0]]._elements is not None:
                self._elements[indices[0]].set_element(indices[1:], element)
            else:
                self._elements[indices[0]] = element
        else:
            raise TypeError('Index must be int or tuple of int.')

    def get_s(self, element: Element | int | Tuple[int, ...]) -> float:
        '''
        Get longitudinal position by Element, index or tuple of indices.

        Args:
            element Element, int or tuple of int: Element, index or tuple of indices.

        Returns:
            float: Longitudinal position [m].
        '''
        if isinstance(element, Element):
            return self.get_s(element.indices)
        elif isinstance(element, int):
            indices = element
            if indices < 0 or indices >= len(self._elements):
                raise IndexError('Index out of range.')
            s = 0.
            for i in range(indices):
                s += self._elements[i].length
            return s
        elif isinstance(element, tuple):
            indices = element
            if not isinstance(indices[0], int):
                raise TypeError('Index must be int or tuple of int.')
            if indices[0] < 0 or indices[0] >= len(self._elements):
                raise IndexError('Index out of range.')
            s = 0.
            for i in range(indices[0]):
                s += self._elements[i].length
            if len(indices) > 1 and self._elements[indices[0]]._elements is not None:
                s += self._elements[indices[0]].get_s(indices[1:])
            elif len(indices) > 1:
                raise IndexError(f'Dimension of index is out of range. indices={indices}, element={self._elements[indices[0]]}')
            return s
        else:
            raise TypeError('Argument must be Element, int or tuple of int.')

    def find_index(self, name: str | Tuple[str, ...]) -> List[Tuple[int, ...]]:
        '''
        Find indices of elements starting with a given name.

        Args:
            name str | tuple of str: Name of the element.

        Returns:
            List[Tuple[int, ...]]: List of index tuples of matching elements.
        '''
        index_list = []
        for i,elem in enumerate(self._elements):
            if elem._elements is not None:
                try:
                    sub_index_list = elem.find_index(name)
                    index_list += [((i,) + idx) for idx in sub_index_list]
                except KeyError:
                    continue
            elif isinstance(name, str) and elem.name.startswith(name):
                index_list.append((i,))
            elif isinstance(name, tuple):
                for n in name:
                    if elem.name.startswith(n):
                        index_list.append((i,))
                        break
        if len(index_list) == 0:
            raise KeyError(f'Element starting with name {name} not found.')
        return index_list

