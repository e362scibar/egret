/**
 * @file fixed_delta_util.hpp
 * @brief Closed-form maps of the fixed-delta (canonical_fixed_delta) tracking.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// fixed_delta_util.hpp
//
// Copyright (C) 2026 Hirokazu Maesaka (RIKEN SPring-8 Center)
//
// This file is part of Egret: Engine for General Research in
// Energetic-beam Tracking.
//
// Egret is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include "egret/state.hpp"

/**
 * @brief Closed-form maps of the Hamiltonian expanded only in the transverse variables at a fixed momentum deviation.
 *
 * With P = sqrt(1 + 2 delta + beta0^2 delta^2) a constant of motion, the transverse Hamiltonian of an element with a
 * constant curvature h and a linear transverse field is
 *   H = -P + delta + h (1 - P) x + (px^2 + py^2) / (2 P) + K_x x^2 / 2 + K_y y^2 / 2 - f_x x - f_y y,
 * so that each plane obeys x' = px / P, px' = -K x + f + h (P - 1). The flow is linear in the transverse variables;
 * the path length follows from z' = 1 - P_delta (1 + h x) - P_delta (px^2 + py^2) / (2 P^2), P_delta = dP / d(delta),
 * integrated analytically, so the whole map is the flow of one Hamiltonian (symplectic in 6D). See dynamics_notes
 * Memo 2026-012.
 */
namespace egret::util {

    /// @brief Linear transverse field of one plane in the element frame.
    struct FixedDeltaPlane {
        /// Stiffness K [1/m^2] of px' = -K x + force (h^2 + k1 for the bend plane of a combined-function dipole)
        double stiffness{0.0};
        /// Curvature h [1/m] of the plane (non-zero only in the bend plane); adds the dispersive force h (P - 1)
        double curvature{0.0};
        /// Constant force [1/m] (steering-coil kick divided by the length)
        double force{0.0};
    };

    /**
     * @brief Closed-form map of a linear magnet at a fixed momentum deviation.
     * @param vec Canonical vector (x, px, y, py, z, delta) at the entrance.
     * @param length Length of the magnet [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @param plane_x Field of the (tilted-frame) x plane.
     * @param plane_y Field of the (tilted-frame) y plane.
     * @param tilt Tilt angle [rad] of the magnet about the s axis (the planes are defined in the tilted frame).
     * @return Canonical vector at the exit. NaN components if P^2 is not positive.
     */
    egret::Vector6d fixed_delta_map(const egret::Vector6d &vec, double length, double beta0_sq,
                                    const FixedDeltaPlane &plane_x, const FixedDeltaPlane &plane_y,
                                    double tilt = 0.0) noexcept;

    /**
     * @brief Jacobian of fixed_delta_map (exact derivative by forward-mode differentiation of the closed form).
     * @param vec Canonical vector at the entrance.
     * @param length Length of the magnet [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @param plane_x Field of the (tilted-frame) x plane.
     * @param plane_y Field of the (tilted-frame) y plane.
     * @param tilt Tilt angle [rad].
     * @return 6 x 6 Jacobian.
     */
    egret::Matrix6d fixed_delta_jacobian(const egret::Vector6d &vec, double length, double beta0_sq,
                                         const FixedDeltaPlane &plane_x, const FixedDeltaPlane &plane_y,
                                         double tilt = 0.0) noexcept;

    /**
     * @brief Fixed-delta drift, x += L px / P, with the analytic path-length change.
     * @param vec Canonical vector at the entrance.
     * @param length Drift length [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return Canonical vector at the exit.
     */
    egret::Vector6d fixed_delta_drift_map(const egret::Vector6d &vec, double length, double beta0_sq) noexcept;

    /**
     * @brief Jacobian of fixed_delta_drift_map.
     * @param vec Canonical vector at the entrance.
     * @param length Drift length [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return 6 x 6 Jacobian.
     */
    egret::Matrix6d fixed_delta_drift_jacobian(const egret::Vector6d &vec, double length, double beta0_sq) noexcept;

    /**
     * @brief Right-hand side d(vec)/ds of the fixed-delta equations of motion of a straight element (h = 0).
     * @param vec Canonical vector.
     * @param fx Force in x at (x, y) [1/m].
     * @param fy Force in y at (x, y) [1/m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return d(vec)/ds.
     */
    egret::Vector6d fixed_delta_rhs(const egret::Vector6d &vec, double fx, double fy, double beta0_sq) noexcept;

} // namespace egret::util
