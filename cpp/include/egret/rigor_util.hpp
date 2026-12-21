/**
 * @file rigor_util.hpp
 * @brief Building blocks of the exact-Hamiltonian (canonical_rigor) tracking.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// rigor_util.hpp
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

#include <cstddef>

#include "egret/state.hpp"

/**
 * @brief Exact-Hamiltonian building blocks. With P = sqrt(1 + 2 delta + beta0^2 delta^2 - px^2 - py^2) the
 *        Hamiltonian is H = delta - (1 + h x) P + h x + h^2 x^2 / 2 + V(x, y), where h is the curvature and V the
 *        potential of the transverse field. The force F = -grad V is supplied per unit length.
 */
namespace egret::util {

    /// @brief Transverse force F = -grad V per unit length at a point, and its gradient dF_i / dx_j.
    struct RigorForce {
        /// Force in x [1/m]
        double fx{0.0};
        /// Force in y [1/m]
        double fy{0.0};
        /// dFx/dx
        double gxx{0.0};
        /// dFx/dy = dFy/dx
        double gxy{0.0};
        /// dFy/dy
        double gyy{0.0};
    };

    /**
     * @brief Number of equal steps used to cover an element of the given length.
     * @param length Element length [m].
     * @param ds Maximum step size [m].
     * @return ceil(|length| / |ds|); zero for a zero-length element.
     */
    std::size_t step_count(double length, double ds) noexcept;

    /**
     * @brief Exact map of the drift Hamiltonian H = delta - P.
     * @param vec Canonical vector (x, px, y, py, z, delta).
     * @param length Drift length [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return Canonical vector after the drift. NaN components if P^2 is not positive (particle lost).
     */
    egret::Vector6d rigor_drift_map(const egret::Vector6d &vec, double length, double beta0_sq) noexcept;

    /**
     * @brief Jacobian of rigor_drift_map at the given vector.
     * @param vec Canonical vector at the entrance of the drift.
     * @param length Drift length [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return 6 x 6 Jacobian.
     */
    egret::Matrix6d rigor_drift_jacobian(const egret::Vector6d &vec, double length, double beta0_sq) noexcept;

    /**
     * @brief Exact map of the bend-body Hamiltonian H = delta - (1 + h x) P + h x + h^2 x^2 / 2 (h != 0).
     *
     * In the bend plane the particle moves on a circle about the point (u0 - P, px) / h of the local frame; the exit
     * is the intersection with the exit plane. The vertical motion is a drift with the same path length.
     * @param vec Canonical vector at the entrance.
     * @param curvature Curvature h [1/m], not zero.
     * @param length Arc length of the reference path [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return Canonical vector at the exit. NaN components if the particle is lost.
     */
    egret::Vector6d rigor_bend_map(const egret::Vector6d &vec, double curvature, double length,
                                   double beta0_sq) noexcept;

    /**
     * @brief Jacobian of rigor_bend_map (exact derivative, by forward-mode differentiation of the closed form).
     * @param vec Canonical vector at the entrance.
     * @param curvature Curvature h [1/m], not zero.
     * @param length Arc length of the reference path [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return 6 x 6 Jacobian.
     */
    egret::Matrix6d rigor_bend_jacobian(const egret::Vector6d &vec, double curvature, double length,
                                        double beta0_sq) noexcept;

    /**
     * @brief Exact map of a straight element with a constant transverse force (a thick steering magnet).
     *
     * The momentum changes linearly, p(s) = p0 + F s, so x, y and z follow in closed form from the square root of the
     * longitudinal momentum and one arc angle. Below a total kick |F| L of 1e-8 the symplectic drift-kick-drift
     * composition (error of order (|F| L)^2) is used, because the closed form divides by |F|.
     * @param vec Canonical vector at the entrance.
     * @param fx Force in x per unit length [1/m] (the kick divided by the length).
     * @param fy Force in y per unit length [1/m].
     * @param length Element length [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return Canonical vector at the exit. NaN components if the particle is lost.
     */
    egret::Vector6d rigor_steering_map(const egret::Vector6d &vec, double fx, double fy, double length,
                                       double beta0_sq) noexcept;

    /**
     * @brief Jacobian of rigor_steering_map (exact derivative, by forward-mode differentiation of the closed form).
     * @param vec Canonical vector at the entrance.
     * @param fx Force in x per unit length [1/m].
     * @param fy Force in y per unit length [1/m].
     * @param length Element length [m].
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return 6 x 6 Jacobian.
     */
    egret::Matrix6d rigor_steering_jacobian(const egret::Vector6d &vec, double fx, double fy, double length,
                                            double beta0_sq) noexcept;

    /**
     * @brief Thin kick (px, py) += weight * F(x, y).
     * @param vec Canonical vector.
     * @param force Force and gradient at (x, y).
     * @param weight Length of the kick [m].
     * @return Canonical vector after the kick.
     */
    egret::Vector6d rigor_kick_map(const egret::Vector6d &vec, const RigorForce &force, double weight) noexcept;

    /**
     * @brief Jacobian of rigor_kick_map.
     * @param force Force and gradient at (x, y).
     * @param weight Length of the kick [m].
     * @return 6 x 6 Jacobian.
     */
    egret::Matrix6d rigor_kick_jacobian(const RigorForce &force, double weight) noexcept;

    /**
     * @brief Right-hand side d(vec)/ds of the full equations of motion.
     * @param vec Canonical vector.
     * @param curvature Curvature h [1/m].
     * @param force Force F = -grad V per unit length at (x, y).
     * @param beta0_sq Square of the reference velocity in units of c.
     * @return d(vec)/ds.
     */
    egret::Vector6d rigor_rhs(const egret::Vector6d &vec, double curvature, const RigorForce &force,
                              double beta0_sq) noexcept;

} // namespace egret::util
