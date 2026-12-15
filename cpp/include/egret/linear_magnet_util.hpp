/**
 * @file linear_magnet_util.hpp
 * @brief Exact canonical maps of linear magnets (quadrupole, dipole) in 6D coordinates.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// linear_magnet_util.hpp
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

#include <vector>

#include <Eigen/Dense>

#include "egret/state.hpp"

/**
 * @brief Each transverse plane obeys the strict second-order Hamiltonian H = p^2 / 2 + K x^2 / 2 - f x.
 *
 * K is the focusing strength and f(delta) the constant force of the element (zero for a quadrupole, h delta for the
 * horizontal plane of a dipole). The flow is linear and uses the entire functions C, S, T and W of K:
 * x(s) = C x0 + S p0 + f T, p(s) = -K S x0 + C p0 + f S. The path length follows from
 * dz/ds = dH/d(delta) = -(df/d delta) x.
 */
namespace egret::util {

    /// @brief Strengths of one transverse plane at a given delta.
    struct PlaneStrength {
        /// Focusing strength K (1/m^2) in the canonical force dp/ds = -K x + f
        double k{0.0};
        /// Constant force f (1/m) at the given delta
        double f{0.0};
        /// df/d(delta)
        double f_d{0.0};
    };

    /// @brief Result of one plane at a single position.
    struct PlaneResult {
        /// Position
        double x{0.0};
        /// Canonical momentum
        double p{0.0};
        /// Path-length change accumulated up to the position
        double dz{0.0};
        /// d(x, p) / d(x0, p0)
        Eigen::Matrix2d jac{Eigen::Matrix2d::Zero()};
        /// d(x, p) / d(delta) at fixed initial values
        Eigen::Vector2d d_delta{Eigen::Vector2d::Zero()};
        /// d(dz) / d(x0, p0)
        Eigen::Vector2d dz_dv{Eigen::Vector2d::Zero()};
        /// d(dz) / d(delta)
        double dz_ddelta{0.0};
    };

    /// @brief Canonical vectors and Jacobians of a linear magnet at several positions.
    struct LinearMagnetMap {
        /// Canonical vectors, shape (6, N)
        egret::Matrix6Xd vectors;
        /// Jacobians, N matrices of shape (6, 6)
        std::vector<egret::Matrix6d> jacobians;
    };

    /// @brief Canonical vector and Jacobian of a linear magnet at one position (no heap allocation).
    struct LinearMagnetPoint {
        /// Canonical vector
        egret::Vector6d vector{egret::Vector6d::Zero()};
        /// Jacobian
        egret::Matrix6d jacobian{egret::Matrix6d::Identity()};
    };

    /**
 * @brief Exact solution of one plane and its derivatives.
 * @param x0 Initial position (m)
 * @param p0 Initial canonical momentum
 * @param strength Strengths of the plane at the particle's delta
 * @param s Position from the entrance (m)
 * @return Plane quantities at s
 */
    PlaneResult plane_solution(double x0, double p0, const PlaneStrength &strength, double s) noexcept;

    /**
 * @brief 6x6 rotation of (x, y) and (px, py) by the tilt angle (identity on z and delta).
 * @param tilt Tilt angle (rad)
 * @return Rotation matrix
 */
    egret::Matrix6d rotation6(double tilt) noexcept;

    /**
 * @brief Canonical map and Jacobian of a linear magnet at one position, without heap allocation.
 * @param vec0 Initial canonical vector
 * @param s Position from the entrance (m)
 * @param strength_x Strengths of the (rotated) horizontal plane
 * @param strength_y Strengths of the (rotated) vertical plane
 * @param tilt Tilt angle (rad)
 * @return Vector and Jacobian at s
 */
    LinearMagnetPoint linear_magnet_point(const egret::Vector6d &vec0, double s, const PlaneStrength &strength_x,
                                          const PlaneStrength &strength_y, double tilt) noexcept;

    /**
 * @brief Canonical map and Jacobian of a linear magnet at the positions s.
 *
 * The planes are decoupled in the frame rotated by the tilt angle; the strengths are given in that frame.
 *
 * @param vec0 Initial canonical vector
 * @param s Positions from the entrance (m)
 * @param strength_x Strengths of the (rotated) horizontal plane
 * @param strength_y Strengths of the (rotated) vertical plane
 * @param tilt Tilt angle (rad)
 * @return Vectors and Jacobians at each position
 */
    LinearMagnetMap linear_magnet_map(const egret::Vector6d &vec0, const Eigen::ArrayXd &s,
                                      const PlaneStrength &strength_x, const PlaneStrength &strength_y,
                                      double tilt) noexcept;

} // namespace egret::util
