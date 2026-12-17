/**
 * @file geometric_util.hpp
 * @brief Conversions between canonical and geometric coordinates for the geometric tracking method.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// geometric_util.hpp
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
 * @brief Helpers of the geometric tracking method (the v0.3.3 maps).
 *
 * The geometric state is g = (x, x', y, y', z, delta) with x' = px / (1 + delta). The geometric maps keep z and delta
 * unchanged; the 4D maps and the additive dispersions of v0.3.3 are expressed in these variables. The helpers convert
 * the state and the Jacobian to the canonical variables (x, px, y, py, z, delta).
 */
namespace egret::util {

    /// @brief Geometric state (x, x', y, y', z, delta) of a canonical vector, with x' = px / (1 + delta).
    egret::Vector6d to_geometric(const egret::Vector6d &canonical);

    /// @brief Canonical vector (x, px, y, py, z, delta) of a geometric state, with px = (1 + delta) x'.
    egret::Vector6d to_canonical(const egret::Vector6d &geometric);

    /// @brief Geometric Jacobian [[M, 0, eta], [0, 1, 0], [0, 0, 1]] from a 4x4 matrix and an additive dispersion.
    /// @param tmat 4 x 4 transfer matrix at fixed delta
    /// @param disp Additive dispersion (derivative of the transverse map with respect to delta)
    egret::Matrix6d geometric_jacobian(const Eigen::Matrix4d &tmat, const Eigen::Vector4d &disp);

    /// @brief Convert a geometric Jacobian into the Jacobian between canonical vectors.
    /// @param jac_geometric Jacobian d g_out / d g_in
    /// @param geometric_in Geometric state at the entrance
    /// @param geometric_out Geometric state at the exit
    /// @return d c_out / d c_in = S(g_out) J S(g_in)^-1 with S = dc/dg
    egret::Matrix6d geometric_jacobian_to_canonical(const egret::Matrix6d &jac_geometric,
                                                    const egret::Vector6d &geometric_in,
                                                    const egret::Vector6d &geometric_out);

} // namespace egret::util
