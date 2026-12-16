/**
 * @file steering.cpp
 * @brief Steering magnet class implementation
 * @author Hirokazu Maesaka
 * @date 2025
 */
// steering.cpp
//
// Copyright (C) 2025 Hirokazu Maesaka (RIKEN SPring-8 Center)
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

#include "egret/steering.hpp"
#include <cmath>
#include <ranges>

std::tuple<double, double> egret::Steering::tilted_kick() const noexcept {
    const double cos_tilt = std::cos(tilt_);
    const double sin_tilt = std::sin(tilt_);
    return std::make_tuple(kick_x_ * cos_tilt - kick_y_ * sin_tilt, kick_x_ * sin_tilt + kick_y_ * cos_tilt);
}

double egret::Steering::kick_fraction(const double s) const noexcept {
    if (length_ > 0.0) {
        return s / length_;
    }
    return 1.0;
}

egret::Vector6d egret::Steering::map_to(const egret::Vector6d &vec0, const double s) const noexcept {
    const auto [kx, ky] = tilted_kick();
    const double u = kick_fraction(s);
    egret::Vector6d out = vec0;
    out(egret::IDX_X) += vec0(egret::IDX_PX) * s + 0.5 * kx * s * u;
    out(egret::IDX_PX) += kx * u;
    out(egret::IDX_Y) += vec0(egret::IDX_PY) * s + 0.5 * ky * s * u;
    out(egret::IDX_PY) += ky * u;
    return out;
}

egret::Matrix6d egret::Steering::jacobian_to(const egret::Vector6d &vec0, const double s) const noexcept {
    (void)vec0; // the strict second-order map is linear in the vector
    egret::Matrix6d M = egret::Matrix6d::Identity();
    M(egret::IDX_X, egret::IDX_PX) = s;
    M(egret::IDX_Y, egret::IDX_PY) = s;
    return M;
}

egret::Matrix6d egret::Steering::canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0,
                                                                  const double ds) const noexcept(false) {
    (void)ds;
    return jacobian_to(cood0 ? cood0->vector() : egret::Vector6d::Zero().eval(), length_);
}

std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Steering::canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0, const double ds,
                                                        const bool endpoint) const noexcept(false) {
    const egret::Vector6d vec0 = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    const auto s_ary = Element::s_array(ds, endpoint);
    std::vector<egret::Matrix6d> M_array;
    M_array.reserve(s_ary.size());
    for (const double s : s_ary) {
        M_array.push_back(jacobian_to(vec0, s));
    }
    return std::make_tuple(M_array, s_ary);
}

egret::Vector6d egret::Steering::canonical2_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    (void)ds;
    return map_to(vec0, length_);
}

egret::Matrix6Xd egret::Steering::canonical2_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                              const bool endpoint) const noexcept(false) {
    const auto s_ary = Element::s_array(ds, endpoint);
    egret::Matrix6Xd out(egret::STATE_DIM, s_ary.size());
    for (const size_t i : std::views::iota(0u, static_cast<size_t>(s_ary.size()))) {
        out.col(static_cast<Eigen::Index>(i)) = map_to(vec0, s_ary[static_cast<Eigen::Index>(i)]);
    }
    return out;
}

egret::util::RigorForce egret::Steering::rigor_field(const double x, const double y) const noexcept(false) {
    (void)x;
    (void)y;
    const auto [kx, ky] = tilted_kick();
    const double inv_length = length_ > 0.0 ? 1.0 / length_ : 1.0;
    util::RigorForce force;
    force.fx = kx * inv_length;
    force.fy = ky * inv_length;
    return force;
}
