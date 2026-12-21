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

egret::Element::RigorStep egret::Steering::rigor_exact_map(const egret::Vector6d &vec, const double length,
                                                           const double beta0_sq, const bool want_jacobian) const
    noexcept(false) {
    const auto [kx, ky] = tilted_kick();
    const double inv_length = 1.0 / length_;
    RigorStep out;
    out.vec = util::rigor_steering_map(vec, kx * inv_length, ky * inv_length, length, beta0_sq);
    if (want_jacobian) {
        out.tmat = util::rigor_steering_jacobian(vec, kx * inv_length, ky * inv_length, length, beta0_sq);
    }
    return out;
}

namespace {
    /// @brief Matrix of (x, x', y, y') over a drift of the given length.
    Eigen::Matrix4d steering_drift_matrix(const double length) {
        Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
        M(egret::IDX_X, egret::IDX_PX) = length;
        M(egret::IDX_Y, egret::IDX_PY) = length;
        return M;
    }
} // namespace

/// @brief Kick over the first s meters of the magnet at the relative momentum deviation of the state (kick / (1 + delta)).
static Eigen::Vector4d geometric_kick_vector(const double kx, const double ky, const double s, const double u) {
    return Eigen::Vector4d(0.5 * kx * s * u, kx * u, 0.5 * ky * s * u, ky * u);
}

Eigen::Vector4d egret::Steering::geometric_map_vector(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    (void)ds;
    const double inv_scale = 1.0 / (1.0 + geometric(egret::IDX_DELTA));
    const auto [kx, ky] = tilted_kick();
    return steering_drift_matrix(length_) * geometric.head<4>() +
           geometric_kick_vector(kx * inv_scale, ky * inv_scale, length_, kick_fraction(length_));
}

Eigen::Matrix<double, 4, Eigen::Dynamic> egret::Steering::geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                                     const double ds,
                                                                                     const bool endpoint) const
    noexcept(false) {
    const double inv_scale = 1.0 / (1.0 + geometric(egret::IDX_DELTA));
    const auto [kx, ky] = tilted_kick();
    const auto s_ary = Element::s_array(ds, endpoint);
    Eigen::Matrix<double, 4, Eigen::Dynamic> out(4, s_ary.size());
    for (const auto i : std::views::iota(Eigen::Index{0}, static_cast<Eigen::Index>(s_ary.size()))) {
        const double s = s_ary[i];
        out.col(i) = steering_drift_matrix(s) * geometric.head<4>() +
                     geometric_kick_vector(kx * inv_scale, ky * inv_scale, s, kick_fraction(s));
    }
    return out;
}

egret::Element::GeometricMatrix egret::Steering::geometric_local_transfer_matrix(const egret::Vector6d &geometric,
                                                                                 const double ds) const
    noexcept(false) {
    (void)ds;
    const double inv_scale = 1.0 / (1.0 + geometric(egret::IDX_DELTA));
    const auto [kx, ky] = tilted_kick();
    GeometricMatrix gm;
    gm.tmat = steering_drift_matrix(length_);
    // d/d(delta) of kick / (1 + delta) is -kick / (1 + delta)^2
    gm.disp =
        -geometric_kick_vector(kx * inv_scale * inv_scale, ky * inv_scale * inv_scale, length_, kick_fraction(length_));
    return gm;
}

std::tuple<std::vector<egret::Element::GeometricMatrix>, Eigen::ArrayXd>
egret::Steering::geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, const double ds,
                                                       const bool endpoint) const noexcept(false) {
    const double inv_scale = 1.0 / (1.0 + geometric(egret::IDX_DELTA));
    const auto [kx, ky] = tilted_kick();
    const auto s_ary = Element::s_array(ds, endpoint);
    std::vector<GeometricMatrix> gm_array;
    gm_array.reserve(s_ary.size());
    for (const double s : s_ary) {
        GeometricMatrix gm;
        gm.tmat = steering_drift_matrix(s);
        gm.disp = -geometric_kick_vector(kx * inv_scale * inv_scale, ky * inv_scale * inv_scale, s, kick_fraction(s));
        gm_array.push_back(gm);
    }
    return std::make_tuple(std::move(gm_array), s_ary);
}

std::shared_ptr<egret::Element> egret::Steering::partial_element_from_s(const double s) const noexcept(false) {
    auto elem = Element::partial_element_from_s(s);
    // The kick is the total angle of the magnet, so the remaining part keeps the same field per unit length
    const double ratio = length_ > 0.0 ? (length_ - s) / length_ : 1.0;
    const auto part = std::static_pointer_cast<Steering>(elem);
    part->kick_x_ *= ratio;
    part->kick_y_ *= ratio;
    return elem;
}
