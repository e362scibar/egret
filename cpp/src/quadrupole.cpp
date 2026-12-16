/**
 * @file quadrupole.cpp
 * @brief Quadrupole magnet class implementation
 * @author Hirokazu Maesaka
 * @date 2025
 */
// quadrupole.cpp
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

#include "egret/quadrupole.hpp"

#include <stdexcept>

/**
 * @brief Set the steering coil kick angles. A kick that is std::nullopt is left unchanged.
 * @param kick_x Horizontal kick angle (radians), or std::nullopt
 * @param kick_y Vertical kick angle (radians), or std::nullopt
 */
void egret::Quadrupole::set_steering(const std::optional<double> kick_x, const std::optional<double> kick_y) noexcept {
    if (kick_x) {
        kick_x_ = *kick_x;
    }
    if (kick_y) {
        kick_y_ = *kick_y;
    }
}

std::array<double, 2> egret::Quadrupole::steering_force() const noexcept(false) {
    if ((kick_x_ == 0.0 && kick_y_ == 0.0) || length_ == 0.0) {
        return {0.0, 0.0};
    }
    const egret::Matrix6d rmat = rotation_matrix();
    const Eigen::Matrix2d rot =
        (Eigen::Matrix2d() << rmat(egret::IDX_X, egret::IDX_X), rmat(egret::IDX_X, egret::IDX_Y),
         rmat(egret::IDX_Y, egret::IDX_X), rmat(egret::IDX_Y, egret::IDX_Y))
            .finished();
    const Eigen::Vector2d kick{kick_x_, kick_y_};
    if (is_zero_gradient()) {
        const Eigen::Vector2d force = rot * (kick / length_);
        return {force(0), force(1)};
    }
    util::PlaneStrength strength_x;
    strength_x.k = k1_;
    util::PlaneStrength strength_y;
    strength_y.k = -k1_;
    const auto jac = util::linear_magnet_map(egret::Vector6d::Zero(), Eigen::ArrayXd::Constant(1, length_), strength_x,
                                             strength_y, tilt_)
                         .jacobians.front();
    const Eigen::Matrix2d block =
        (Eigen::Matrix2d() << jac(egret::IDX_PX, egret::IDX_X), jac(egret::IDX_PX, egret::IDX_Y),
         jac(egret::IDX_PY, egret::IDX_X), jac(egret::IDX_PY, egret::IDX_Y))
            .finished();
    if (std::abs(block.determinant()) < IGNORE_K1_THRESHOLD) {
        throw std::invalid_argument("Steering kick cannot be realized: the quadrupole transfer block is singular.");
    }
    const Eigen::Vector2d offset = -block.partialPivLu().solve(kick);
    const Eigen::Vector2d rotated = rot * offset;
    return {k1_ * rotated(0), -k1_ * rotated(1)};
}

std::pair<egret::util::PlaneStrength, egret::util::PlaneStrength> egret::Quadrupole::plane_strengths() const
    noexcept(false) {
    const auto [force_x, force_y] = steering_force();
    util::PlaneStrength strength_x;
    strength_x.k = k1_;
    strength_x.f = force_x;
    util::PlaneStrength strength_y;
    strength_y.k = -k1_;
    strength_y.f = force_y;
    return {strength_x, strength_y};
}

egret::util::LinearMagnetMap egret::Quadrupole::magnet_map(const egret::Vector6d &vec0, const Eigen::ArrayXd &s) const
    noexcept(false) {
    const auto [strength_x, strength_y] = plane_strengths();
    return util::linear_magnet_map(vec0, s, strength_x, strength_y, tilt_);
}

egret::Matrix6d egret::Quadrupole::canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0,
                                                                    const double ds) const noexcept(false) {
    (void)ds;
    const egret::Vector6d vec0 = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    const auto [strength_x, strength_y] = plane_strengths();
    return util::linear_magnet_point(vec0, length_, strength_x, strength_y, tilt_).jacobian;
}

std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Quadrupole::canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0, const double ds,
                                                          const bool endpoint) const noexcept(false) {
    const egret::Vector6d vec0 = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    const Eigen::ArrayXd s_ary = Element::s_array(ds, endpoint);
    return std::make_tuple(magnet_map(vec0, s_ary).jacobians, s_ary);
}

egret::Vector6d egret::Quadrupole::canonical2_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    (void)ds;
    const auto [strength_x, strength_y] = plane_strengths();
    return util::linear_magnet_point(vec0, length_, strength_x, strength_y, tilt_).vector;
}

egret::Matrix6Xd egret::Quadrupole::canonical2_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                                const bool endpoint) const noexcept(false) {
    return magnet_map(vec0, Element::s_array(ds, endpoint)).vectors;
}

egret::util::RigorForce egret::Quadrupole::rigor_field(const double x, const double y) const noexcept(false) {
    const auto [strength_x, strength_y] = plane_strengths();
    const double cos_tilt = std::cos(tilt_);
    const double sin_tilt = std::sin(tilt_);
    // Rotated frame u = R (x, y); the force is F = R^T (diag(-k, k) u + f)
    const Eigen::Matrix2d rot = (Eigen::Matrix2d() << cos_tilt, sin_tilt, -sin_tilt, cos_tilt).finished();
    const Eigen::Vector2d pos_u = rot * Eigen::Vector2d{x, y};
    const Eigen::Vector2d force_u{-strength_x.k * pos_u(0) + strength_x.f, -strength_y.k * pos_u(1) + strength_y.f};
    const Eigen::Vector2d force_xy = rot.transpose() * force_u;
    const Eigen::Matrix2d grad_u = Eigen::Vector2d{-strength_x.k, -strength_y.k}.asDiagonal();
    const Eigen::Matrix2d grad = rot.transpose() * grad_u * rot;
    util::RigorForce force;
    force.fx = force_xy(0);
    force.fy = force_xy(1);
    force.gxx = grad(0, 0);
    force.gxy = grad(0, 1);
    force.gyy = grad(1, 1);
    return force;
}
