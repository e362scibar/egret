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

#include <ranges>
#include <stdexcept>

#include "egret/fixed_delta_util.hpp"
#include "egret/geometric_magnet_util.hpp"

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

egret::Element::RigorStep egret::Quadrupole::rigor_exact_map(const egret::Vector6d &vec, const double length,
                                                             const double beta0_sq, const bool want_jacobian) const
    noexcept(false) {
    const auto [strength_x, strength_y] = plane_strengths();
    const util::FixedDeltaPlane plane_x{strength_x.k, 0.0, strength_x.f};
    const util::FixedDeltaPlane plane_y{strength_y.k, 0.0, strength_y.f};
    RigorStep out;
    out.vec = util::fixed_delta_map(vec, length, beta0_sq, plane_x, plane_y, tilt_);
    if (want_jacobian) {
        out.tmat = util::fixed_delta_jacobian(vec, length, beta0_sq, plane_x, plane_y, tilt_);
    }
    return out;
}

std::array<double, 2> egret::Quadrupole::geometric_steering_offset() const noexcept(false) {
    if (is_zero_gradient() || (kick_x_ == 0.0 && kick_y_ == 0.0) || length_ == 0.0) {
        return {0.0, 0.0};
    }
    const Eigen::Matrix4d M = util::geometric_quadrupole_matrix(length_, k1_, tilt_);
    Eigen::Matrix2d block;
    block << M(1, 0), M(1, 2), M(3, 0), M(3, 2);
    if (std::abs(block.determinant()) < IGNORE_K1_THRESHOLD) {
        throw std::invalid_argument("Steering kick cannot be realized: the quadrupole transfer block is singular.");
    }
    const Eigen::Vector2d offset = -(block.inverse() * Eigen::Vector2d(kick_x_, kick_y_));
    return {offset(0), offset(1)};
}

Eigen::Vector4d egret::Quadrupole::geometric_distributed_kick(const double s, const double delta) const noexcept {
    if (length_ == 0.0) {
        return Eigen::Vector4d::Zero();
    }
    const double scale = 1.0 / (1.0 + delta);
    const double kx = kick_x_ * scale;
    const double ky = kick_y_ * scale;
    constexpr double HALF = 0.5;
    return Eigen::Vector4d(HALF * kx * s * s / length_, kx * s / length_, HALF * ky * s * s / length_,
                           ky * s / length_);
}

Eigen::Vector4d egret::Quadrupole::geometric_dispersion_at(const Eigen::Vector4d &vec, const double length,
                                                           const double delta) const noexcept(false) {
    Eigen::Vector4d disp = util::geometric_quadrupole_dispersion(vec, length, k1_, delta, tilt_);
    if (is_zero_gradient()) {
        disp -= geometric_distributed_kick(length, delta) / (1.0 + delta);
    }
    return disp;
}

Eigen::Vector4d egret::Quadrupole::relative_to_center(const egret::Vector6d &geometric,
                                                      const std::array<double, 2> &steer) noexcept {
    Eigen::Vector4d rel = geometric.head<4>();
    rel(egret::IDX_X) -= steer[0];
    rel(egret::IDX_Y) -= steer[1];
    return rel;
}

Eigen::Vector4d egret::Quadrupole::geometric_map_vector(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    (void)ds;
    const double delta = geometric(egret::IDX_DELTA);
    const auto steer = geometric_steering_offset();
    Eigen::Vector4d out =
        util::geometric_quadrupole_matrix(length_, k1_ / (1.0 + delta), tilt_) * relative_to_center(geometric, steer);
    if (is_zero_gradient()) {
        out += geometric_distributed_kick(length_, delta);
    }
    out(egret::IDX_X) += steer[0];
    out(egret::IDX_Y) += steer[1];
    return out;
}

Eigen::Matrix<double, 4, Eigen::Dynamic> egret::Quadrupole::geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                                       const double ds,
                                                                                       const bool endpoint) const
    noexcept(false) {
    const double delta = geometric(egret::IDX_DELTA);
    const auto steer = geometric_steering_offset();
    const Eigen::Vector4d rel = relative_to_center(geometric, steer);
    const auto s_ary = Element::s_array(ds, endpoint);
    Eigen::Matrix<double, 4, Eigen::Dynamic> out(4, s_ary.size());
    for (const auto i : std::views::iota(Eigen::Index{0}, static_cast<Eigen::Index>(s_ary.size()))) {
        Eigen::Vector4d vec = util::geometric_quadrupole_matrix(s_ary[i], k1_ / (1.0 + delta), tilt_) * rel;
        if (is_zero_gradient()) {
            vec += geometric_distributed_kick(s_ary[i], delta);
        }
        vec(egret::IDX_X) += steer[0];
        vec(egret::IDX_Y) += steer[1];
        out.col(i) = vec;
    }
    return out;
}

egret::Element::GeometricMatrix egret::Quadrupole::geometric_local_transfer_matrix(const egret::Vector6d &geometric,
                                                                                   const double ds) const
    noexcept(false) {
    (void)ds;
    const double delta = geometric(egret::IDX_DELTA);
    GeometricMatrix gm;
    gm.tmat = util::geometric_quadrupole_matrix(length_, k1_ / (1.0 + delta), tilt_);
    gm.disp = geometric_dispersion_at(relative_to_center(geometric, geometric_steering_offset()), length_, delta);
    return gm;
}

std::tuple<std::vector<egret::Element::GeometricMatrix>, Eigen::ArrayXd>
egret::Quadrupole::geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, const double ds,
                                                         const bool endpoint) const noexcept(false) {
    const double delta = geometric(egret::IDX_DELTA);
    const Eigen::Vector4d rel = relative_to_center(geometric, geometric_steering_offset());
    const auto s_ary = Element::s_array(ds, endpoint);
    std::vector<GeometricMatrix> gm_array;
    gm_array.reserve(s_ary.size());
    for (const double s : s_ary) {
        GeometricMatrix gm;
        gm.tmat = util::geometric_quadrupole_matrix(s, k1_ / (1.0 + delta), tilt_);
        gm.disp = geometric_dispersion_at(rel, s, delta);
        gm_array.push_back(gm);
    }
    return std::make_tuple(std::move(gm_array), s_ary);
}

std::shared_ptr<egret::Element> egret::Quadrupole::partial_element_from_s(const double s) const noexcept(false) {
    auto elem = Element::partial_element_from_s(s);
    // The kick is the total angle of the magnet, so the remaining part keeps the same field per unit length
    const double ratio = length_ > 0.0 ? (length_ - s) / length_ : 1.0;
    const auto part = std::static_pointer_cast<Quadrupole>(elem);
    part->kick_x_ *= ratio;
    part->kick_y_ *= ratio;
    return elem;
}
