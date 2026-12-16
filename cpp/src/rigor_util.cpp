/**
 * @file rigor_util.cpp
 * @brief Building blocks of the exact-Hamiltonian (canonical_rigor) tracking.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// rigor_util.cpp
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

#include "egret/rigor_util.hpp"

#include <cmath>

namespace egret::util {

    namespace {
        constexpr double TWO = 2.0;
    } // namespace

    std::size_t step_count(const double length, const double ds) noexcept {
        const double abs_len = std::abs(length);
        if (abs_len == 0.0) {
            return 0;
        }
        return static_cast<std::size_t>(std::ceil(abs_len / std::abs(ds)));
    }

    egret::Vector6d rigor_drift_map(const egret::Vector6d &vec, const double length, const double beta0_sq) noexcept {
        const double px = vec(IDX_PX);
        const double py = vec(IDX_PY);
        const double delta = vec(IDX_DELTA);
        const double p_long = std::sqrt(1.0 + TWO * delta + beta0_sq * delta * delta - px * px - py * py);
        egret::Vector6d out = vec;
        out(IDX_X) += length * px / p_long;
        out(IDX_Y) += length * py / p_long;
        out(IDX_Z) += length * (1.0 - (1.0 + beta0_sq * delta) / p_long);
        return out;
    }

    egret::Matrix6d rigor_drift_jacobian(const egret::Vector6d &vec, const double length,
                                         const double beta0_sq) noexcept {
        const double px = vec(IDX_PX);
        const double py = vec(IDX_PY);
        const double delta = vec(IDX_DELTA);
        const double c = 1.0 + beta0_sq * delta;
        const double p_long = std::sqrt(1.0 + TWO * delta + beta0_sq * delta * delta - px * px - py * py);
        const double inv_p = 1.0 / p_long;
        const double inv_p3 = inv_p * inv_p * inv_p;
        egret::Matrix6d jac = egret::Matrix6d::Identity();
        jac(IDX_X, IDX_PX) = length * (inv_p + px * px * inv_p3);
        jac(IDX_X, IDX_PY) = length * px * py * inv_p3;
        jac(IDX_X, IDX_DELTA) = -length * px * c * inv_p3;
        jac(IDX_Y, IDX_PX) = length * px * py * inv_p3;
        jac(IDX_Y, IDX_PY) = length * (inv_p + py * py * inv_p3);
        jac(IDX_Y, IDX_DELTA) = -length * py * c * inv_p3;
        jac(IDX_Z, IDX_PX) = -length * c * px * inv_p3;
        jac(IDX_Z, IDX_PY) = -length * c * py * inv_p3;
        jac(IDX_Z, IDX_DELTA) = length * (-beta0_sq * inv_p + c * c * inv_p3);
        return jac;
    }

    egret::Vector6d rigor_kick_map(const egret::Vector6d &vec, const RigorForce &force, const double weight) noexcept {
        egret::Vector6d out = vec;
        out(IDX_PX) += weight * force.fx;
        out(IDX_PY) += weight * force.fy;
        return out;
    }

    egret::Matrix6d rigor_kick_jacobian(const RigorForce &force, const double weight) noexcept {
        egret::Matrix6d jac = egret::Matrix6d::Identity();
        jac(IDX_PX, IDX_X) = weight * force.gxx;
        jac(IDX_PX, IDX_Y) = weight * force.gxy;
        jac(IDX_PY, IDX_X) = weight * force.gxy;
        jac(IDX_PY, IDX_Y) = weight * force.gyy;
        return jac;
    }

    egret::Vector6d rigor_rhs(const egret::Vector6d &vec, const double curvature, const RigorForce &force,
                              const double beta0_sq) noexcept {
        const double x = vec(IDX_X);
        const double px = vec(IDX_PX);
        const double py = vec(IDX_PY);
        const double delta = vec(IDX_DELTA);
        const double p_long = std::sqrt(1.0 + TWO * delta + beta0_sq * delta * delta - px * px - py * py);
        const double scale = (1.0 + curvature * x) / p_long;
        egret::Vector6d out = egret::Vector6d::Zero();
        out(IDX_X) = scale * px;
        out(IDX_PX) = curvature * (p_long - 1.0) - curvature * curvature * x + force.fx;
        out(IDX_Y) = scale * py;
        out(IDX_PY) = force.fy;
        out(IDX_Z) = 1.0 - scale * (1.0 + beta0_sq * delta);
        return out;
    }

} // namespace egret::util
