/**
 * @file element_rigor.cpp
 * @brief Element-level integration of the exact-Hamiltonian (canonical_rigor) tracking.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// element_rigor.cpp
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

#include <cmath>
#include <ranges>
#include <stdexcept>

#include "egret/element.hpp"
#include "egret/fixed_delta_util.hpp"
#include "egret/rigor_util.hpp"

namespace eu = egret::util;

namespace {

    constexpr double HALF = 0.5;
    constexpr double TWO = 2.0;
    constexpr double RK4_OUTER_WEIGHT = 1.0 / 6.0;
    constexpr double RK4_INNER_WEIGHT = 2.0 / 6.0;
    constexpr double YOSHIDA_EXPONENT = 1.0 / 3.0;

} // namespace

egret::util::RigorForce egret::Element::rigor_field(const double x, const double y) const noexcept(false) {
    (void)x;
    (void)y;
    return {};
}

/**
 * @brief Single thin kick of the transverse force (weight 1) used by zero-length elements.
 */
egret::Element::RigorStep egret::Element::rigor_thin_kick(const egret::Vector6d &vec, const bool want_jacobian) const
    noexcept(false) {
    const eu::RigorForce force = rigor_field(vec(IDX_X), vec(IDX_Y));
    RigorStep out;
    out.vec = eu::rigor_kick_map(vec, force, 1.0);
    if (want_jacobian) {
        out.tmat = eu::rigor_kick_jacobian(force, 1.0);
    }
    return out;
}

/**
 * @brief Force-free body of the canonical_rigor tracking: a drift, or a bend body for h != 0. Under
 *        canonical_fixed_delta a straight body of a stepped element is the fixed-delta drift x += L px / P.
 * @param vec Canonical vector at the start of the body
 * @param length Length of the body [m]
 * @param beta0_sq Square of the reference velocity
 * @param want_jacobian Compute the Jacobian if true
 * @return Final vector and Jacobian (identity if it was not requested)
 */
egret::Element::RigorStep egret::Element::rigor_body(const egret::Vector6d &vec, const double length,
                                                     const double beta0_sq, const bool want_jacobian) const
    noexcept(false) {
    const double curvature = rigor_curvature();
    RigorStep out;
    if (curvature == 0.0) {
        if (rigor_fixed_delta_drift()) {
            out.vec = eu::fixed_delta_drift_map(vec, length, beta0_sq);
            if (want_jacobian) {
                out.tmat = eu::fixed_delta_drift_jacobian(vec, length, beta0_sq);
            }
            return out;
        }
        out.vec = eu::rigor_drift_map(vec, length, beta0_sq);
        if (want_jacobian) {
            out.tmat = eu::rigor_drift_jacobian(vec, length, beta0_sq);
        }
        return out;
    }
    out.vec = eu::rigor_bend_map(vec, curvature, length, beta0_sq);
    if (want_jacobian) {
        out.tmat = eu::rigor_bend_jacobian(vec, curvature, length, beta0_sq);
    }
    return out;
}

/**
 * @brief Closed-form map of the whole element; the base class is the force-free body over the element length.
 */
egret::Element::RigorStep egret::Element::rigor_exact_map(const egret::Vector6d &vec, const double length,
                                                          const double beta0_sq, const bool want_jacobian) const
    noexcept(false) {
    return rigor_body(vec, length, beta0_sq, want_jacobian);
}

/**
 * @brief One step of the canonical_rigor tracking.
 *
 * The symplectic methods compose the exact drift (or, for h != 0, the exact bend body) with thin kicks of the
 * transverse force; the midpoint and RK4 methods integrate the full equations of motion. For the latter the Jacobian
 * is that of the second-order symplectic step evaluated at the start of the step (an approximation).
 */
egret::Element::RigorStep egret::Element::rigor_step(const egret::Vector6d &vec, const double ds, const double beta0_sq,
                                                     const bool want_jacobian) const noexcept(false) {
    const double curvature = rigor_curvature();
    const auto field_at = [this](const egret::Vector6d &v) {
        return rigor_field(v(IDX_X), v(IDX_Y));
    };
    const auto body = [this, beta0_sq, want_jacobian](const egret::Vector6d &v, const double length) {
        return rigor_body(v, length, beta0_sq, want_jacobian);
    };
    const auto kick = [&field_at, want_jacobian](const egret::Vector6d &v, const double length) {
        const eu::RigorForce force = field_at(v);
        RigorStep out;
        out.vec = eu::rigor_kick_map(v, force, length);
        if (want_jacobian) {
            out.tmat = eu::rigor_kick_jacobian(force, length);
        }
        return out;
    };
    // Second-order symplectic step: half body, full kick at the midpoint, half body
    const auto symplectic2 = [&body, &kick, want_jacobian](const egret::Vector6d &v, const double length) {
        const RigorStep b1 = body(v, HALF * length);
        const RigorStep k = kick(b1.vec, length);
        const RigorStep b2 = body(k.vec, HALF * length);
        RigorStep out;
        out.vec = b2.vec;
        if (want_jacobian) {
            out.tmat = b2.tmat * k.tmat * b1.tmat;
        }
        return out;
    };
    const bool fixed_delta_straight = curvature == 0.0 && rigor_fixed_delta_drift();
    const auto rhs = [this, curvature, beta0_sq, fixed_delta_straight, &field_at](const egret::Vector6d &v) {
        const eu::RigorForce force = field_at(v);
        if (fixed_delta_straight) {
            return eu::fixed_delta_rhs(v, force.fx, force.fy, beta0_sq);
        }
        return eu::rigor_rhs(v, curvature, force, beta0_sq);
    };
    switch (integration_method_) {
        case IntegrationMethod::SYMPLECTIC1: {
            const RigorStep k = kick(vec, ds);
            const RigorStep b = body(k.vec, ds);
            RigorStep out;
            out.vec = b.vec;
            if (want_jacobian) {
                out.tmat = b.tmat * k.tmat;
            }
            return out;
        }
        case IntegrationMethod::SYMPLECTIC2:
            return symplectic2(vec, ds);
        case IntegrationMethod::SYMPLECTIC4: {
            const double ds_1 = ds / (TWO - std::pow(TWO, YOSHIDA_EXPONENT));
            const double ds_0 = ds - TWO * ds_1;
            const RigorStep s1 = symplectic2(vec, ds_1);
            const RigorStep s2 = symplectic2(s1.vec, ds_0);
            const RigorStep s3 = symplectic2(s2.vec, ds_1);
            RigorStep out;
            out.vec = s3.vec;
            if (want_jacobian) {
                out.tmat = s3.tmat * s2.tmat * s1.tmat;
            }
            return out;
        }
        case IntegrationMethod::MIDPOINT:
        case IntegrationMethod::RK4: {
            RigorStep out;
            if (integration_method_ == IntegrationMethod::MIDPOINT) {
                const egret::Vector6d k1 = rhs(vec);
                out.vec = vec + ds * rhs(vec + HALF * ds * k1);
            } else {
                const egret::Vector6d k1 = rhs(vec);
                const egret::Vector6d k2 = rhs(vec + HALF * ds * k1);
                const egret::Vector6d k3 = rhs(vec + HALF * ds * k2);
                const egret::Vector6d k4 = rhs(vec + ds * k3);
                out.vec = vec + ds * (RK4_OUTER_WEIGHT * (k1 + k4) + RK4_INNER_WEIGHT * (k2 + k3));
            }
            if (want_jacobian) {
                out.tmat = symplectic2(vec, ds).tmat;
            }
            return out;
        }
        default:
            throw std::runtime_error("Element::rigor_step: unknown integration method.");
    }
}

egret::Vector6d egret::Element::rigor_map_vector(const egret::Vector6d &vec0, const double ds) const noexcept(false) {
    if (!rigor_supported()) {
        throw std::runtime_error("Element::map_vector: the canonical_rigor tracking method is not implemented for " +
                                 name_ + " yet.");
    }
    const double beta0_sq = 1.0 - phase_slip();
    if (length_ == 0.0) {
        if (!rigor_acts_on_zero_length()) {
            return vec0;
        }
        return rigor_thin_kick(vec0, false).vec;
    }
    if (rigor_exact_body()) {
        return rigor_exact_map(vec0, length_, beta0_sq, false).vec;
    }
    egret::Vector6d vec = vec0;
    const std::size_t n_step = eu::step_count(length_, ds);
    const double step = length_ / static_cast<double>(n_step);
    for (const auto i : std::views::iota(std::size_t{0}, n_step)) {
        (void)i;
        vec = rigor_step(vec, step, beta0_sq, false).vec;
    }
    return vec;
}

egret::Matrix6Xd egret::Element::rigor_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                        const bool endpoint) const noexcept(false) {
    if (!rigor_supported()) {
        throw std::runtime_error(
            "Element::map_vector_array: the canonical_rigor tracking method is not implemented for " + name_ + " yet.");
    }
    const double beta0_sq = 1.0 - phase_slip();
    const Eigen::ArrayXd s_ary = s_array(ds, endpoint);
    egret::Matrix6Xd out(egret::STATE_DIM, s_ary.size());
    egret::Vector6d vec = vec0;
    if (length_ == 0.0 && rigor_acts_on_zero_length()) {
        vec = rigor_thin_kick(vec0, false).vec;
    }
    out.col(0) = vec;
    if (rigor_fixed_delta_closed_form()) {
        // The closed form is evaluated from the entrance at every position, so no step error accumulates
        for (const auto i : std::views::iota(Eigen::Index{1}, s_ary.size())) {
            out.col(i) = rigor_exact_map(vec0, s_ary[i], beta0_sq, false).vec;
        }
        return out;
    }
    for (const auto i : std::views::iota(Eigen::Index{0}, s_ary.size() - 1)) {
        vec = rigor_step(vec, s_ary[i + 1] - s_ary[i], beta0_sq, false).vec;
        out.col(i + 1) = vec;
    }
    return out;
}

egret::Matrix6d egret::Element::rigor_local_transfer_matrix(const std::optional<Coordinate> &cood_local,
                                                            const double ds) const noexcept(false) {
    if (!rigor_supported()) {
        throw std::runtime_error(
            "Element::local_transfer_matrix: the canonical_rigor tracking method is not implemented for " + name_ +
            " yet.");
    }
    const double beta0_sq = 1.0 - phase_slip();
    egret::Vector6d vec = cood_local ? cood_local->vector() : egret::Vector6d::Zero().eval();
    if (length_ == 0.0) {
        if (!rigor_acts_on_zero_length()) {
            return egret::Matrix6d::Identity();
        }
        return rigor_thin_kick(vec, true).tmat;
    }
    if (rigor_exact_body()) {
        return rigor_exact_map(vec, length_, beta0_sq, true).tmat;
    }
    egret::Matrix6d tmat = egret::Matrix6d::Identity();
    const std::size_t n_step = eu::step_count(length_, ds);
    const double step = length_ / static_cast<double>(n_step);
    for (const auto i : std::views::iota(std::size_t{0}, n_step)) {
        (void)i;
        const RigorStep result = rigor_step(vec, step, beta0_sq, true);
        vec = result.vec;
        tmat = result.tmat * tmat;
    }
    return tmat;
}

std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Element::rigor_local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, const double ds,
                                                  const bool endpoint) const noexcept(false) {
    if (!rigor_supported()) {
        throw std::runtime_error(
            "Element::local_transfer_matrix_array: the canonical_rigor tracking method is not implemented for " +
            name_ + " yet.");
    }
    const double beta0_sq = 1.0 - phase_slip();
    const Eigen::ArrayXd s_ary = s_array(ds, endpoint);
    egret::Vector6d vec = cood_local ? cood_local->vector() : egret::Vector6d::Zero().eval();
    egret::Matrix6d tmat = egret::Matrix6d::Identity();
    if (length_ == 0.0 && rigor_acts_on_zero_length()) {
        tmat = rigor_thin_kick(vec, true).tmat;
    }
    std::vector<egret::Matrix6d> tmat_list;
    tmat_list.reserve(static_cast<std::size_t>(s_ary.size()));
    tmat_list.push_back(tmat);
    if (rigor_fixed_delta_closed_form()) {
        for (const auto i : std::views::iota(Eigen::Index{1}, s_ary.size())) {
            tmat_list.push_back(rigor_exact_map(vec, s_ary[i], beta0_sq, true).tmat);
        }
        return std::make_tuple(tmat_list, s_ary);
    }
    for (const auto i : std::views::iota(Eigen::Index{0}, s_ary.size() - 1)) {
        const RigorStep result = rigor_step(vec, s_ary[i + 1] - s_ary[i], beta0_sq, true);
        vec = result.vec;
        tmat = result.tmat * tmat;
        tmat_list.push_back(tmat);
    }
    return std::make_tuple(tmat_list, s_ary);
}
