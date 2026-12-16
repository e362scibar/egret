/**
 * @file nonlinearmultipole.cpp
 * @brief Implementation of the NonlinearMultipole element class.
 * @author Hirokazu Maesaka
 * @date 2025
 */
// nonlinearmultipole.cpp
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

#include "egret/nonlinearmultipole.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <ranges>

#include "egret/drift_util.hpp"
#include "egret/linear_magnet_util.hpp"
#include "egret/rigor_util.hpp"

namespace eu = egret::util;

namespace {

    using Complex = std::complex<double>;
    constexpr double HALF = 0.5;
    constexpr double RK4_OUTER_WEIGHT = 1.0 / 6.0;
    constexpr double RK4_INNER_WEIGHT = 2.0 / 6.0;
    constexpr double YOSHIDA_EXPONENT = 1.0 / 3.0;
    constexpr double TWO = 2.0;

    /**
     * @brief Exact map and Jacobian of a thick quadrupole with a constant dipole force, expanded about the particle.
     *        The kick per length is dpx + j dpy = - k0 - k1 (x - j y) with x, y measured from the initial position.
     * @param vec0 Initial canonical vector.
     * @param length Step length [m].
     * @param k0 Dipole strength [1/m].
     * @param k1 Complex quadrupole strength [1/m^2].
     * @return Final canonical vector and 6x6 Jacobian.
     */
    std::pair<egret::Vector6d, egret::Matrix6d> linear_step(const egret::Vector6d &vec0, const double length,
                                                            const Complex &k0, const Complex &k1) noexcept {
        const double tilt = HALF * std::arg(k1);
        const double kabs = std::abs(k1);
        const Complex force = -k0 * std::exp(Complex(0.0, -tilt));
        egret::Vector6d rel = vec0;
        rel(egret::IDX_X) = 0.0;
        rel(egret::IDX_Y) = 0.0;
        egret::util::PlaneStrength strength_x;
        strength_x.k = kabs;
        strength_x.f = force.real();
        egret::util::PlaneStrength strength_y;
        strength_y.k = -kabs;
        strength_y.f = force.imag();
        const auto map = egret::util::linear_magnet_point(rel, length, strength_x, strength_y, tilt);
        egret::Vector6d vec1 = map.vector;
        vec1(egret::IDX_X) += vec0(egret::IDX_X);
        vec1(egret::IDX_Y) += vec0(egret::IDX_Y);
        return {vec1, map.jacobian};
    }

} // namespace

egret::NonlinearMultipole::StepResult egret::NonlinearMultipole::step_by_midpoint_method(const egret::Vector6d &vec0,
                                                                                         const double ds,
                                                                                         const bool tmat_flag) const {
    const auto [k0_a, k1_a] = get_k(Coordinate(vec0));
    const auto vec1 = linear_step(vec0, ds, k0_a, k1_a).first;
    const auto [k0_b, k1_b] = get_k(Coordinate(vec1));
    const auto [vec2, tmat] = linear_step(vec0, ds, HALF * (k0_a + k0_b), HALF * (k1_a + k1_b));
    return {tmat_flag ? std::optional<egret::Matrix6d>(tmat) : std::nullopt, vec2};
}

egret::NonlinearMultipole::StepResult egret::NonlinearMultipole::step_by_rk4_method(const egret::Vector6d &vec0,
                                                                                    const double ds,
                                                                                    const bool tmat_flag) const {
    const auto [k0_a, k1_a] = get_k(Coordinate(vec0));
    const auto vec1 = linear_step(vec0, HALF * ds, k0_a, k1_a).first;
    const auto [k0_b, k1_b] = get_k(Coordinate(vec1));
    const auto vec2 = linear_step(vec0, HALF * ds, k0_b, k1_b).first;
    const auto [k0_c, k1_c] = get_k(Coordinate(vec2));
    const auto vec3 = linear_step(vec0, ds, k0_c, k1_c).first;
    const auto [k0_d, k1_d] = get_k(Coordinate(vec3));
    const Complex k0 = RK4_OUTER_WEIGHT * (k0_a + k0_d) + RK4_INNER_WEIGHT * (k0_b + k0_c);
    const Complex k1 = RK4_OUTER_WEIGHT * (k1_a + k1_d) + RK4_INNER_WEIGHT * (k1_b + k1_c);
    const auto [vec4, tmat] = linear_step(vec0, ds, k0, k1);
    return {tmat_flag ? std::optional<egret::Matrix6d>(tmat) : std::nullopt, vec4};
}

egret::NonlinearMultipole::StepResult
egret::NonlinearMultipole::step_by_symplectic1_method(const egret::Vector6d &vec0, const double ds,
                                                      const bool tmat_flag) const {
    const auto [k0, k1] = get_k(Coordinate(vec0));
    egret::Vector6d vec1 = vec0;
    vec1(egret::IDX_PX) -= k0.real() * ds;
    vec1(egret::IDX_PY) -= k0.imag() * ds;
    vec1(egret::IDX_X) += vec1(egret::IDX_PX) * ds;
    vec1(egret::IDX_Y) += vec1(egret::IDX_PY) * ds;
    std::optional<egret::Matrix6d> tmat = std::nullopt;
    if (tmat_flag) {
        tmat = linear_step(vec0, ds, Complex(0.0, 0.0), k1).second;
    }
    return {tmat, vec1};
}

egret::NonlinearMultipole::StepResult
egret::NonlinearMultipole::step_by_symplectic2_method(const egret::Vector6d &vec0, const double ds,
                                                      const bool tmat_flag) const {
    const double ds_half = HALF * ds;
    egret::Vector6d vec1 = vec0;
    vec1(egret::IDX_X) += vec1(egret::IDX_PX) * ds_half;
    vec1(egret::IDX_Y) += vec1(egret::IDX_PY) * ds_half;
    const auto [k0, k1] = get_k(Coordinate(vec1));
    vec1(egret::IDX_PX) -= k0.real() * ds;
    vec1(egret::IDX_PY) -= k0.imag() * ds;
    vec1(egret::IDX_X) += vec1(egret::IDX_PX) * ds_half;
    vec1(egret::IDX_Y) += vec1(egret::IDX_PY) * ds_half;
    std::optional<egret::Matrix6d> tmat = std::nullopt;
    if (tmat_flag) {
        tmat = linear_step(vec0, ds, Complex(0.0, 0.0), k1).second;
    }
    return {tmat, vec1};
}

egret::NonlinearMultipole::StepResult
egret::NonlinearMultipole::step_by_symplectic4_method(const egret::Vector6d &vec0, const double ds,
                                                      const bool tmat_flag) const {
    const double ds_1 = ds / (TWO - std::pow(TWO, YOSHIDA_EXPONENT));
    const double ds_0 = ds - TWO * ds_1;
    const auto [tmat1, vec1] = step_by_symplectic2_method(vec0, ds_1, tmat_flag);
    const auto [tmat2, vec2] = step_by_symplectic2_method(vec1, ds_0, tmat_flag);
    const auto [tmat3, vec3] = step_by_symplectic2_method(vec2, ds_1, tmat_flag);
    std::optional<egret::Matrix6d> tmat = std::nullopt;
    if (tmat_flag) {
        tmat = (*tmat3) * (*tmat2) * (*tmat1);
    }
    return {tmat, vec3};
}

std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::NonlinearMultipole::canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0,
                                                                  const double ds, const bool endpoint) const
    noexcept(false) {
    const Eigen::ArrayXd s_ary = Element::s_array(ds, endpoint);
    egret::Vector6d vec = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    egret::Matrix6d tmat = egret::Matrix6d::Identity();
    std::vector<egret::Matrix6d> tmat_list;
    tmat_list.reserve(static_cast<std::size_t>(s_ary.size()));
    tmat_list.push_back(tmat);
    for (const auto i : std::views::iota(Eigen::Index{0}, s_ary.size() - 1)) {
        const auto [tmat_step, vec_next] = (this->*step_method_)(vec, s_ary[i + 1] - s_ary[i], true);
        vec = vec_next;
        tmat = (*tmat_step) * tmat;
        tmat_list.push_back(tmat);
    }
    return std::make_tuple(tmat_list, s_ary);
}

void egret::NonlinearMultipole::set_integration_method(const IntegrationMethod method) {
    // Resolve the method first so that an unknown value leaves the element unchanged
    const StepFuncPtr step_method = get_step_func_ptr(method);
    Element::set_integration_method(method);
    step_method_ = step_method;
}

egret::Matrix6d egret::NonlinearMultipole::canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0,
                                                                            const double ds) const noexcept(false) {
    // Only the end point is needed, so step through the element without storing the intermediate matrices
    egret::Vector6d vec = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    egret::Matrix6d tmat = egret::Matrix6d::Identity();
    const std::size_t n_step = eu::step_count(length_, ds);
    const double step = n_step > 0 ? length_ / static_cast<double>(n_step) : 0.0;
    for (const auto i : std::views::iota(std::size_t{0}, n_step)) {
        (void)i;
        const auto [tmat_step, vec_next] = (this->*step_method_)(vec, step, true);
        vec = vec_next;
        tmat = (*tmat_step) * tmat;
    }
    return tmat;
}

egret::Matrix6Xd egret::NonlinearMultipole::canonical2_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                                        const bool endpoint) const noexcept(false) {
    const Eigen::ArrayXd s_ary = Element::s_array(ds, endpoint);
    egret::Matrix6Xd out(egret::STATE_DIM, s_ary.size());
    egret::Vector6d vec = vec0;
    out.col(0) = vec;
    for (const auto i : std::views::iota(Eigen::Index{0}, s_ary.size() - 1)) {
        vec = (this->*step_method_)(vec, s_ary[i + 1] - s_ary[i], false).second;
        out.col(i + 1) = vec;
    }
    return out;
}

egret::Vector6d egret::NonlinearMultipole::canonical2_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    // Only the end point is needed, so step through the element without storing the intermediate vectors
    egret::Vector6d vec = vec0;
    const std::size_t n_step = eu::step_count(length_, ds);
    const double step = n_step > 0 ? length_ / static_cast<double>(n_step) : 0.0;
    for (const auto i : std::views::iota(std::size_t{0}, n_step)) {
        (void)i;
        vec = (this->*step_method_)(vec, step, false).second;
    }
    return vec;
}

egret::util::RigorForce egret::NonlinearMultipole::rigor_field(const double x, const double y) const noexcept(false) {
    egret::Vector6d vec = egret::Vector6d::Zero();
    vec(egret::IDX_X) = x;
    vec(egret::IDX_Y) = y;
    const auto [k0, k1] = get_k(Coordinate(vec));
    // The kick per length is dpx + i dpy = -k0 - k1 (dx - i dy) about the point (x, y)
    util::RigorForce force;
    force.fx = -k0.real();
    force.fy = -k0.imag();
    force.gxx = -k1.real();
    force.gxy = -k1.imag();
    force.gyy = k1.real();
    return force;
}
