/**
 * @file nonlinearmultipole_geometric.cpp
 * @brief Geometric tracking method (v0.3.3 integration steps) of nonlinear multipoles.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// nonlinearmultipole_geometric.cpp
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

#include <algorithm>
#include <cmath>
#include <complex>
#include <ranges>

#include "egret/geometric_magnet_util.hpp"
#include "egret/nonlinearmultipole.hpp"
#include "egret/rigor_util.hpp"

namespace eu = egret::util;

namespace {

    using Complex = std::complex<double>;
    constexpr double HALF = 0.5;
    constexpr double RK4_OUTER_WEIGHT = 1.0 / 6.0;
    constexpr double RK4_INNER_WEIGHT = 2.0 / 6.0;
    constexpr double YOSHIDA_EXPONENT = 1.0 / 3.0;
    constexpr double TWO = 2.0;
    constexpr double ONE = 1.0;
    constexpr int IDX_XP = 1;
    constexpr int IDX_YP = 3;
    constexpr int IDX_Y4 = 2;

    //! Step of the central differences that give the Jacobian of the midpoint and rk4 steps
    constexpr double FD_STEP = 1.0e-6;

    /// @brief Final vector of the v0.3.3 static quadrupole transfer(vec, length, |k1|, k0x, k0y, tilt) for x = y = 0.
    Eigen::Vector4d quadrupole_step(const Eigen::Vector4d &vec0, const double length, const double k1,
                                    const Complex &k0, const double tilt) {
        if (std::abs(k1) < eu::GEOMETRIC_IGNORE_THRESHOLD) {
            return Eigen::Vector4d(
                vec0(0) + (vec0(IDX_XP) - HALF * k0.real() * length) * length, vec0(IDX_XP) - k0.real() * length,
                vec0(IDX_Y4) + (vec0(IDX_YP) - HALF * k0.imag() * length) * length, vec0(IDX_YP) - k0.imag() * length);
        }
        const Complex offset = std::exp(Complex(0.0, TWO * tilt)) * std::conj(k0) / std::abs(k1);
        const Eigen::Matrix4d mat = eu::geometric_quadrupole_matrix(length, std::abs(k1), tilt);
        const Eigen::Vector4d start(offset.real(), vec0(IDX_XP), offset.imag(), vec0(IDX_YP));
        const Eigen::Vector4d moved = mat * start;
        return Eigen::Vector4d(moved(0) - offset.real() + vec0(0), moved(IDX_XP),
                               moved(IDX_Y4) - offset.imag() + vec0(IDX_Y4), moved(IDX_YP));
    }

    /// @brief Drift matrix of (x, x', y, y').
    Eigen::Matrix4d drift_matrix4(const double length) {
        Eigen::Matrix4d mat = Eigen::Matrix4d::Identity();
        mat(0, IDX_XP) = length;
        mat(IDX_Y4, IDX_YP) = length;
        return mat;
    }

    /// @brief Vector (0, x', 0, y') used to evaluate a step about the entrance position.
    Eigen::Vector4d without_position(const Eigen::Vector4d &vec) {
        Eigen::Vector4d out = vec;
        out(0) = 0.0;
        out(IDX_Y4) = 0.0;
        return out;
    }

    /// @brief Add the entrance position back to a vector computed without it.
    Eigen::Vector4d with_position(Eigen::Vector4d vec, const Eigen::Vector4d &origin) {
        vec(0) += origin(0);
        vec(IDX_Y4) += origin(IDX_Y4);
        return vec;
    }

} // namespace

std::tuple<std::complex<double>, std::complex<double>>
egret::NonlinearMultipole::geometric_k(const Eigen::Vector4d &vec, const double delta) const {
    egret::Vector6d vec6 = egret::Vector6d::Zero();
    vec6(egret::IDX_X) = vec(0);
    vec6(egret::IDX_Y) = vec(IDX_Y4);
    const auto [k0, k1] = get_k(Coordinate(vec6));
    const double scale = ONE / (ONE + delta);
    return {scale * k0, scale * k1};
}

egret::NonlinearMultipole::GeometricStep
egret::NonlinearMultipole::geometric_step(const Eigen::Vector4d &vec, const double delta, const double ds,
                                          const bool tmat_flag, const bool disp_flag) const noexcept(false) {
    const auto symplectic_kick = [&](const Eigen::Vector4d &start, const double ds_step, const bool with_tmat,
                                     const bool with_disp, const bool half_drift) {
        // half_drift: drift-kick-drift (2nd order) or kick-drift (1st order)
        GeometricStep step;
        const double inv_scale = ONE / (ONE + delta);
        Eigen::Vector4d cur = start;
        const double ds_half = HALF * ds_step;
        if (half_drift) {
            cur(0) += cur(IDX_XP) * ds_half;
            cur(IDX_Y4) += cur(IDX_YP) * ds_half;
        }
        const auto [k0, k1] = geometric_k(cur, delta);
        const double dxp = -k0.real() * ds_step;
        const double dyp = -k0.imag() * ds_step;
        cur(IDX_XP) += dxp;
        cur(IDX_YP) += dyp;
        const double lever = half_drift ? ds_half : ds_step;
        cur(0) += cur(IDX_XP) * lever;
        cur(IDX_Y4) += cur(IDX_YP) * lever;
        step.vec = cur;
        if (with_tmat) {
            // Exact Jacobian of drift-kick-drift: the force gradient of (k0x, k0y) is [[Re k1, Im k1], [Im k1, -Re k1]]
            Eigen::Matrix4d kick = Eigen::Matrix4d::Identity();
            kick(IDX_XP, 0) = -ds_step * k1.real();
            kick(IDX_XP, IDX_Y4) = -ds_step * k1.imag();
            kick(IDX_YP, 0) = -ds_step * k1.imag();
            kick(IDX_YP, IDX_Y4) = ds_step * k1.real();
            const Eigen::Matrix4d first = half_drift ? drift_matrix4(ds_half) : Eigen::Matrix4d::Identity();
            step.tmat = drift_matrix4(lever) * kick * first;
        }
        if (with_disp) {
            // d/d(delta) of the kick k0 / (1 + delta) is -kick / (1 + delta)
            step.disp = inv_scale * Eigen::Vector4d(-dxp * lever, -dxp, -dyp * lever, -dyp);
        }
        return step;
    };

    // Final vector of the midpoint and rk4 steps at the momentum deviation dl, for the state u
    const auto strength_averaged_map = [&](const Eigen::Vector4d &u, const double dl) {
        const bool rk4 = integration_method() == IntegrationMethod::RK4;
        const Eigen::Vector4d start = without_position(u);
        const auto move = [&](const std::tuple<Complex, Complex> &k, const double length) {
            const auto &[k0_s, k1_s] = k;
            return with_position(quadrupole_step(start, length, std::abs(k1_s), k0_s, HALF * std::arg(k1_s)), u);
        };
        const auto k_a = geometric_k(u, dl);
        Complex k0;
        Complex k1;
        if (!rk4) {
            const auto k_b = geometric_k(move(k_a, ds), dl);
            k0 = HALF * (std::get<0>(k_a) + std::get<0>(k_b));
            k1 = HALF * (std::get<1>(k_a) + std::get<1>(k_b));
        } else {
            const auto k_b = geometric_k(move(k_a, HALF * ds), dl);
            const auto k_c = geometric_k(move(k_b, HALF * ds), dl);
            const auto k_d = geometric_k(move(k_c, ds), dl);
            k0 = RK4_OUTER_WEIGHT * (std::get<0>(k_a) + std::get<0>(k_d)) +
                 RK4_INNER_WEIGHT * (std::get<0>(k_b) + std::get<0>(k_c));
            k1 = RK4_OUTER_WEIGHT * (std::get<1>(k_a) + std::get<1>(k_d)) +
                 RK4_INNER_WEIGHT * (std::get<1>(k_b) + std::get<1>(k_c));
        }
        return with_position(quadrupole_step(start, ds, std::abs(k1), k0, HALF * std::arg(k1)), u);
    };

    switch (integration_method()) {
        case IntegrationMethod::SYMPLECTIC1:
            return symplectic_kick(vec, ds, tmat_flag, disp_flag, false);
        case IntegrationMethod::SYMPLECTIC2:
            return symplectic_kick(vec, ds, tmat_flag, disp_flag, true);
        case IntegrationMethod::SYMPLECTIC4: {
            const double a1 = ONE / (TWO - std::pow(TWO, YOSHIDA_EXPONENT));
            const double a0 = ONE - TWO * a1;
            const bool need_tmat = tmat_flag || disp_flag;
            const auto s1 = symplectic_kick(vec, a1 * ds, need_tmat, disp_flag, true);
            const auto s2 = symplectic_kick(s1.vec, a0 * ds, need_tmat, disp_flag, true);
            const auto s3 = symplectic_kick(s2.vec, a1 * ds, need_tmat, disp_flag, true);
            GeometricStep step;
            step.vec = s3.vec;
            if (tmat_flag) {
                step.tmat = (*s3.tmat) * (*s2.tmat) * (*s1.tmat);
            }
            if (disp_flag) {
                const Eigen::Vector4d d2 = (*s2.tmat) * (*s1.disp) + (*s2.disp);
                step.disp = (*s3.tmat) * d2 + (*s3.disp);
            }
            return step;
        }
        case IntegrationMethod::MIDPOINT:
        case IntegrationMethod::RK4: {
            // The strengths depend on the intermediate positions, whose derivatives are not available from get_k():
            // the Jacobian and the delta derivative of the step are taken by central differences of the step map.
            GeometricStep step;
            step.vec = strength_averaged_map(vec, delta);
            if (tmat_flag) {
                Eigen::Matrix4d jac;
                for (const int column : {0, IDX_XP, IDX_Y4, IDX_YP}) {
                    Eigen::Vector4d shift = Eigen::Vector4d::Zero();
                    shift(column) = FD_STEP;
                    jac.col(column) =
                        (strength_averaged_map(vec + shift, delta) - strength_averaged_map(vec - shift, delta)) /
                        (TWO * FD_STEP);
                }
                step.tmat = jac;
            }
            if (disp_flag) {
                step.disp =
                    (strength_averaged_map(vec, delta + FD_STEP) - strength_averaged_map(vec, delta - FD_STEP)) /
                    (TWO * FD_STEP);
            }
            return step;
        }
        default:
            throw std::runtime_error("Unknown integration method.");
    }
}

Eigen::Vector4d egret::NonlinearMultipole::geometric_map_vector(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    const double delta = geometric(egret::IDX_DELTA);
    Eigen::Vector4d vec = geometric.head<4>();
    const std::size_t n_step = eu::step_count(length_, ds);
    const double step = n_step > 0 ? length_ / static_cast<double>(n_step) : 0.0;
    for ([[maybe_unused]] const auto i : std::views::iota(std::size_t{0}, n_step)) {
        vec = geometric_step(vec, delta, step, false, false).vec;
    }
    return vec;
}

Eigen::Matrix<double, 4, Eigen::Dynamic>
egret::NonlinearMultipole::geometric_map_vector_array(const egret::Vector6d &geometric, const double ds,
                                                      const bool endpoint) const noexcept(false) {
    const double delta = geometric(egret::IDX_DELTA);
    const Eigen::ArrayXd s_ary = Element::s_array(ds, endpoint);
    Eigen::Matrix<double, 4, Eigen::Dynamic> out(4, s_ary.size());
    Eigen::Vector4d vec = geometric.head<4>();
    out.col(0) = vec;
    for (const auto i : std::views::iota(Eigen::Index{0}, s_ary.size() - 1)) {
        vec = geometric_step(vec, delta, s_ary[i + 1] - s_ary[i], false, false).vec;
        out.col(i + 1) = vec;
    }
    return out;
}

egret::Element::GeometricMatrix
egret::NonlinearMultipole::geometric_local_transfer_matrix(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    const double delta = geometric(egret::IDX_DELTA);
    Eigen::Vector4d vec = geometric.head<4>();
    GeometricMatrix total;
    total.tmat = Eigen::Matrix4d::Identity();
    total.disp = Eigen::Vector4d::Zero();
    const std::size_t n_step = eu::step_count(length_, ds);
    const double step = n_step > 0 ? length_ / static_cast<double>(n_step) : 0.0;
    for ([[maybe_unused]] const auto i : std::views::iota(std::size_t{0}, n_step)) {
        const auto result = geometric_step(vec, delta, step, true, true);
        vec = result.vec;
        total.disp = (*result.tmat) * total.disp + *result.disp;
        total.tmat = (*result.tmat) * total.tmat;
    }
    return total;
}

std::tuple<std::vector<egret::Element::GeometricMatrix>, Eigen::ArrayXd>
egret::NonlinearMultipole::geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, const double ds,
                                                                 const bool endpoint) const noexcept(false) {
    const double delta = geometric(egret::IDX_DELTA);
    const Eigen::ArrayXd s_ary = Element::s_array(ds, endpoint);
    Eigen::Vector4d vec = geometric.head<4>();
    GeometricMatrix total;
    total.tmat = Eigen::Matrix4d::Identity();
    total.disp = Eigen::Vector4d::Zero();
    std::vector<GeometricMatrix> out;
    out.reserve(static_cast<std::size_t>(s_ary.size()));
    out.push_back(total);
    for (const auto i : std::views::iota(Eigen::Index{0}, s_ary.size() - 1)) {
        const auto result = geometric_step(vec, delta, s_ary[i + 1] - s_ary[i], true, true);
        vec = result.vec;
        total.disp = (*result.tmat) * total.disp + *result.disp;
        total.tmat = (*result.tmat) * total.tmat;
        out.push_back(total);
    }
    return std::make_tuple(std::move(out), s_ary);
}
