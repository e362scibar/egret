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

    /// @brief Result of the v0.3.3 static quadrupole transfer.
    struct QuadStep {
        Eigen::Vector4d vec;
        std::optional<Eigen::Matrix4d> tmat;
        std::optional<Eigen::Vector4d> disp;
    };

    /// @brief Port of the v0.3.3 Quadrupole::transfer(vec, length, |k1|, k0x, k0y, tilt) for a vector with x = y = 0.
    QuadStep quadrupole_step(const Eigen::Vector4d &vec0, const double length, const double k1, const Complex &k0,
                             const double tilt, const double inv_scale, const bool tmat_flag, const bool disp_flag) {
        QuadStep out;
        if (std::abs(k1) < eu::GEOMETRIC_IGNORE_THRESHOLD) {
            out.vec = Eigen::Vector4d(
                vec0(0) + (vec0(IDX_XP) - HALF * k0.real() * length) * length, vec0(IDX_XP) - k0.real() * length,
                vec0(IDX_Y4) + (vec0(IDX_YP) - HALF * k0.imag() * length) * length, vec0(IDX_YP) - k0.imag() * length);
            if (tmat_flag) {
                out.tmat = eu::geometric_quadrupole_matrix(length, 0.0, 0.0);
            }
            if (disp_flag) {
                out.disp = inv_scale * Eigen::Vector4d(HALF * k0.real() * length * length, k0.real() * length,
                                                       HALF * k0.imag() * length * length, k0.imag() * length);
            }
            return out;
        }
        const Complex offset = std::exp(Complex(0.0, TWO * tilt)) * std::conj(k0) / std::abs(k1);
        const Eigen::Matrix4d mat = eu::geometric_quadrupole_matrix(length, std::abs(k1), tilt);
        const Eigen::Vector4d start(offset.real(), vec0(IDX_XP), offset.imag(), vec0(IDX_YP));
        const Eigen::Vector4d moved = mat * start;
        out.vec = Eigen::Vector4d(moved(0) - offset.real() + vec0(0), moved(IDX_XP),
                                  moved(IDX_Y4) - offset.imag() + vec0(IDX_Y4), moved(IDX_YP));
        if (tmat_flag) {
            out.tmat = mat;
        }
        if (disp_flag) {
            // -k dM/dk of the effective gradient, times d(k)/d(delta) / k = -1 / (1 + delta)
            out.disp = inv_scale * eu::geometric_quadrupole_dispersion(start, length, std::abs(k1), 0.0, tilt);
        }
        return out;
    }

    /// @brief Linear transfer matrix of a step for the symplectic methods (rotated only for a complex k1).
    Eigen::Matrix4d symplectic_matrix(const double ds, const Complex &k1) {
        if (std::abs(k1.imag()) == 0.0) {
            return eu::geometric_quadrupole_matrix(ds, k1.real(), 0.0);
        }
        return eu::geometric_quadrupole_matrix(ds, std::abs(k1), HALF * std::arg(k1));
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
    const double inv_scale = ONE / (ONE + delta);
    const auto symplectic_kick = [&](const Eigen::Vector4d &start, const double ds_step, const bool with_tmat,
                                     const bool with_disp, const bool half_drift) {
        // half_drift: drift-kick-drift (2nd order) or kick-drift (1st order)
        GeometricStep step;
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
        const double drift = half_drift ? ds_half : ds_step;
        cur(0) += cur(IDX_XP) * drift;
        cur(IDX_Y4) += cur(IDX_YP) * drift;
        step.vec = cur;
        if (with_tmat) {
            step.tmat = symplectic_matrix(ds_step, k1);
        }
        if (with_disp) {
            const double lever = half_drift ? ds_half : ds_step;
            // d/d(delta) of the kick k0 / (1 + delta) is -kick / (1 + delta)
            step.disp = inv_scale * Eigen::Vector4d(-dxp * lever, -dxp, -dyp * lever, -dyp);
        }
        return step;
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
            const auto s1 = symplectic_kick(vec, a1 * ds, tmat_flag, disp_flag, true);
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
        case IntegrationMethod::MIDPOINT: {
            const auto [k0_a, k1_a] = geometric_k(vec, delta);
            const Eigen::Vector4d start = without_position(vec);
            const auto half =
                quadrupole_step(start, ds, std::abs(k1_a), k0_a, HALF * std::arg(k1_a), inv_scale, false, false);
            const auto [k0_b, k1_b] = geometric_k(with_position(half.vec, vec), delta);
            const Complex k0 = HALF * (k0_a + k0_b);
            const Complex k1 = HALF * (k1_a + k1_b);
            const auto full =
                quadrupole_step(start, ds, std::abs(k1), k0, HALF * std::arg(k1), inv_scale, tmat_flag, disp_flag);
            return {full.tmat, with_position(full.vec, vec), full.disp};
        }
        case IntegrationMethod::RK4: {
            const Eigen::Vector4d start = without_position(vec);
            const auto [k0_a, k1_a] = geometric_k(vec, delta);
            const auto s_a =
                quadrupole_step(start, HALF * ds, std::abs(k1_a), k0_a, HALF * std::arg(k1_a), inv_scale, false, false);
            const auto [k0_b, k1_b] = geometric_k(with_position(s_a.vec, vec), delta);
            const auto s_b =
                quadrupole_step(start, HALF * ds, std::abs(k1_b), k0_b, HALF * std::arg(k1_b), inv_scale, false, false);
            const auto [k0_c, k1_c] = geometric_k(with_position(s_b.vec, vec), delta);
            const auto s_c =
                quadrupole_step(start, ds, std::abs(k1_c), k0_c, HALF * std::arg(k1_c), inv_scale, false, false);
            const auto [k0_d, k1_d] = geometric_k(with_position(s_c.vec, vec), delta);
            const Complex k0 = RK4_OUTER_WEIGHT * (k0_a + k0_d) + RK4_INNER_WEIGHT * (k0_b + k0_c);
            const Complex k1 = RK4_OUTER_WEIGHT * (k1_a + k1_d) + RK4_INNER_WEIGHT * (k1_b + k1_c);
            const auto full =
                quadrupole_step(start, ds, std::abs(k1), k0, HALF * std::arg(k1), inv_scale, tmat_flag, disp_flag);
            return {full.tmat, with_position(full.vec, vec), full.disp};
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
