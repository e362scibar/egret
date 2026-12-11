/**
 * @file linear_magnet_util.cpp
 * @brief Exact canonical maps of linear magnets (quadrupole, dipole) in 6D coordinates.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// linear_magnet_util.cpp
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

#include "egret/linear_magnet_util.hpp"

#include <array>
#include <cmath>
#include <ranges>

namespace {

    /// |K s^2| below this value uses the Taylor series of the basis functions, above it the closed forms
    constexpr double SERIES_LIMIT = 4.0;
    /// Number of Taylor terms
    constexpr int SERIES_TERMS = 20;
    /// Number of factorials needed by the series
    constexpr int FACTORIAL_COUNT = 2 * SERIES_TERMS + 5;

    /// Factorials 0! .. (FACTORIAL_COUNT - 1)!
    std::array<double, FACTORIAL_COUNT> make_factorials() noexcept {
        std::array<double, FACTORIAL_COUNT> out{};
        out[0] = 1.0;
        for (const int n : std::views::iota(1, FACTORIAL_COUNT)) {
            out[static_cast<std::size_t>(n)] = out[static_cast<std::size_t>(n - 1)] * n;
        }
        return out;
    }

    const std::array<double, FACTORIAL_COUNT> &factorials() noexcept {
        static const auto fact = make_factorials();
        return fact;
    }

    /// Basis functions of x'' = -k x
    struct Basis {
        double c{0.0};
        double s{0.0};
        double t{0.0};
        double w{0.0};
    };

    /**
 * @brief Basis functions C = cos(sqrt(k) s), S = sin(sqrt(k) s) / sqrt(k), T = (1 - C) / k, W = (s - S) / k
 *        (cosh/sinh for k < 0), continued analytically to k = 0. They obey C' = -k S, S' = C, T' = S, W' = T.
 */
    Basis basis_functions(const double k, const double s) noexcept {
        Basis out;
        const double z = k * s * s;
        if (std::abs(z) < SERIES_LIMIT) {
            const auto &fact = factorials();
            double power = 1.0;
            for (const int n : std::views::iota(0, SERIES_TERMS)) {
                const auto i = static_cast<std::size_t>(2 * n);
                out.c += power / fact[i];
                out.s += power / fact[i + 1];
                out.t += power / fact[i + 2];
                out.w += power / fact[i + 3];
                power *= -z;
            }
            const double s2 = s * s;
            out.s *= s;
            out.t *= s2;
            out.w *= s2 * s;
            return out;
        }
        const double root = std::sqrt(std::abs(k));
        const double arg = root * s;
        if (k > 0.0) {
            out.c = std::cos(arg);
            out.s = std::sin(arg) / root;
        } else {
            out.c = std::cosh(arg);
            out.s = std::sinh(arg) / root;
        }
        out.t = (1.0 - out.c) / k;
        out.w = (s - out.s) / k;
        return out;
    }

} // namespace

egret::util::PlaneResult egret::util::plane_solution(const double x0, const double p0, const PlaneStrength &strength,
                                                     const double s) noexcept {
    const double k = strength.k;
    const double f = strength.f;
    const double f_d = strength.f_d;
    const Basis b = basis_functions(k, s);
    PlaneResult out;
    out.x = b.c * x0 + b.s * p0 + f * b.t;
    out.p = -k * b.s * x0 + b.c * p0 + f * b.s;
    out.jac << b.c, b.s, -k * b.s, b.c;
    out.d_delta << f_d * b.t, f_d * b.s;
    // dz = -f_d * integral of x; the integrals of C, S, T are S, T, W
    out.dz = -f_d * (b.s * x0 + b.t * p0 + f * b.w);
    out.dz_dv << -f_d * b.s, -f_d * b.t;
    out.dz_ddelta = -f_d * f_d * b.w;
    return out;
}

egret::Matrix6d egret::util::rotation6(const double tilt) noexcept {
    const double ct = std::cos(tilt);
    const double st = std::sin(tilt);
    egret::Matrix6d rmat = egret::Matrix6d::Identity();
    rmat(egret::IDX_X, egret::IDX_X) = ct;
    rmat(egret::IDX_X, egret::IDX_Y) = st;
    rmat(egret::IDX_Y, egret::IDX_X) = -st;
    rmat(egret::IDX_Y, egret::IDX_Y) = ct;
    rmat(egret::IDX_PX, egret::IDX_PX) = ct;
    rmat(egret::IDX_PX, egret::IDX_PY) = st;
    rmat(egret::IDX_PY, egret::IDX_PX) = -st;
    rmat(egret::IDX_PY, egret::IDX_PY) = ct;
    return rmat;
}

egret::util::LinearMagnetMap egret::util::linear_magnet_map(const egret::Vector6d &vec0, const Eigen::ArrayXd &s,
                                                            const PlaneStrength &strength_x,
                                                            const PlaneStrength &strength_y,
                                                            const double tilt) noexcept {
    const bool tilted = tilt != 0.0;
    const egret::Matrix6d rmat = tilted ? rotation6(tilt) : egret::Matrix6d::Identity().eval();
    const egret::Vector6d v = rmat * vec0;
    LinearMagnetMap out;
    out.vectors.resize(egret::STATE_DIM, s.size());
    out.jacobians.reserve(static_cast<std::size_t>(s.size()));
    for (const Eigen::Index i : std::views::iota(Eigen::Index{0}, s.size())) {
        const PlaneResult px = plane_solution(v(egret::IDX_X), v(egret::IDX_PX), strength_x, s(i));
        const PlaneResult py = plane_solution(v(egret::IDX_Y), v(egret::IDX_PY), strength_y, s(i));
        egret::Vector6d vec;
        vec << px.x, px.p, py.x, py.p, v(egret::IDX_Z) + px.dz + py.dz, v(egret::IDX_DELTA);
        egret::Matrix6d jac = egret::Matrix6d::Zero();
        jac.block<2, 2>(0, 0) = px.jac;
        jac.block<2, 2>(2, 2) = py.jac;
        jac.block<2, 1>(0, egret::IDX_DELTA) = px.d_delta;
        jac.block<2, 1>(2, egret::IDX_DELTA) = py.d_delta;
        jac.block<1, 2>(egret::IDX_Z, 0) = px.dz_dv.transpose();
        jac.block<1, 2>(egret::IDX_Z, 2) = py.dz_dv.transpose();
        jac(egret::IDX_Z, egret::IDX_Z) = 1.0;
        jac(egret::IDX_Z, egret::IDX_DELTA) = px.dz_ddelta + py.dz_ddelta;
        jac(egret::IDX_DELTA, egret::IDX_DELTA) = 1.0;
        if (tilted) {
            vec = rmat.transpose() * vec;
            jac = rmat.transpose() * jac * rmat;
        }
        out.vectors.col(i) = vec;
        out.jacobians.push_back(jac);
    }
    return out;
}
