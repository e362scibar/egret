/**
 * @file fixed_delta_util.cpp
 * @brief Closed-form maps of the fixed-delta (canonical_fixed_delta) tracking.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// fixed_delta_util.cpp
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

#include "egret/fixed_delta_util.hpp"

#include <array>
#include <cmath>
#include <ranges>

#include "egret/linear_magnet_util.hpp"

namespace egret::util {

    namespace {
        constexpr double HALF = 0.5;
        constexpr double TWO = 2.0;
        //! Independent variables of the map: x, px, y, py, delta (in the tilted frame)
        constexpr int FD_VARS = 5;
        constexpr int FD_X = 0;
        constexpr int FD_PX = 1;
        constexpr int FD_Y = 2;
        constexpr int FD_PY = 3;
        constexpr int FD_DELTA = 4;
        //! |K s^2| below this value uses the Taylor series of the basis functions, above it the closed forms
        constexpr double SERIES_LIMIT = 1.0;
        //! Number of Taylor terms (|K s^2| < 1 converges far below machine precision)
        constexpr int SERIES_TERMS = 10;
        constexpr int FACTORIAL_COUNT = 2 * SERIES_TERMS + 4;

        /// @brief Value with its derivatives with respect to (x, px, y, py, delta) (forward-mode differentiation).
        struct Dual {
            double v{0.0};
            Eigen::Matrix<double, FD_VARS, 1> d{Eigen::Matrix<double, FD_VARS, 1>::Zero()};
        };

        Dual operator+(const Dual &a, const Dual &b) {
            return {a.v + b.v, a.d + b.d};
        }
        Dual operator-(const Dual &a, const Dual &b) {
            return {a.v - b.v, a.d - b.d};
        }
        Dual operator-(const Dual &a) {
            return {-a.v, -a.d};
        }
        Dual operator*(const Dual &a, const Dual &b) {
            return {a.v * b.v, a.d * b.v + b.d * a.v};
        }
        Dual operator/(const Dual &a, const Dual &b) {
            return {a.v / b.v, (a.d - b.d * (a.v / b.v)) / b.v};
        }
        Dual operator+(const double a, const Dual &b) {
            return {a + b.v, b.d};
        }
        Dual operator-(const Dual &a, const double b) {
            return {a.v - b, a.d};
        }
        Dual operator-(const double a, const Dual &b) {
            return {a - b.v, -b.d};
        }
        Dual operator*(const Dual &a, const double b) {
            return {a.v * b, a.d * b};
        }
        Dual operator*(const double a, const Dual &b) {
            return {a * b.v, b.d * a};
        }
        Dual operator/(const double a, const Dual &b) {
            return {a / b.v, -b.d * (a / (b.v * b.v))};
        }

        double val(const double a) noexcept {
            return a;
        }
        double val(const Dual &a) noexcept {
            return a.v;
        }
        double fd_sqrt(const double a) noexcept {
            return std::sqrt(a);
        }
        Dual fd_sqrt(const Dual &a) noexcept {
            const double root = std::sqrt(a.v);
            return {root, a.d / (TWO * root)};
        }
        double fd_sin(const double a) noexcept {
            return std::sin(a);
        }
        Dual fd_sin(const Dual &a) noexcept {
            return {std::sin(a.v), a.d * std::cos(a.v)};
        }
        double fd_cos(const double a) noexcept {
            return std::cos(a);
        }
        Dual fd_cos(const Dual &a) noexcept {
            return {std::cos(a.v), -a.d * std::sin(a.v)};
        }
        double fd_sinh(const double a) noexcept {
            return std::sinh(a);
        }
        Dual fd_sinh(const Dual &a) noexcept {
            return {std::sinh(a.v), a.d * std::cosh(a.v)};
        }
        double fd_cosh(const double a) noexcept {
            return std::cosh(a);
        }
        Dual fd_cosh(const Dual &a) noexcept {
            return {std::cosh(a.v), a.d * std::sinh(a.v)};
        }

        /// @brief Constant of the scalar type T (zero derivatives).
        template <class T> T constant(double v) noexcept;
        template <> double constant<double>(const double v) noexcept {
            return v;
        }
        template <> Dual constant<Dual>(const double v) noexcept {
            return {v, Eigen::Matrix<double, FD_VARS, 1>::Zero()};
        }

        /// @brief Independent variable number index of type T with the given value.
        template <class T> T variable(double v, int index) noexcept;
        template <> double variable<double>(const double v, const int index) noexcept {
            (void)index;
            return v;
        }
        template <> Dual variable<Dual>(const double v, const int index) noexcept {
            Dual out{v, Eigen::Matrix<double, FD_VARS, 1>::Zero()};
            out.d(index) = 1.0;
            return out;
        }

        /// @brief Inverse factorials 1/0! .. 1/(FACTORIAL_COUNT - 1)!
        const std::array<double, FACTORIAL_COUNT> &inverse_factorials() noexcept {
            static const auto table = [] {
                std::array<double, FACTORIAL_COUNT> out{};
                double fact = 1.0;
                out[0] = 1.0;
                for (const int n : std::views::iota(1, FACTORIAL_COUNT)) {
                    fact *= n;
                    out[static_cast<std::size_t>(n)] = 1.0 / fact;
                }
                return out;
            }();
            return table;
        }

        /// @brief Basis functions of q'' = -kappa q: C = cos, S = sin / sqrt(kappa), T = (1 - C) / kappa, W = (s - S) / kappa.
        template <class T> struct Basis {
            T c;
            T s;
            T t;
            T w;
        };

        /**
         * @brief Basis functions of kappa and the path length s, continued analytically to kappa = 0 and to
         *        kappa < 0 (hyperbolic). A Taylor series in z = kappa s^2 is used for |z| < 1.
         */
        template <class T> Basis<T> basis_functions(const T &kappa, const double s) noexcept {
            const T z = kappa * (s * s);
            Basis<T> out{constant<T>(0.0), constant<T>(0.0), constant<T>(0.0), constant<T>(0.0)};
            if (std::abs(val(z)) < SERIES_LIMIT) {
                const auto &inv_fact = inverse_factorials();
                T power = constant<T>(1.0);
                for (const int n : std::views::iota(0, SERIES_TERMS)) {
                    const auto idx = static_cast<std::size_t>(2 * n);
                    out.c = out.c + power * inv_fact[idx];
                    out.s = out.s + power * inv_fact[idx + 1];
                    out.t = out.t + power * inv_fact[idx + 2];
                    out.w = out.w + power * inv_fact[idx + 3];
                    power = power * (-z);
                }
                out.s = out.s * s;
                out.t = out.t * (s * s);
                out.w = out.w * (s * s * s);
                return out;
            }
            const bool focusing = val(kappa) > 0.0;
            const T root = fd_sqrt(focusing ? kappa : -kappa);
            const T theta = root * s;
            out.c = focusing ? fd_cos(theta) : fd_cosh(theta);
            out.s = (focusing ? fd_sin(theta) : fd_sinh(theta)) / root;
            out.t = (1.0 - out.c) / kappa;
            out.w = (s - out.s) / kappa;
            return out;
        }

        /// @brief Position, canonical momentum and path-length change of one plane.
        template <class T> struct PlaneState {
            T x;
            T p;
            T dz;
        };

        /**
         * @brief Closed-form solution of one plane: q = p / P obeys q' = -kappa x + phi with kappa = K / P and
         *        phi = (force + h (P - 1)) / P. The path-length change is -P_delta (h int x + int q^2 / 2).
         */
        template <class T>
        PlaneState<T> solve_plane(const T &x0, const T &p0, const FixedDeltaPlane &plane, const T &mom, const T &mom_d,
                                  const double s) noexcept {
            const T q0 = p0 / mom;
            const T kappa = plane.stiffness / mom;
            const T phi = (plane.force + plane.curvature * (mom - 1.0)) / mom;
            const Basis<T> b = basis_functions(kappa, s);
            // int_0^s S^2 = W(2 s) / 4 and int_0^s C^2 = s - kappa int S^2, since C^2 + kappa S^2 = 1
            const T int_s2 = basis_functions(kappa, TWO * s).w * 0.25;
            const T q_s = (phi - kappa * x0);
            const T int_x = b.s * x0 + b.t * q0 + phi * b.w;
            const T int_q2 = q_s * q_s * int_s2 + q0 * q0 * (s - kappa * int_s2) + q_s * q0 * (b.s * b.s);
            PlaneState<T> out{b.c * x0 + b.s * q0 + phi * b.t, mom * (-kappa * b.s * x0 + b.c * q0 + phi * b.s),
                              -mom_d * (plane.curvature * int_x + HALF * int_q2)};
            return out;
        }

        /// @brief Result of the map in the tilted frame, as values of type T.
        template <class T> struct TiltedState {
            T x;
            T px;
            T y;
            T py;
            T z;
            T delta;
        };

        template <class T>
        TiltedState<T> evolve(const egret::Vector6d &v, const double length, const double beta0_sq,
                              const FixedDeltaPlane &plane_x, const FixedDeltaPlane &plane_y) noexcept {
            const T x0 = variable<T>(v(egret::IDX_X), FD_X);
            const T px0 = variable<T>(v(egret::IDX_PX), FD_PX);
            const T y0 = variable<T>(v(egret::IDX_Y), FD_Y);
            const T py0 = variable<T>(v(egret::IDX_PY), FD_PY);
            const T delta = variable<T>(v(egret::IDX_DELTA), FD_DELTA);
            const T mom = fd_sqrt(1.0 + TWO * delta + beta0_sq * (delta * delta));
            const T mom_d = (1.0 + beta0_sq * delta) / mom;
            const PlaneState<T> sx = solve_plane(x0, px0, plane_x, mom, mom_d, length);
            const PlaneState<T> sy = solve_plane(y0, py0, plane_y, mom, mom_d, length);
            const T z = v(egret::IDX_Z) + length * (1.0 - mom_d) + sx.dz + sy.dz;
            return {sx.x, sx.p, sy.x, sy.p, z, delta};
        }

        egret::Vector6d rotate_in(const egret::Vector6d &vec, const double tilt) noexcept {
            return tilt == 0.0 ? vec : (rotation6(tilt) * vec).eval();
        }

    } // namespace

    egret::Vector6d fixed_delta_map(const egret::Vector6d &vec, const double length, const double beta0_sq,
                                    const FixedDeltaPlane &plane_x, const FixedDeltaPlane &plane_y,
                                    const double tilt) noexcept {
        const TiltedState<double> st = evolve<double>(rotate_in(vec, tilt), length, beta0_sq, plane_x, plane_y);
        egret::Vector6d out;
        out << st.x, st.px, st.y, st.py, st.z, st.delta;
        return tilt == 0.0 ? out : (rotation6(tilt).transpose() * out).eval();
    }

    egret::Matrix6d fixed_delta_jacobian(const egret::Vector6d &vec, const double length, const double beta0_sq,
                                         const FixedDeltaPlane &plane_x, const FixedDeltaPlane &plane_y,
                                         const double tilt) noexcept {
        const TiltedState<Dual> st = evolve<Dual>(rotate_in(vec, tilt), length, beta0_sq, plane_x, plane_y);
        egret::Matrix6d jac = egret::Matrix6d::Zero();
        const std::array<const Dual *, 4> rows{&st.x, &st.px, &st.y, &st.py};
        for (const auto row : std::views::iota(std::size_t{0}, rows.size())) {
            const auto r = static_cast<Eigen::Index>(row);
            jac.block<1, 4>(r, 0) = rows[row]->d.head<4>().transpose();
            jac(r, egret::IDX_DELTA) = rows[row]->d(FD_DELTA);
        }
        jac.block<1, 4>(egret::IDX_Z, 0) = st.z.d.head<4>().transpose();
        jac(egret::IDX_Z, egret::IDX_Z) = 1.0;
        jac(egret::IDX_Z, egret::IDX_DELTA) = st.z.d(FD_DELTA);
        jac(egret::IDX_DELTA, egret::IDX_DELTA) = 1.0;
        if (tilt == 0.0) {
            return jac;
        }
        const egret::Matrix6d rmat = rotation6(tilt);
        return rmat.transpose() * jac * rmat;
    }

    egret::Vector6d fixed_delta_drift_map(const egret::Vector6d &vec, const double length,
                                          const double beta0_sq) noexcept {
        // Direct formulas of the K = 0 case of fixed_delta_map (the stepped elements call this at every step)
        const double delta = vec(egret::IDX_DELTA);
        const double mom = std::sqrt(1.0 + TWO * delta + beta0_sq * delta * delta);
        const double mom_d = (1.0 + beta0_sq * delta) / mom;
        const double px = vec(egret::IDX_PX);
        const double py = vec(egret::IDX_PY);
        egret::Vector6d out = vec;
        out(egret::IDX_X) += length * px / mom;
        out(egret::IDX_Y) += length * py / mom;
        out(egret::IDX_Z) += length * (1.0 - mom_d - HALF * mom_d / (mom * mom) * (px * px + py * py));
        return out;
    }

    egret::Matrix6d fixed_delta_drift_jacobian(const egret::Vector6d &vec, const double length,
                                               const double beta0_sq) noexcept {
        const double delta = vec(egret::IDX_DELTA);
        const double mom = std::sqrt(1.0 + TWO * delta + beta0_sq * delta * delta);
        const double mom_d = (1.0 + beta0_sq * delta) / mom;
        // d(mom_d)/d(delta) = (beta0^2 - mom_d^2) / mom
        const double mom_dd = (beta0_sq - mom_d * mom_d) / mom;
        const double px = vec(egret::IDX_PX);
        const double py = vec(egret::IDX_PY);
        const double p_sq = px * px + py * py;
        const double inv_mom_sq = 1.0 / (mom * mom);
        egret::Matrix6d jac = egret::Matrix6d::Identity();
        jac(egret::IDX_X, egret::IDX_PX) = length / mom;
        jac(egret::IDX_Y, egret::IDX_PY) = length / mom;
        // d(1/P)/d(delta) = -mom_d / P^2 because dP/d(delta) = mom_d
        jac(egret::IDX_X, egret::IDX_DELTA) = -length * px * mom_d * inv_mom_sq;
        jac(egret::IDX_Y, egret::IDX_DELTA) = -length * py * mom_d * inv_mom_sq;
        jac(egret::IDX_Z, egret::IDX_PX) = -length * mom_d * inv_mom_sq * px;
        jac(egret::IDX_Z, egret::IDX_PY) = -length * mom_d * inv_mom_sq * py;
        // d(mom_d / P^2)/d(delta) = mom_dd / P^2 - 2 mom_d^2 / P^3 with dP/d(delta) = mom_d
        const double coeff_d = mom_dd * inv_mom_sq - TWO * mom_d * mom_d * inv_mom_sq / mom;
        jac(egret::IDX_Z, egret::IDX_DELTA) = -length * (mom_dd + HALF * coeff_d * p_sq);
        return jac;
    }

    egret::Vector6d fixed_delta_rhs(const egret::Vector6d &vec, const double fx, const double fy,
                                    const double beta0_sq) noexcept {
        const double delta = vec(egret::IDX_DELTA);
        const double mom = std::sqrt(1.0 + TWO * delta + beta0_sq * delta * delta);
        const double mom_d = (1.0 + beta0_sq * delta) / mom;
        const double px = vec(egret::IDX_PX);
        const double py = vec(egret::IDX_PY);
        egret::Vector6d out = egret::Vector6d::Zero();
        out(egret::IDX_X) = px / mom;
        out(egret::IDX_Y) = py / mom;
        out(egret::IDX_PX) = fx;
        out(egret::IDX_PY) = fy;
        out(egret::IDX_Z) = 1.0 - mom_d - HALF * mom_d / (mom * mom) * (px * px + py * py);
        return out;
    }

} // namespace egret::util
