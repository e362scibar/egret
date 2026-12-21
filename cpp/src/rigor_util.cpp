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

#include <array>
#include <cmath>
#include <ranges>

namespace egret::util {

    namespace {
        constexpr double TWO = 2.0;
        //! Number of independent variables of the bend body: x, px, py, delta
        constexpr int BEND_VARS = 4;
        constexpr int BEND_X = 0;
        constexpr int BEND_PX = 1;
        constexpr int BEND_PY = 2;
        constexpr int BEND_DELTA = 3;
        //! Below this total kick |F| L [rad] the steering map uses the symplectic drift-kick-drift composition
        //! (error of order (|F| L)^2), because the closed form divides by |F|
        constexpr double STEERING_SMALL_KICK = 1.0e-8;

        /// @brief Value with its derivatives with respect to the bend-body variables (forward-mode differentiation).
        struct Dual {
            double v{0.0};
            Eigen::Matrix<double, BEND_VARS, 1> d{Eigen::Matrix<double, BEND_VARS, 1>::Zero()};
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
        Dual operator+(const Dual &a, const double b) {
            return {a.v + b, a.d};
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
        Dual operator/(const Dual &a, const double b) {
            return {a.v / b, a.d / b};
        }
        Dual sqrt(const Dual &a) {
            const double root = std::sqrt(a.v);
            return {root, a.d / (TWO * root)};
        }
        Dual atan2(const Dual &y, const Dual &x) {
            const double norm = x.v * x.v + y.v * y.v;
            return {std::atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / norm};
        }
        double sqrt(const double a) {
            return std::sqrt(a);
        }
        double atan2(const double y, const double x) {
            return std::atan2(y, x);
        }

        /// @brief Outputs of the closed-form bend body: exit position, exit momentum, and the
        ///        deviation of the turning angle from h L.
        template <class T> struct BendOut {
            T x1;
            T px1;
            T dphi;
        };

        /// @brief Closed-form bend body for h > 0 (see rigor_bend_map).
        template <class T>
        BendOut<T> bend_body(const T &x0, const T &px, const T &py, const T &delta, const double h, const double length,
                             const double beta0_sq) {
            // Every quantity is written as a small deviation from its on-axis value, so no digits are lost to
            // cancellation (the naive (u1 - 1) / h loses about eps / h at small amplitude).
            const T q_tr = TWO * delta + beta0_sq * (delta * delta) - py * py;
            const T q = q_tr - px * px;
            const T p_long = sqrt(1.0 + q);
            const double theta = h * length;
            const double cos_t = std::cos(theta);
            const double sin_t = std::sin(theta);
            const T shift = h * x0 - q / (1.0 + p_long);
            const T t_val = shift * cos_t + px * sin_t;
            const T t_minus_shift = px * sin_t - shift * (TWO * std::sin(0.5 * theta) * std::sin(0.5 * theta));
            const T w = q + t_minus_shift * (t_val + shift);
            const T root = sqrt(1.0 + w);
            const T px1 = px * cos_t - shift * sin_t;
            const T p1 = sqrt(1.0 + q_tr - px1 * px1);
            const T dphi = atan2(p1 * px - px1 * p_long, px1 * px + p1 * p_long);
            return {(t_val + w / (1.0 + root)) / h, px1, dphi};
        }

        /// @brief Outputs of the closed-form steering body: increments of x, y, z and the exit momenta.
        template <class T> struct SteeringOut {
            T x_inc;
            T y_inc;
            T z_inc;
            T px1;
            T py1;
        };

        /// @brief Closed-form steering body for a constant force (fx, fy) per length with |F| = force > 0.
        ///
        /// The momentum p(s) = p0 + F s is linear in s and q(s) = P^2 = A - |p|^2 is a concave quadratic. With u the
        /// momentum component along F, q = Q - u^2, so the integrals of 1/P and s/P reduce to an arc angle and a
        /// square-root difference.
        template <class T>
        SteeringOut<T> steering_body(const T &px, const T &py, const T &delta, const double fx, const double fy,
                                     const double force, const double length, const double beta0_sq) {
            const T a_val = 1.0 + TWO * delta + beta0_sq * (delta * delta);
            const T px1 = px + fx * length;
            const T py1 = py + fy * length;
            const T p0 = sqrt(a_val - px * px - py * py);
            const T p1 = sqrt(a_val - px1 * px1 - py1 * py1);
            const T u0 = (px * fx + py * fy) / force;
            const double kick = force * length;
            // P0 - P1 = |F| L (2 u0 + |F| L) / (P0 + P1) is evaluated without cancellation
            const T k_ratio = (TWO * u0 + kick) / (p0 + p1);
            const T numer = length * (p0 + u0 * k_ratio);
            const T denom = p0 * p1 + u0 * (u0 + kick);
            const T i_one = atan2(force * numer, denom) / force;   // integral of 1/P
            const T i_s = (length * k_ratio - u0 * i_one) / force; // integral of s/P
            return {px * i_one + fx * i_s, py * i_one + fy * i_s, length - (1.0 + beta0_sq * delta) * i_one, px1, py1};
        }

        Dual seed(const double value, const int index) {
            Dual out;
            out.v = value;
            out.d(index) = 1.0;
            return out;
        }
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

    egret::Vector6d rigor_bend_map(const egret::Vector6d &vec, const double curvature, const double length,
                                   const double beta0_sq) noexcept {
        // The body Hamiltonian is symmetric under (x, px, h) -> (-x, -px, -h)
        const double sign = curvature > 0.0 ? 1.0 : -1.0;
        const double h = sign * curvature;
        const double py = vec(IDX_PY);
        const double delta = vec(IDX_DELTA);
        const auto out = bend_body<double>(sign * vec(IDX_X), sign * vec(IDX_PX), py, delta, h, length, beta0_sq);
        egret::Vector6d res = vec;
        res(IDX_X) = sign * out.x1;
        res(IDX_PX) = sign * out.px1;
        res(IDX_Y) += py * (length + out.dphi / h);
        res(IDX_Z) += -beta0_sq * delta * length - (1.0 + beta0_sq * delta) * out.dphi / h;
        return res;
    }

    egret::Matrix6d rigor_bend_jacobian(const egret::Vector6d &vec, const double curvature, const double length,
                                        const double beta0_sq) noexcept {
        const double sign = curvature > 0.0 ? 1.0 : -1.0;
        const double h = sign * curvature;
        const Dual py = seed(vec(IDX_PY), BEND_PY);
        const Dual delta = seed(vec(IDX_DELTA), BEND_DELTA);
        const auto out = bend_body<Dual>(seed(sign * vec(IDX_X), BEND_X), seed(sign * vec(IDX_PX), BEND_PX), py, delta,
                                         h, length, beta0_sq);
        const Dual y_inc = py * (length + out.dphi / h);
        const Dual z_inc = -beta0_sq * delta * length - (1.0 + beta0_sq * delta) * out.dphi / h;
        constexpr std::array<int, BEND_VARS> STATE_INDEX{IDX_X, IDX_PX, IDX_PY, IDX_DELTA};
        // Jacobian in the mirrored variables; the mirror is undone by the signs of the (x, px) rows and columns
        egret::Matrix6d jac = egret::Matrix6d::Identity();
        for (const int k : std::views::iota(0, BEND_VARS)) {
            const int col = STATE_INDEX[static_cast<std::size_t>(k)];
            jac(IDX_X, col) = out.x1.d(k);
            jac(IDX_PX, col) = out.px1.d(k);
            jac(IDX_Y, col) = y_inc.d(k);
            jac(IDX_PY, col) = col == IDX_PY ? 1.0 : 0.0;
            jac(IDX_Z, col) = z_inc.d(k);
            jac(IDX_DELTA, col) = col == IDX_DELTA ? 1.0 : 0.0;
        }
        // Rows x, px and columns x, px flip sign with the mirror: J = m J' m
        if (sign < 0.0) {
            for (const int row : {IDX_X, IDX_PX}) {
                jac.row(row) *= -1.0;
            }
            for (const int col : {IDX_X, IDX_PX}) {
                jac.col(col) *= -1.0;
            }
        }
        return jac;
    }

    egret::Vector6d rigor_steering_map(const egret::Vector6d &vec, const double fx, const double fy,
                                       const double length, const double beta0_sq) noexcept {
        if (std::hypot(fx, fy) * length < STEERING_SMALL_KICK) {
            RigorForce force;
            force.fx = fx;
            force.fy = fy;
            const double half = 0.5 * length;
            return rigor_drift_map(rigor_kick_map(rigor_drift_map(vec, half, beta0_sq), force, length), half, beta0_sq);
        }
        const auto out = steering_body<double>(vec(IDX_PX), vec(IDX_PY), vec(IDX_DELTA), fx, fy, std::hypot(fx, fy),
                                               length, beta0_sq);
        egret::Vector6d res = vec;
        res(IDX_X) += out.x_inc;
        res(IDX_Y) += out.y_inc;
        res(IDX_Z) += out.z_inc;
        res(IDX_PX) = out.px1;
        res(IDX_PY) = out.py1;
        return res;
    }

    egret::Matrix6d rigor_steering_jacobian(const egret::Vector6d &vec, const double fx, const double fy,
                                            const double length, const double beta0_sq) noexcept {
        if (std::hypot(fx, fy) * length < STEERING_SMALL_KICK) {
            // The constant force has no gradient, so the kick Jacobian is the identity
            const double half = 0.5 * length;
            const egret::Vector6d mid = rigor_drift_map(vec, half, beta0_sq);
            return rigor_drift_jacobian(rigor_kick_map(mid, RigorForce{fx, fy}, length), half, beta0_sq) *
                   rigor_drift_jacobian(vec, half, beta0_sq);
        }
        const auto out =
            steering_body<Dual>(seed(vec(IDX_PX), BEND_PX), seed(vec(IDX_PY), BEND_PY),
                                seed(vec(IDX_DELTA), BEND_DELTA), fx, fy, std::hypot(fx, fy), length, beta0_sq);
        constexpr std::array<int, BEND_VARS> STATE_INDEX{IDX_X, IDX_PX, IDX_PY, IDX_DELTA};
        egret::Matrix6d jac = egret::Matrix6d::Identity();
        for (const int k : std::views::iota(BEND_PX, BEND_VARS)) {
            const int col = STATE_INDEX[static_cast<std::size_t>(k)];
            jac(IDX_X, col) = out.x_inc.d(k);
            jac(IDX_PX, col) = out.px1.d(k);
            jac(IDX_Y, col) = out.y_inc.d(k);
            jac(IDX_PY, col) = out.py1.d(k);
            jac(IDX_Z, col) = out.z_inc.d(k);
        }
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
