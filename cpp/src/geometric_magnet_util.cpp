/**
 * @file geometric_magnet_util.cpp
 * @brief Linear magnet maps and additive dispersions of the geometric tracking method (the v0.3.3 formulas).
 * @author Hirokazu Maesaka
 * @date 2026
 */
// geometric_magnet_util.cpp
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

#include "egret/geometric_magnet_util.hpp"

#include <cmath>

namespace {
    /// Half, used by the derivative blocks
    constexpr double HALF = 0.5;
    /// Coefficient of the cubic term of the drift limit of ds/dK
    constexpr double DRIFT_LIMIT_CUBIC = 6.0;
    /// Order of the matrix blocks: (x, x') and (y, y')
    constexpr Eigen::Index PLANE_DIM = 2;
} // namespace

Eigen::Matrix4d egret::util::geometric_rotation_matrix(const double tilt) {
    const double ct = std::cos(tilt);
    const double st = std::sin(tilt);
    Eigen::Matrix4d rmat = Eigen::Matrix4d::Zero();
    rmat(0, 0) = ct;
    rmat(0, 2) = st;
    rmat(1, 1) = ct;
    rmat(1, 3) = st;
    rmat(2, 0) = -st;
    rmat(2, 2) = ct;
    rmat(3, 1) = -st;
    rmat(3, 3) = ct;
    return rmat;
}

Eigen::Matrix4d egret::util::geometric_quadrupole_matrix(const double length, const double k, const double tilt) {
    Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
    if (std::abs(k) == 0.0) {
        M(0, 1) = length;
        M(2, 3) = length;
        return M;
    }
    const double sqrtk = std::sqrt(std::abs(k));
    const double psi = sqrtk * length;
    Eigen::Matrix2d mf; // focusing block
    Eigen::Matrix2d md; // defocusing block
    mf << std::cos(psi), std::sin(psi) / sqrtk, -sqrtk * std::sin(psi), std::cos(psi);
    md << std::cosh(psi), std::sinh(psi) / sqrtk, sqrtk * std::sinh(psi), std::cosh(psi);
    M.block<PLANE_DIM, PLANE_DIM>(0, 0) = k < 0.0 ? md : mf;
    M.block<PLANE_DIM, PLANE_DIM>(2, 2) = k < 0.0 ? mf : md;
    if (std::abs(tilt) != 0.0) {
        const Eigen::Matrix4d rmat = geometric_rotation_matrix(tilt);
        M = rmat.transpose() * M * rmat;
    }
    return M;
}

Eigen::Vector4d egret::util::geometric_quadrupole_dispersion(const Eigen::Vector4d &vec, const double length,
                                                             const double k1, const double delta, const double tilt) {
    const double k = k1 / (1.0 + delta);
    if (std::abs(k) < GEOMETRIC_IGNORE_THRESHOLD) {
        return Eigen::Vector4d::Zero();
    }
    const double sqrtk = std::sqrt(std::abs(k));
    const double psi = sqrtk * length;
    const double cospsi = std::cos(psi);
    const double sinpsi = std::sin(psi);
    const double coshpsi = std::cosh(psi);
    const double sinhpsi = std::sinh(psi);
    Eigen::Matrix2d mf1;
    mf1 << sinpsi, -cospsi / sqrtk, sqrtk * cospsi, sinpsi;
    mf1 *= HALF * length * sqrtk;
    Eigen::Matrix2d mf2;
    mf2 << 0.0, sinpsi / sqrtk, sqrtk * sinpsi, 0.0;
    mf2 *= HALF;
    Eigen::Matrix2d md1;
    md1 << -sinhpsi, -coshpsi / sqrtk, -sqrtk * coshpsi, -sinhpsi;
    md1 *= HALF * length * sqrtk;
    Eigen::Matrix2d md2;
    md2 << 0.0, sinhpsi / sqrtk, -sqrtk * sinhpsi, 0.0;
    md2 *= HALF;
    const Eigen::Matrix2d mf = mf1 + mf2;
    const Eigen::Matrix2d md = md1 + md2;
    Eigen::Matrix4d M = Eigen::Matrix4d::Zero();
    M.block<PLANE_DIM, PLANE_DIM>(0, 0) = k < 0.0 ? md : mf;
    M.block<PLANE_DIM, PLANE_DIM>(2, 2) = k < 0.0 ? mf : md;
    Eigen::Vector4d disp;
    if (tilt == 0.0) {
        disp = M * vec;
    } else {
        const Eigen::Matrix4d rmat = geometric_rotation_matrix(tilt);
        disp = rmat.transpose() * M * rmat * vec;
    }
    // The blocks equal -k dM/dk at k = k1 / (1 + delta); dk/ddelta = -k / (1 + delta) gives the last factor
    return disp / (1.0 + delta);
}

egret::util::GeometricThickBlock egret::util::geometric_thick_block(const double strength, const double length) {
    double c = 1.0;
    double s = length;
    double ds_dk = -length * length * length / DRIFT_LIMIT_CUBIC; // drift limit; O(K) corrections are negligible
    if (std::abs(strength) >= GEOMETRIC_IGNORE_THRESHOLD) {
        const double root = std::sqrt(std::abs(strength));
        const double psi = root * length;
        if (strength > 0.0) { // focusing
            c = std::cos(psi);
            s = std::sin(psi) / root;
        } else { // defocusing
            c = std::cosh(psi);
            s = std::sinh(psi) / root;
        }
        ds_dk = (length * c - s) / (2.0 * strength);
    }
    GeometricThickBlock out;
    out.block << c, s, -strength * s, c;
    out.derivative << -HALF * length * s, ds_dk, -HALF * (s + length * c), -HALF * length * s;
    return out;
}

namespace {
    /// @brief Bending radius at the momentum deviation: rho (1 + delta).
    double bend_radius(const egret::util::GeometricBend &bend, const double delta) {
        return (bend.length / bend.angle) * (1.0 + delta);
    }
} // namespace

Eigen::Matrix4d egret::util::geometric_dipole_matrix(const GeometricBend &bend, const double section_length,
                                                     const double delta) {
    const double rho = bend_radius(bend, delta);
    Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
    if (bend.k1 == 0.0) { // simple dipole
        const double phi = section_length / rho;
        const double cosphi = std::cos(phi);
        const double sinphi = std::sin(phi);
        M(0, 0) = cosphi;
        M(0, 1) = rho * sinphi;
        M(1, 0) = -sinphi / rho;
        M(1, 1) = cosphi;
        M(2, 3) = section_length;
        return M;
    }
    // combined-function dipole
    const double k1 = bend.k1 / (1.0 + delta);
    const double kx = k1 + 1.0 / (rho * rho);
    const double ky = -k1;
    const double sqrtkx = std::sqrt(std::abs(kx));
    const double sqrtky = std::sqrt(std::abs(ky));
    const double psix = sqrtkx * section_length;
    const double psiy = sqrtky * section_length;
    if (kx < 0.0) { // defocusing dipole
        M(0, 0) = std::cosh(psix);
        M(0, 1) = std::sinh(psix) / sqrtkx;
        M(1, 0) = sqrtkx * std::sinh(psix);
        M(1, 1) = std::cosh(psix);
        M(2, 2) = std::cos(psiy);
        M(2, 3) = std::sin(psiy) / sqrtky;
        M(3, 2) = -sqrtky * std::sin(psiy);
        M(3, 3) = std::cos(psiy);
    } else if (ky < 0.0) { // focusing dipole
        M(0, 0) = std::cos(psix);
        M(0, 1) = std::sin(psix) / sqrtkx;
        M(1, 0) = -sqrtkx * std::sin(psix);
        M(1, 1) = std::cos(psix);
        M(2, 2) = std::cosh(psiy);
        M(2, 3) = std::sinh(psiy) / sqrtky;
        M(3, 2) = sqrtky * std::sinh(psiy);
        M(3, 3) = std::cosh(psiy);
    } else { // both focusing dipole
        M(0, 0) = std::cos(psix);
        M(0, 1) = std::sin(psix) / sqrtkx;
        M(1, 0) = -sqrtkx * std::sin(psix);
        M(1, 1) = std::cos(psix);
        M(2, 2) = std::cos(psiy);
        M(2, 3) = std::sin(psiy) / sqrtky;
        M(3, 2) = -sqrtky * std::sin(psiy);
        M(3, 3) = std::cos(psiy);
    }
    return M;
}

Eigen::Matrix4d egret::util::geometric_dipole_matrix_derivative(const GeometricBend &bend, const double section_length,
                                                                const double delta) {
    const double k = bend.k1 / (1.0 + delta);
    const double rho = bend_radius(bend, delta);
    const double dk_x = -(k + 2.0 / (rho * rho)) / (1.0 + delta);
    const double dk_y = k / (1.0 + delta);
    Eigen::Matrix4d tmat = Eigen::Matrix4d::Zero();
    tmat.block<PLANE_DIM, PLANE_DIM>(0, 0) =
        geometric_thick_block(k + 1.0 / (rho * rho), section_length).derivative * dk_x;
    tmat.block<PLANE_DIM, PLANE_DIM>(2, 2) = geometric_thick_block(-k, section_length).derivative * dk_y;
    return tmat;
}

Eigen::Vector4d egret::util::geometric_dipole_inhomogeneous_dispersion(const GeometricBend &bend,
                                                                       const double section_length,
                                                                       const double delta) {
    const double rho = bend_radius(bend, delta);
    const double kx = bend.k1 / (1.0 + delta) + 1.0 / (rho * rho);
    const GeometricThickBlock tb = geometric_thick_block(kx, section_length);
    Eigen::Vector4d disp = Eigen::Vector4d::Zero();
    disp(0) = (1.0 - tb.block(0, 0)) / (kx * rho);
    disp(1) = tb.block(0, 1) / rho;
    return disp;
}

Eigen::Vector4d egret::util::geometric_dipole_inhomogeneous_dispersion_derivative(const GeometricBend &bend,
                                                                                  const double section_length,
                                                                                  const double delta) {
    const double rho0 = bend.length / bend.angle;
    const double rho = bend_radius(bend, delta);
    const double k = bend.k1 / (1.0 + delta);
    const double kx = k + 1.0 / (rho * rho);
    const double dkx = -(k + 2.0 / (rho * rho)) / (1.0 + delta);
    const GeometricThickBlock tb = geometric_thick_block(kx, section_length);
    const double kx_rho = kx * rho;
    Eigen::Vector4d out = Eigen::Vector4d::Zero();
    out(0) = -tb.derivative(0, 0) * dkx / kx_rho - (1.0 - tb.block(0, 0)) * (dkx * rho + kx * rho0) / (kx_rho * kx_rho);
    out(1) = tb.derivative(0, 1) * dkx / rho - tb.block(0, 1) * rho0 / (rho * rho);
    return out;
}
