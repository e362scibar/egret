/**
 * @file dipole.hpp
 * @brief Dipole element class
 * @author Hirokazu Maesaka
 * @date 2025
 */
// dipole.hpp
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

#pragma once

#include "egret/element.hpp"
#include "egret/linear_magnet_util.hpp"

#include <utility>

namespace egret {
    class Dipole;
}
class egret::Dipole : public egret::Element {
protected:
    //! Focusing strengths below this magnitude are treated as a drift in the transfer block
    static constexpr double FOCUSING_IGNORE_THRESHOLD = 1.0e-15;

    //! Quadrupole component strength k1 (1/m^2)
    double k1_;
    //! Entrance/exit edge angle (radians)
    double e1_, e2_;
    //! Entrance/exit pole-face curvature (1/m)
    double h1_, h2_;

    /**
     * @brief Plane strengths of the dipole at a relative momentum deviation.
     *
     * With h = 1 / rho the strict second-order Hamiltonian has K = k1 + h^2 and the bending force f = h delta in the
     * horizontal plane, and K = -k1 in the vertical plane. The focusing does not depend on delta (no chromaticity).
     * @param delta Relative momentum deviation
     * @return std::pair<util::PlaneStrength, util::PlaneStrength> Horizontal and vertical strengths
     */
    std::pair<util::PlaneStrength, util::PlaneStrength> plane_strengths(double delta) const noexcept;

    /**
     * @brief Canonical vectors and Jacobians at the positions s (the edge angles and the tilt do not enter).
     * @param vec0 Initial canonical vector
     * @param s Positions from the entrance (m)
     * @return util::LinearMagnetMap Vectors and Jacobians
     */
    util::LinearMagnetMap magnet_map(const egret::Vector6d &vec0, const Eigen::ArrayXd &s) const noexcept;

public:
    /**
     * @brief Construct a new Dipole object.
     * @param name Name of the dipole element
     * @param length Length of the dipole element
     * @param angle Bending angle (radians)
     * @param k1 Quadrupole component strength k1 (1/m^2)
     * @param e1 Entrance edge angle (radians)
     * @param e2 Exit edge angle (radians)
     * @param h1 Entrance pole-face curvature (1/m)
     * @param h2 Exit pole-face curvature (1/m)
     * @param dx Horizontal displacement (m)
     * @param dy Vertical displacement (m)
     * @param ds Longitudinal displacement (m)
     * @param tilt Tilt angle (radians)
     * @param info Additional information string
     * @throws std::invalid_argument if angle is zero.
     */
    Dipole(const std::string &name, const double length, const double angle, const double k1 = 0.0,
           const double e1 = 0.0, const double e2 = 0.0, const double h1 = 0.0, const double h2 = 0.0,
           const double dx = 0.0, const double dy = 0.0, const double ds = 0.0, const double tilt = 0.0,
           const std::string &info = "") noexcept(false);
    /**
     * @brief Destroy the Dipole object
     */
    virtual ~Dipole() noexcept = default;

    /**
     * @brief Get the quadrupole component strength k1 of the dipole.
     * @return double Quadrupole component strength k1 (1/m^2)
     */
    double k1() const {
        return k1_;
    }
    /**
     * @brief Get the entrance edge angle of the dipole.
     * @return double Entrance edge angle (radians)
     */
    double e1() const {
        return e1_;
    }
    /**
     * @brief Get the exit edge angle of the dipole.
     * @return double Exit edge angle (radians)
     */
    double e2() const {
        return e2_;
    }
    /**
     * @brief Get the entrance pole-face curvature of the dipole.
     * @return double Entrance pole-face curvature (1/m)
     */
    double h1() const {
        return h1_;
    }
    /**
     * @brief Get the exit pole-face curvature of the dipole.
     * @return double Exit pole-face curvature (1/m)
     */
    double h2() const {
        return h2_;
    }
    /**
     * @brief Get the bending radius of the dipole.
     * @return double Bending radius (m)
     */
    double rho() const {
        return length_ / angle_;
    }

    /**
     * @brief Set the quadrupole component strength k1 of the dipole.
     * @param k1 Quadrupole component strength k1 (1/m^2)
     */
    void k1(const double k1) {
        k1_ = k1;
    }
    /**
     * @brief Set the entrance edge angle of the dipole.
     * @param e1 Entrance edge angle (radians)
     */
    void e1(const double e1) {
        e1_ = e1;
    }
    /**
     * @brief Set the exit edge angle of the dipole.
     * @param e2 Exit edge angle (radians)
     */
    void e2(const double e2) {
        e2_ = e2;
    }
    /**
     * @brief Set the entrance pole-face curvature of the dipole.
     * @param h1 Entrance pole-face curvature (1/m)
     */
    void h1(const double h1) {
        h1_ = h1;
    }
    /**
     * @brief Set the exit pole-face curvature of the dipole.
     * @param h2 Exit pole-face curvature (1/m)
     */
    void h2(const double h2) {
        h2_ = h2;
    }

    /**
     * @brief Transfer matrix (Jacobian of the map at cood0) of the dipole.
     * @param cood0 Initial coordinate in the element frame (zero coordinate if omitted)
     * @param ds Maximum step size (not used)
     * @return egret::Matrix6d 6x6 transfer matrix
     */
    egret::Matrix6d canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0, double ds = 0.1) const
        noexcept(false) override;

    /**
     * @brief Transfer matrices along the dipole.
     * @param cood0 Initial coordinate in the element frame (zero coordinate if omitted)
     * @param ds Maximum step size (m)
     * @param endpoint If true, include the endpoint
     * @return Matrices and the positions s (m)
     */
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0, double ds = 0.1,
                                           bool endpoint = false) const noexcept(false) override;

    /**
     * @brief Canonical map of the dipole.
     * @param vec0 Initial canonical vector
     * @param ds Maximum step size (not used)
     * @return egret::Vector6d Canonical vector at the end of the dipole
     */
    egret::Vector6d canonical2_map_vector(const egret::Vector6d &vec0, double ds = 0.1) const noexcept(false) override;

    /// @brief Geometric map of the dipole: the v0.3.3 map M(delta) v + eta0(delta) delta.
    Eigen::Vector4d geometric_map_vector(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric map array along the dipole, 4 x N.
    Eigen::Matrix<double, 4, Eigen::Dynamic> geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                        double ds = 0.1, bool endpoint = true) const
        noexcept(false) override;

    /// @brief Geometric transfer matrix and additive dispersion (v0.3.3) of the dipole.
    GeometricMatrix geometric_local_transfer_matrix(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric transfer matrices and additive dispersions along the dipole.
    std::tuple<std::vector<GeometricMatrix>, Eigen::ArrayXd>
    geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, double ds = 0.1,
                                          bool endpoint = false) const noexcept(false) override;

    /// @brief Curvature h = angle / length of the reference path.
    double rigor_curvature() const noexcept override {
        return angle_ / length_;
    }

    /// @brief A dipole without a quadrupole component is the exact bend body.
    bool rigor_exact_body() const noexcept override {
        return k1_ == 0.0 || fixed_delta();
    }

    /// @brief A combined-function dipole uses the fixed-delta closed form under canonical_fixed_delta.
    bool rigor_fixed_delta_closed_form() const noexcept override {
        return k1_ != 0.0 && fixed_delta();
    }

    /// @brief A dipole keeps the exact drift (angle = 0) under canonical_fixed_delta.
    bool rigor_fixed_delta_drift() const noexcept override {
        return false;
    }

    /// @brief Exact bend body for k1 = 0, the fixed-delta closed form (Memo 2026-012) for k1 != 0.
    RigorStep rigor_exact_map(const egret::Vector6d &vec, double length, double beta0_sq, bool want_jacobian) const
        noexcept(false) override;

    /// @brief Quadrupole component force (-k1 x, k1 y) of the combined-function dipole, in the element frame.
    egret::util::RigorForce rigor_field(double x, double y) const noexcept(false) override;

    /**
     * @brief Canonical map array along the dipole.
     * @param vec0 Initial canonical vector
     * @param ds Maximum step size (m)
     * @param endpoint If true, include the endpoint
     * @return egret::Matrix6Xd Canonical vectors, shape (6, N)
     */
    egret::Matrix6Xd canonical2_map_vector_array(const egret::Vector6d &vec0, double ds = 0.1,
                                                 bool endpoint = true) const noexcept(false) override;

    // Get a partial dipole starting from the specified longitudinal position
    std::shared_ptr<Element> partial_element_from_s(double s) const noexcept(false) override;

    // Calculate radiation integrals contribution through the dipole
    std::tuple<double, double, double, double, double, double>
    radiation_integrals(const Coordinate &cood0, const Envelope &evlp0, const Dispersion &disp0, double ds = 0.1) const
        noexcept(false) override;

    /**
     * @brief Clone the Dipole object.
     * @return std::shared_ptr<Element> Shared pointer to the cloned Dipole object
     */
    std::shared_ptr<Element> clone() const noexcept override {
        return std::make_shared<Dipole>(*this);
    }
};
