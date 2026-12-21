/**
 * @file steering.hpp
 * @brief Steering magnet class definition
 * @author Hirokazu Maesaka
 * @date 2025
 */
// steering.hpp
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
#include "egret/drift.hpp"

namespace egret {
    class Steering;
}

class egret::Steering : public egret::Element {
protected:
    //!< Kick angle in the x direction (radians)
    double kick_x_;
    //!< Kick angle in the y direction (radians)
    double kick_y_;

    /**
     * @brief Canonical momentum kick (dpx, dpy) over the whole magnet, rotated by the tilt angle.
     * @return Tuple of (dpx, dpy)
     */
    std::tuple<double, double> tilted_kick() const noexcept;

    /**
     * @brief Fraction of the kick applied up to s (1 for a zero-length magnet, i.e. a thin kick).
     * @param s Position from the entrance [m]
     * @return Fraction in [0, 1]
     */
    double kick_fraction(double s) const noexcept;

    /**
     * @brief Exact map of H = (px^2 + py^2) / 2 - (kx x + ky y) / L up to the position s.
     * @param vec0 Initial canonical vector
     * @param s Position from the entrance [m]
     * @return Canonical vector at s
     */
    egret::Vector6d map_to(const egret::Vector6d &vec0, double s) const noexcept;

    /**
     * @brief Jacobian of the map up to the position s.
     * @param vec0 Initial canonical vector
     * @param s Position from the entrance [m]
     * @return 6 x 6 Jacobian
     */
    egret::Matrix6d jacobian_to(const egret::Vector6d &vec0, double s) const noexcept;

public:
    /**
     * @brief Construct a new Steering object
     * @param name Object name
     * @param length Length of the steering magnet
     * @param kick_x Kick angle in the x direction (radians)
     * @param kick_y Kick angle in the y direction (radians
     * @param dx Transverse offset in x
     * @param dy Transverse offset in y
     * @param ds Longitudinal offset
     * @param tilt Tilt angle
     * @param info Additional info string
     */
    Steering(const std::string &name, const double length, const double kick_x = 0.0, const double kick_y = 0.0,
             const double dx = 0.0, const double dy = 0.0, const double ds = 0.0, const double tilt = 0.0,
             const std::string &info = "")
        : Element(name, length, 0.0, dx, dy, ds, tilt, info), kick_x_(kick_x), kick_y_(kick_y) {
    }
    /**
     * @brief Destroy the Steering object
     */
    virtual ~Steering() noexcept = default;

    /**
     * @brief Get the kick angle in the x direction
     * @return double Kick angle in the x direction (radians)
     */
    double kick_x() const {
        return kick_x_;
    }
    /**
     * @brief Get the kick angle in the y direction
     * @return double Kick angle in the y direction (radians)
     */
    double kick_y() const {
        return kick_y_;
    }
    /**
     * @brief Get the kick angles in both x and y directions
     * @return std::tuple<double, double> Kick angles (kick_x, kick_y) in radians
     */
    std::tuple<double, double> kick() const {
        return std::make_tuple(kick_x_, kick_y_);
    }

    /**
     * @brief Set the kick angle in the x direction
     * @param kick_x Kick angle in the x direction (radians)
     */
    void kick_x(const double kick_x) {
        kick_x_ = kick_x;
    }
    /**
     * @brief Set the kick angle in the y direction
     * @param kick_y Kick angle in the y direction (radians)
     */
    void kick_y(const double kick_y) {
        kick_y_ = kick_y;
    }
    /**
     * @brief Set the kick angles in both x and y directions
     * @param kick_x Kick angle in the x direction (radians)
     * @param kick_y Kick angle in the y direction (radians)
     */
    void kick(const double kick_x, const double kick_y) {
        kick_x_ = kick_x;
        kick_y_ = kick_y;
    }

    /**
     * @brief Set the kick angles in both x and y directions if provided.
     * @param kick_x Kick angle in the x direction (radians) or std::nullopt to leave unchanged
     * @param kick_y Kick angle in the y direction (radians) or std::nullopt to leave unchanged
     */
    void set_steering(const std::optional<double> &kick_x, const std::optional<double> &kick_y) {
        if (kick_x) {
            kick_x_ = *kick_x;
        }
        if (kick_y) {
            kick_y_ = *kick_y;
        }
    }

    /**
     * @brief Transfer matrix (Jacobian of the map at cood0) of the steering magnet.
     * @param cood0 Initial coordinate (zero if omitted)
     * @param ds Step size (not used here)
     * @return 6 x 6 transfer matrix
     */
    egret::Matrix6d canonical2_local_transfer_matrix(std::optional<Coordinate> const &cood0 = std::nullopt,
                                                     const double ds = 0.1) const noexcept(false) override;

    /**
     * @brief Array of transfer matrices along the steering magnet.
     * @param cood0 Initial coordinate (zero if omitted)
     * @param ds Maximum step size
     * @param endpoint Include endpoint
     * @return Array of 6 x 6 transfer matrices and the s array
     */
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0 = std::nullopt, const double ds = 0.1,
                                           const bool endpoint = false) const noexcept(false) override;

    /**
     * @brief Canonical map of the steering magnet (uniform transverse kick over its length).
     * @param vec0 Initial canonical vector
     * @param ds Step size (not used here)
     * @return Canonical vector at the end of the magnet
     */
    egret::Vector6d canonical2_map_vector(const egret::Vector6d &vec0, double ds = 0.1) const noexcept(false) override;

    /// @brief Constant kick force (kick / length; the whole kick for a zero-length magnet) in the element frame.
    egret::util::RigorForce rigor_field(double x, double y) const noexcept(false) override;

    /// @brief A thick steering magnet (constant force) has a closed-form map.
    bool rigor_exact_body() const noexcept override {
        return true;
    }

    /// @brief Closed-form map over the whole magnet (see util::rigor_steering_map).
    RigorStep rigor_exact_map(const egret::Vector6d &vec, double length, double beta0_sq, bool want_jacobian) const
        noexcept(false) override;

    /// @brief A steering magnet keeps the exact drift under canonical_fixed_delta.
    bool rigor_fixed_delta_drift() const noexcept override {
        return false;
    }

    /// @brief A zero-length steering magnet applies its kick as a thin kick.
    bool rigor_acts_on_zero_length() const noexcept override {
        return true;
    }

    /**
     * @brief Canonical map array along the steering magnet.
     * @param vec0 Initial canonical vector
     * @param ds Maximum step size
     * @param endpoint Include endpoint
     * @return 6 x N canonical vectors
     */
    egret::Matrix6Xd canonical2_map_vector_array(const egret::Vector6d &vec0, double ds = 0.1,
                                                 bool endpoint = false) const noexcept(false) override;

    /// @brief Geometric map of the steering magnet: a uniform kick kick / (1 + delta) over its length.
    Eigen::Vector4d geometric_map_vector(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric map array along the steering magnet, 4 x N.
    Eigen::Matrix<double, 4, Eigen::Dynamic> geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                        double ds = 0.1, bool endpoint = false) const
        noexcept(false) override;

    /// @brief Geometric transfer matrix (drift) and additive dispersion -kick / (1 + delta) of the magnet.
    GeometricMatrix geometric_local_transfer_matrix(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric transfer matrices and additive dispersions along the steering magnet.
    std::tuple<std::vector<GeometricMatrix>, Eigen::ArrayXd>
    geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, double ds = 0.1,
                                          bool endpoint = false) const noexcept(false) override;

    /// @brief Partial element starting at s; the total kick is scaled by the remaining length fraction.
    /// @param s Longitudinal start position [m].
    /// @return Partial element.
    std::shared_ptr<Element> partial_element_from_s(double s) const noexcept(false) override;

    /**
     * @brief Clone the Steering object.
     * @return std::shared_ptr<Element> Shared pointer to the cloned Steering object
     */
    std::shared_ptr<Element> clone() const noexcept override {
        return std::make_shared<Steering>(*this);
    }

    /**
     * @brief Calculate radiation integrals contribution through the steering element.
     * @param cood0 Initial coordinate
     * @param evlp0 Initial envelope
     * @param disp0 Initial dispersion
     * @param ds Step size for integration
     * @return std::tuple<double, double, double, double, double, double>
     *         Radiation integrals (I1, I2, I3, I4, I5, I6)
     */
    std::tuple<double, double, double, double, double, double> radiation_integrals(const Coordinate &cood0,
                                                                                   const Envelope &evlp0,
                                                                                   const Dispersion &disp0,
                                                                                   double ds = 0.1) const override {
        (void)cood0; // unused parameter
        (void)evlp0; // unused parameter
        (void)disp0; // unused parameter
        (void)ds;    // unused parameter
        return std::make_tuple(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
};
