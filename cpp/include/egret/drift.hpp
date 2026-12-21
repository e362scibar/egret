/**
 * @file drift.hpp
 * @brief Drift element class definition
 * @author Hirokazu Maesaka
 * @date 2025
 */
// drift.hpp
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

namespace egret {
    class Drift;
}
class egret::Drift : public egret::Element {
public:
    /**
     * @brief Construct a new Drift object
     * @param name Object name
     * @param length Length of the drift space
     */
    Drift(const std::string &name, const double length, const double dx = 0.0, const double dy = 0.0,
          const double ds = 0.0, const double tilt = 0.0, const std::string &info = "")
        : Element(name, length, 0.0, dx, dy, ds, tilt, info) {
    }
    /**
     * @brief Destroy the Drift object
     */
    virtual ~Drift() noexcept = default;

    /**
     * @brief Transfer matrix (Jacobian of the drift map) for a drift of a given length.
     * @param length Length of the drift space [m]
     * @param vec0 Initial canonical vector (zero if omitted)
     * @return 6 x 6 transfer matrix
     */
    static egret::Matrix6d transfer_matrix(double length,
                                           const egret::Vector6d &vec0 = egret::Vector6d::Zero()) noexcept(false);

    /**
     * @brief Array of transfer matrices along a drift of a given length.
     * @param length Length of the drift space [m]
     * @param ds Maximum step size [m]
     * @param endpoint Include endpoint
     * @param vec0 Initial canonical vector (zero if omitted)
     * @return Array of 6 x 6 transfer matrices and the s array
     */
    static std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    transfer_matrix_array(double length, double ds = 0.1, bool endpoint = false,
                          const egret::Vector6d &vec0 = egret::Vector6d::Zero()) noexcept(false);

    // The static overloads below would otherwise hide the instance transfer_matrix() of Element
    using Element::transfer_matrix;
    using Element::transfer_matrix_array;

    /**
     * @brief Get the transfer matrix (Jacobian) for this drift element in its own frame.
     * @param cood0 Initial coordinate (zero if omitted)
     * @param ds Step size (not used here)
     * @return 6 x 6 transfer matrix
     */
    egret::Matrix6d canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0 = std::nullopt,
                                                     double ds = 0.1) const noexcept(false) override {
        (void)ds; // unused parameter
        return transfer_matrix(length_, cood0 ? cood0->vector() : egret::Vector6d::Zero().eval());
    }

    /**
     * @brief Get an array of transfer matrices for this drift element.
     * @param cood0 Initial coordinate (zero if omitted)
     * @param ds Step size
     * @param endpoint Include endpoint
     * @return Array of 6 x 6 transfer matrices and the s array
     */
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0 = std::nullopt, const double ds = 0.1,
                                           const bool endpoint = false) const noexcept(false) override {
        return transfer_matrix_array(length_, ds, endpoint, cood0 ? cood0->vector() : egret::Vector6d::Zero().eval());
    }

    /**
     * @brief Canonical map of the drift.
     * @param vec0 Initial canonical vector
     * @param ds Step size (not used here)
     * @return Canonical vector at the end of the drift
     */
    egret::Vector6d canonical2_map_vector(const egret::Vector6d &vec0, double ds = 0.1) const noexcept(false) override;

    /**
     * @brief Canonical map array along the drift.
     * @param vec0 Initial canonical vector
     * @param ds Maximum step size
     * @param endpoint Include endpoint
     * @return 6 x N canonical vectors
     */
    egret::Matrix6Xd canonical2_map_vector_array(const egret::Vector6d &vec0, double ds = 0.1,
                                                 bool endpoint = false) const noexcept(false) override;

    /// @brief Geometric map of the drift: x += L x', y += L y'.
    Eigen::Vector4d geometric_map_vector(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric map array along the drift, 4 x N.
    Eigen::Matrix<double, 4, Eigen::Dynamic> geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                        double ds = 0.1, bool endpoint = false) const
        noexcept(false) override;

    /// @brief Geometric transfer matrix of the drift (no additive dispersion).
    GeometricMatrix geometric_local_transfer_matrix(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric transfer matrices along the drift.
    std::tuple<std::vector<GeometricMatrix>, Eigen::ArrayXd>
    geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, double ds = 0.1,
                                          bool endpoint = false) const noexcept(false) override;

    /// @brief A drift is the exact force-free body, so the canonical_rigor map needs no stepping.
    bool rigor_exact_body() const noexcept override {
        return true;
    }

    /// @brief A drift keeps the exact drift under canonical_fixed_delta.
    bool rigor_fixed_delta_drift() const noexcept override {
        return false;
    }

    /**
     * @brief Clone the Drift object.
     * @return std::shared_ptr<Element> Shared pointer to the cloned Drift object
     */
    std::shared_ptr<Element> clone() const noexcept override {
        return std::make_shared<Drift>(*this);
    }

    /**
     * @brief Calculate radiation integrals contribution through the drift element.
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
