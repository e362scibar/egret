/**
 * @file quadrupole.hpp
 * @brief Quadrupole magnet class definition
 * @author Hirokazu Maesaka
 * @date 2025
 */
// quadrupole.hpp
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

#include <array>
#include <cmath>
#include <utility>

namespace egret {
    class Quadrupole;
}

class egret::Quadrupole : public egret::Element {
public:
    //! Threshold to ignore quadrupole strength
    static constexpr double IGNORE_K1_THRESHOLD = 1.0e-15;

protected:
    //! Quadrupole strength k1 (1/m^2)
    double k1_;
    //! Horizontal kick angle of the steering coil (rad)
    double kick_x_{0.0};
    //! Vertical kick angle of the steering coil (rad)
    double kick_y_{0.0};

    /**
     * @brief Whether the quadrupole gradient is negligible, so that the steering kick is a distributed dipole kick.
     * @return bool True if |k1| is below the threshold
     */
    bool is_zero_gradient() const noexcept {
        return std::abs(k1_) < IGNORE_K1_THRESHOLD;
    }

    /**
     * @brief Constant canonical force (fx, fy) in the frame rotated by the tilt that realizes the steering kick.
     *
     * The kick is produced by a transverse offset c of the magnetic center fixed at the reference momentum, so that
     * a particle entering on axis at delta = 0 leaves with the angle change +kick: f = diag(k1, -k1) R c with
     * c = -B^-1 kick, where B is the (px, py) x (x, y) block of the transfer matrix. For a negligible gradient
     * the kick is the uniform force kick / L. A zero-length quadrupole has no kick.
     * @return std::array<double, 2> Force (fx, fy) (1/m) in the rotated frame
     * @throws std::invalid_argument if the transfer block is singular and a kick is requested.
     */
    std::array<double, 2> steering_force() const noexcept(false);

    /**
     * @brief Plane strengths of the quadrupole in the frame rotated by the tilt.
     * @return std::pair<util::PlaneStrength, util::PlaneStrength> Horizontal and vertical strengths
     */
    std::pair<util::PlaneStrength, util::PlaneStrength> plane_strengths() const noexcept(false);

    /**
     * @brief Canonical vectors and Jacobians at the positions s.
     * @param vec0 Initial canonical vector in the element frame
     * @param s Positions from the entrance (m)
     * @return util::LinearMagnetMap Vectors and Jacobians
     */
    util::LinearMagnetMap magnet_map(const egret::Vector6d &vec0, const Eigen::ArrayXd &s) const noexcept(false);

    /**
     * @brief Transverse offset (x, y) of the magnetic center that realizes the steering kick in the geometric method.
     *
     * Evaluated once at delta = 0 from the geometric transfer matrix: c = -B^-1 kick, where B is the (x', y') x (x, y)
     * block. Zero for a negligible gradient, no kick, or zero length.
     * @return std::array<double, 2> Offset [m]
     * @throws std::invalid_argument if the transfer block is singular and a kick is requested.
     */
    std::array<double, 2> geometric_steering_offset() const noexcept(false);

    /**
     * @brief Distributed dipole kick over the first s meters of a quadrupole with a negligible gradient (geometric).
     * @param s Position from the entrance [m]
     * @param delta Relative momentum deviation; the kick scales as 1 / (1 + delta)
     * @return Vector (x, x', y, y') added to the drifted coordinate
     */
    Eigen::Vector4d geometric_distributed_kick(double s, double delta) const noexcept;

    /**
     * @brief Additive dispersion of a section for a vector relative to the magnetic center (geometric).
     * @param vec Vector (x, x', y, y') relative to the magnetic center
     * @param length Length of the section [m]
     * @param delta Relative momentum deviation
     */
    Eigen::Vector4d geometric_dispersion_at(const Eigen::Vector4d &vec, double length, double delta) const
        noexcept(false);

    /// @brief Vector (x, x', y, y') relative to the magnetic center (the steering offset removed).
    static Eigen::Vector4d relative_to_center(const egret::Vector6d &geometric,
                                              const std::array<double, 2> &steer) noexcept;

public:
    /**
     * @brief Construct a new Quadrupole object
     * @param name Object name
     * @param length Quadrupole length
     * @param k1 Quadrupole strength k1 (1/m^2)
     * @param dx Horizontal offset
     * @param dy Vertical offset
     * @param ds Longitudinal offset
     * @param tilt Rotation angle (radians)
     * @param info Additional information string
     * @param kick_x Horizontal kick angle of the steering coil (radians)
     * @param kick_y Vertical kick angle of the steering coil (radians)
     */
    Quadrupole(const std::string &name, const double length, const double k1, const double dx = 0.0,
               const double dy = 0.0, const double ds = 0.0, const double tilt = 0.0, const std::string &info = "",
               const double kick_x = 0.0, const double kick_y = 0.0)
        : Element(name, length, 0.0, dx, dy, ds, tilt, info), k1_(k1), kick_x_(kick_x), kick_y_(kick_y) {
    }
    /**
     * @brief Destroy the Quadrupole object
     */
    virtual ~Quadrupole() noexcept = default;

    /**
     * @brief Get the quadrupole strength k1.
     * @return double Quadrupole strength k1 (1/m^2)
     */
    double k1() const {
        return k1_;
    }

    /**
     * @brief Set the quadrupole strength k1.
     * @param k1 Quadrupole strength k1 (1/m^2)
     */
    void k1(const double k1) {
        k1_ = k1;
    }

    /**
     * @brief Get the horizontal kick angle of the steering coil.
     * @return double Kick angle (radians)
     */
    double kick_x() const {
        return kick_x_;
    }
    /**
     * @brief Set the horizontal kick angle of the steering coil.
     * @param kick_x Kick angle (radians)
     */
    void kick_x(const double kick_x) {
        kick_x_ = kick_x;
    }
    /**
     * @brief Get the vertical kick angle of the steering coil.
     * @return double Kick angle (radians)
     */
    double kick_y() const {
        return kick_y_;
    }
    /**
     * @brief Set the vertical kick angle of the steering coil.
     * @param kick_y Kick angle (radians)
     */
    void kick_y(const double kick_y) {
        kick_y_ = kick_y;
    }
    /**
     * @brief Get the horizontal steering strength k0x = -kick_x / length.
     * @return double Steering strength (1/m)
     */
    double k0x() const {
        return -kick_x_ / length_;
    }
    /**
     * @brief Set the horizontal steering strength; sets kick_x = -k0x * length.
     * @param k0x Steering strength (1/m)
     */
    void k0x(const double k0x) {
        kick_x_ = -k0x * length_;
    }
    /**
     * @brief Get the vertical steering strength k0y = -kick_y / length.
     * @return double Steering strength (1/m)
     */
    double k0y() const {
        return -kick_y_ / length_;
    }
    /**
     * @brief Set the vertical steering strength; sets kick_y = -k0y * length.
     * @param k0y Steering strength (1/m)
     */
    void k0y(const double k0y) {
        kick_y_ = -k0y * length_;
    }

    /**
     * @brief Set the steering coil kick angles. A kick that is std::nullopt is left unchanged.
     * @param kick_x Horizontal kick angle (radians), or std::nullopt
     * @param kick_y Vertical kick angle (radians), or std::nullopt
     */
    void set_steering(std::optional<double> kick_x, std::optional<double> kick_y) noexcept;

    /**
     * @brief Rotation matrix of the quadrupole acting on (x, y) and (px, py).
     * @return egret::Matrix6d 6x6 rotation matrix
     */
    egret::Matrix6d rotation_matrix() const noexcept {
        return util::rotation6(tilt_);
    }

    /**
     * @brief Transfer matrix (Jacobian of the map at cood0) of the quadrupole.
     * @param cood0 Initial coordinate in the element frame (zero coordinate if omitted)
     * @param ds Maximum step size (not used)
     * @return egret::Matrix6d 6x6 transfer matrix
     */
    egret::Matrix6d canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0, double ds = 0.1) const
        noexcept(false) override;

    /**
     * @brief Transfer matrices along the quadrupole.
     * @param cood0 Initial coordinate in the element frame (zero coordinate if omitted)
     * @param ds Maximum step size (m)
     * @param endpoint If true, include the endpoint
     * @return Matrices and the positions s (m)
     */
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0, double ds = 0.1,
                                           bool endpoint = false) const noexcept(false) override;

    /**
     * @brief Canonical map of the quadrupole.
     * @param vec0 Initial canonical vector
     * @param ds Maximum step size (not used)
     * @return egret::Vector6d Canonical vector at the end of the quadrupole
     */
    egret::Vector6d canonical2_map_vector(const egret::Vector6d &vec0, double ds = 0.1) const noexcept(false) override;

    /// @brief Geometric map of the quadrupole: the v0.3.3 map at k1 / (1 + delta) about the shifted magnetic center.
    Eigen::Vector4d geometric_map_vector(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric map array along the quadrupole, 4 x N.
    Eigen::Matrix<double, 4, Eigen::Dynamic> geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                        double ds = 0.1, bool endpoint = true) const
        noexcept(false) override;

    /// @brief Geometric transfer matrix and additive dispersion (v0.3.3) of the quadrupole.
    GeometricMatrix geometric_local_transfer_matrix(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric transfer matrices and additive dispersions along the quadrupole.
    std::tuple<std::vector<GeometricMatrix>, Eigen::ArrayXd>
    geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, double ds = 0.1,
                                          bool endpoint = false) const noexcept(false) override;

    /// @brief Quadrupole force with the constant steering force, in the element frame.
    egret::util::RigorForce rigor_field(double x, double y) const noexcept(false) override;

    /// @brief Under canonical_fixed_delta the quadrupole has a closed-form map.
    bool rigor_exact_body() const noexcept override {
        return fixed_delta();
    }

    /// @brief The fixed-delta closed form applies at every position of the array APIs.
    bool rigor_fixed_delta_closed_form() const noexcept override {
        return fixed_delta();
    }

    /// @brief Closed-form fixed-delta map over the given length (see util::fixed_delta_map).
    RigorStep rigor_exact_map(const egret::Vector6d &vec, double length, double beta0_sq, bool want_jacobian) const
        noexcept(false) override;

    /**
     * @brief Canonical map array along the quadrupole.
     * @param vec0 Initial canonical vector
     * @param ds Maximum step size (m)
     * @param endpoint If true, include the endpoint
     * @return egret::Matrix6Xd Canonical vectors, shape (6, N)
     */
    egret::Matrix6Xd canonical2_map_vector_array(const egret::Vector6d &vec0, double ds = 0.1,
                                                 bool endpoint = true) const noexcept(false) override;

    /// @brief Partial element starting at s; the total kick is scaled by the remaining length fraction.
    /// @param s Longitudinal start position [m].
    /// @return Partial element.
    std::shared_ptr<Element> partial_element_from_s(double s) const noexcept(false) override;

    // Polymorphic clone
    std::shared_ptr<Element> clone() const override {
        return std::make_shared<Quadrupole>(*this);
    }

    /**
     * @brief Calculate radiation integrals contribution through the quadrupole element.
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
