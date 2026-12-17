/**
 * @file nonlinearmultipole.hpp
 * @brief Definition of the base class of nonlinear multipole elements.
 * @author Hirokazu Maesaka
 * @date 2025
 */
// nonlinearmultipole.hpp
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
#include <complex>

namespace egret {
    class NonlinearMultipole;
}

/**
 * @brief Base class for nonlinear multipole elements.
 */
class egret::NonlinearMultipole : public egret::Element {
protected:
    //! Steering dipole strength in x direction
    double k0x_;
    //! Steering dipole strength in y direction
    double k0y_;

public:
    /**
     * @brief Construct a new NonlinearMultipole object.
     * @param name Name of the nonlinear multipole element
     * @param length Length of the nonlinear multipole element
     * @param kick_x Steering kick in x direction
     * @param kick_y Steering kick in y direction
     * @param dx Horizontal offset
     * @param dy Vertical offset
     * @param ds Longitudinal offset
     * @param tilt Tilt angle
     * @param info Additional info string
     */
    NonlinearMultipole(const std::string &name, const double length, const double kick_x = 0.0,
                       const double kick_y = 0.0, double dx = 0.0, double dy = 0.0, double ds = 0.0, double tilt = 0.0,
                       const std::string &info = "")
        : Element(name, length, 0.0, dx, dy, ds, tilt, info) {
        set_steering(kick_x, kick_y);
    }
    /**
     * @brief Destroy the NonlinearMultipole object.
     */
    virtual ~NonlinearMultipole() noexcept = default;

    /**
     * @brief Get the steering dipole strength in x direction.
     * @return double Steering dipole strength in x direction (1/m)
     */
    double k0x() const {
        return k0x_;
    }
    /**
     * @brief Get the steering dipole strength in y direction.
     * @return double Steering dipole strength in y direction (1/m)
     */
    double k0y() const {
        return k0y_;
    }
    /**
     * @brief Get the steering kick angle in x direction.
     * @return double Steering kick in x direction (radians)
     */
    double kick_x() const {
        return -k0x_ * length_;
    }
    /**
     * @brief Get the steering kick angle in y direction.
     * @return double Steering kick in y direction (radians)
     */
    double kick_y() const {
        return -k0y_ * length_;
    }

    /**
     * @brief Set the steering dipole strength in x direction.
     * @param k0x Steering dipole strength in x direction (1/m)
     */
    void k0x(const double k0x) {
        k0x_ = k0x;
    }
    /**
     * @brief Set the steering dipole strength in y direction.
     * @param k0y Steering dipole strength in y direction (1/m)
     */
    void k0y(const double k0y) {
        k0y_ = k0y;
    }
    /**
     * @brief Set the steering kick angle in x direction.
     * @param kick_x Steering kick in x direction (radians)
     */
    void kick_x(const double kick_x) {
        k0x_ = -kick_x / length_;
    }
    /**
     * @brief Set the steering kick angle in y direction.
     * @param kick_y Steering kick in y direction (radians)
     */
    void kick_y(const double kick_y) {
        k0y_ = -kick_y / length_;
    }

    /**
     * @brief Set the steering kick angles if provided.
     * @param kick_x Steering kick in x direction or std::nullopt to leave unchanged
     * @param kick_y Steering kick in y direction or std::nullopt to leave unchanged
     */
    void set_steering(const std::optional<double> &kick_x, const std::optional<double> &kick_y) {
        if (kick_x) {
            k0x_ = -(*kick_x) / length_;
        }
        if (kick_y) {
            k0y_ = -(*kick_y) / length_;
        }
    }

    // Calculate dipole and quadrupole field strengths at given coordinate.
    // (dpx + j dpy = - k0 - k1 (x - j y) per unit length; no delta dependence)
    virtual std::tuple<std::complex<double>, std::complex<double>> get_k(const Coordinate &cood) const {
        (void)cood; // suppress unused parameter warning
        throw std::runtime_error("get_k() not implemented for base NonlinearMultipole class");
    }

    /// @brief Result of a single integration step: the 6x6 transfer matrix (if requested) and the final vector.
    using StepResult = std::pair<std::optional<egret::Matrix6d>, egret::Vector6d>;

    /// @brief Single step by the midpoint method.
    /// @param vec0 Initial canonical vector [x, px, y, py, z, delta].
    /// @param ds Step size [m].
    /// @param tmat_flag Compute the transfer matrix if true.
    /// @return Transfer matrix (optional) and final canonical vector.
    StepResult step_by_midpoint_method(const egret::Vector6d &vec0, double ds, bool tmat_flag = true) const;

    /// @brief Single step by the 4th-order Runge-Kutta method.
    /// @param vec0 Initial canonical vector.
    /// @param ds Step size [m].
    /// @param tmat_flag Compute the transfer matrix if true.
    /// @return Transfer matrix (optional) and final canonical vector.
    StepResult step_by_rk4_method(const egret::Vector6d &vec0, double ds, bool tmat_flag = true) const;

    /// @brief Single step by the 1st-order symplectic method (kick, then drift).
    /// @param vec0 Initial canonical vector.
    /// @param ds Step size [m].
    /// @param tmat_flag Compute the transfer matrix if true.
    /// @return Transfer matrix (optional) and final canonical vector.
    StepResult step_by_symplectic1_method(const egret::Vector6d &vec0, double ds, bool tmat_flag = true) const;

    /// @brief Single step by the 2nd-order symplectic method (drift, kick, drift).
    /// @param vec0 Initial canonical vector.
    /// @param ds Step size [m].
    /// @param tmat_flag Compute the transfer matrix if true.
    /// @return Transfer matrix (optional) and final canonical vector.
    StepResult step_by_symplectic2_method(const egret::Vector6d &vec0, double ds, bool tmat_flag = true) const;

    /// @brief Single step by the 4th-order symplectic method (Yoshida composition).
    /// @param vec0 Initial canonical vector.
    /// @param ds Step size [m].
    /// @param tmat_flag Compute the transfer matrix if true.
    /// @return Transfer matrix (optional) and final canonical vector.
    StepResult step_by_symplectic4_method(const egret::Vector6d &vec0, double ds, bool tmat_flag = true) const;

    using StepFuncPtr = StepResult (NonlinearMultipole::*)(const egret::Vector6d &, double, bool) const;

    /// @brief Get the single-step integration method.
    /// @return Pointer to the member function performing one step.
    StepFuncPtr get_step_func_ptr(const IntegrationMethod method) const {
        switch (method) {
            case IntegrationMethod::MIDPOINT:
                return &NonlinearMultipole::step_by_midpoint_method;
            case IntegrationMethod::RK4:
                return &NonlinearMultipole::step_by_rk4_method;
            case IntegrationMethod::SYMPLECTIC1:
                return &NonlinearMultipole::step_by_symplectic1_method;
            case IntegrationMethod::SYMPLECTIC2:
                return &NonlinearMultipole::step_by_symplectic2_method;
            case IntegrationMethod::SYMPLECTIC4:
                return &NonlinearMultipole::step_by_symplectic4_method;
            default:
                throw std::runtime_error("Unknown integration method.");
        }
    }

    /// @brief Set the integration method and refresh the cached single-step function.
    /// @param method New integration method.
    void set_integration_method(IntegrationMethod method) override;

protected:
    //! Single-step function of the current integration method (kept in sync by set_integration_method)
    StepFuncPtr step_method_{&NonlinearMultipole::step_by_symplectic4_method};

public:
    /// @brief Transfer matrix (Jacobian of the integrated map) in the element frame.
    /// @param cood0 Initial coordinate (zero if omitted).
    /// @param ds Maximum step size [m].
    /// @return 6x6 transfer matrix.
    egret::Matrix6d canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0 = std::nullopt,
                                                     double ds = 0.1) const noexcept(false) override;

    /// @brief Transfer matrix array along the element in the element frame.
    /// @param cood0 Initial coordinate (zero if omitted).
    /// @param ds Maximum step size [m].
    /// @param endpoint Include the endpoint if true.
    /// @return Transfer matrices and positions.
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0 = std::nullopt, double ds = 0.1,
                                           bool endpoint = false) const noexcept(false) override;

    /// @brief Canonical map in the element frame.
    /// @param vec0 Initial canonical vector.
    /// @param ds Maximum step size [m].
    /// @return Final canonical vector.
    egret::Vector6d canonical2_map_vector(const egret::Vector6d &vec0, double ds = 0.1) const noexcept(false) override;

    /// @brief Result of a geometric integration step: transfer matrix, final (x, x', y, y') and additive dispersion.
    struct GeometricStep {
        std::optional<Eigen::Matrix4d> tmat;
        Eigen::Vector4d vec;
        std::optional<Eigen::Vector4d> disp;
    };

    /// @brief Strengths (k0, k1) of the geometric tracking method: get_k() scaled by 1 / (1 + delta) as in v0.3.3.
    /// @param vec Geometric vector (x, x', y, y').
    /// @param delta Relative momentum deviation.
    /// @return Dipole and quadrupole strengths.
    std::tuple<std::complex<double>, std::complex<double>> geometric_k(const Eigen::Vector4d &vec, double delta) const;

    /// @brief One integration step of the geometric tracking method with the current integration method (v0.3.3).
    /// @param vec Geometric vector (x, x', y, y') at the entrance of the step.
    /// @param delta Relative momentum deviation.
    /// @param ds Step size [m].
    /// @param tmat_flag Compute the transfer matrix if true.
    /// @param disp_flag Compute the additive dispersion if true.
    /// @return Transfer matrix, final vector and additive dispersion.
    GeometricStep geometric_step(const Eigen::Vector4d &vec, double delta, double ds, bool tmat_flag,
                                 bool disp_flag) const noexcept(false);

    /// @brief Geometric map of the nonlinear multipole, integrated step by step.
    Eigen::Vector4d geometric_map_vector(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric map array along the nonlinear multipole, 4 x N.
    Eigen::Matrix<double, 4, Eigen::Dynamic> geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                        double ds = 0.1, bool endpoint = true) const
        noexcept(false) override;

    /// @brief Geometric transfer matrix and additive dispersion (v0.3.3) of the nonlinear multipole.
    GeometricMatrix geometric_local_transfer_matrix(const egret::Vector6d &geometric, double ds = 0.1) const
        noexcept(false) override;

    /// @brief Geometric transfer matrices and additive dispersions along the nonlinear multipole.
    std::tuple<std::vector<GeometricMatrix>, Eigen::ArrayXd>
    geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, double ds = 0.1,
                                          bool endpoint = false) const noexcept(false) override;

    /// @brief Force and gradient from get_k() (sextupole, octupole, steering coil), in the element frame.
    egret::util::RigorForce rigor_field(double x, double y) const noexcept(false) override;

    /// @brief Canonical map array along the element in the element frame.
    /// @param vec0 Initial canonical vector.
    /// @param ds Maximum step size [m].
    /// @param endpoint Include the endpoint if true.
    /// @return Canonical vectors with shape (6, N).
    egret::Matrix6Xd canonical2_map_vector_array(const egret::Vector6d &vec0, double ds = 0.1,
                                                 bool endpoint = true) const noexcept(false) override;

    /**
     * @brief Clone the NonlinearMultipole object.
     * @return std::shared_ptr<Element> Shared pointer to the cloned NonlinearMultipole object
     */
    std::shared_ptr<Element> clone() const noexcept override {
        return std::make_shared<NonlinearMultipole>(*this);
    }

    /**
     * @brief Calculate radiation integrals contribution through the nonlinear multipole element.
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
