/**
 * @file element.hpp
 * @brief Base class for an accelerator element in the Egret framework.
 * @author Hirokazu Maesaka
 * @date 2025
 */
// element.hpp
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

#include <array>
#include <memory>
#include <tuple>
#include <optional>
#include "egret/object.hpp"
#include "egret/coordinate.hpp"
#include "egret/coordinatearray.hpp"
#include "egret/envelope.hpp"
#include "egret/envelopearray.hpp"
#include "egret/dispersion.hpp"
#include "egret/dispersionarray.hpp"
#include "egret/geometric_util.hpp"
#include "egret/rigor_util.hpp"
#include "egret/state.hpp"

namespace egret {
    class Element;
}

/**
 * @brief Base class for an accelerator element in the Egret framework.
 */
class egret::Element : public egret::Object {
public:
    //! Integration methods
    enum IntegrationMethod { MIDPOINT = 0, RK4 = 1, SYMPLECTIC1 = 2, SYMPLECTIC2 = 3, SYMPLECTIC4 = 4 };

    //! Tracking methods: strict second-order Hamiltonian, exact (rigorous) Hamiltonian, the geometric maps of v0.3.3,
    //! or the Hamiltonian expanded only in the transverse variables at a fixed momentum deviation
    enum class TrackingMethod { CANONICAL2 = 0, CANONICAL_RIGOR = 1, GEOMETRIC = 2, CANONICAL_FIXED_DELTA = 3 };

    //! Electron rest energy in eV
    static constexpr double ELECTRON_REST_ENERGY_EV = 510998.95;

protected:
    //! Length of the element
    double length_;
    //! Bending angle of the element
    double angle_;
    //! Transverse and longitudinal offsets and tilt
    double dx_, dy_, ds_, tilt_;
    //! Additional info string
    std::string info_;
    //! Integration method used by the tracking functions (set recursively for composite elements)
    IntegrationMethod integration_method_{IntegrationMethod::SYMPLECTIC4};
    //! Tracking method (set recursively for composite elements)
    TrackingMethod tracking_method_{TrackingMethod::CANONICAL_FIXED_DELTA};
    //! Beam energy in eV (set recursively for composite elements); unset means beta0 = 1
    std::optional<double> beam_energy_{std::nullopt};
    //! Vector of child elements (for composite elements)
    std::optional<std::vector<std::shared_ptr<Element>>> elements_{std::nullopt};
    //! indices
    std::vector<size_t> indices_;

    /**
     * @brief Propagate coordinate, envelope, and dispersion through a leaf element (no alignment offsets).
     * @param cood Coordinate, updated in place.
     * @param evlp Envelope (optional), updated in place.
     * @param disp Dispersion (optional), updated in place.
     * @param ds Maximum step size [m]
     */
    void propagate_leaf(Coordinate &cood, std::optional<Envelope> &evlp, std::optional<Dispersion> &disp,
                        double ds) const noexcept(false);

    /**
     * @brief Propagate arrays through a leaf element (no alignment offsets).
     * @param cood Initial coordinate
     * @param evlp Initial envelope (optional)
     * @param disp Initial dispersion (optional)
     * @param ds Maximum step size [m]
     * @param endpoint Whether to include the endpoint
     * @return Coordinate, envelope, and dispersion arrays.
     */
    std::tuple<std::optional<CoordinateArray>, std::optional<EnvelopeArray>, std::optional<DispersionArray>>
    propagate_leaf_array(const Coordinate &cood, const std::optional<Envelope> &evlp,
                         const std::optional<Dispersion> &disp, double ds, bool endpoint) const noexcept(false);

    /**
     * @brief Transfer matrix of a leaf element in its own frame (no alignment offsets).
     *
     * Leaf classes override this hook. The public transfer_matrix() maps the parent-frame coordinate into the element
     * frame, calls this hook, and adds the longitudinal offset drifts.
     * @param cood_local Initial coordinate in the element frame (zero if omitted)
     * @param ds Maximum step size [m]
     * @return 6 x 6 transfer matrix
     */
    virtual egret::Matrix6d local_transfer_matrix(const std::optional<Coordinate> &cood_local, double ds) const
        noexcept(false);

    /**
     * @brief Transfer matrices along a leaf element in its own frame (no alignment offsets).
     * @param cood_local Initial coordinate in the element frame (zero if omitted)
     * @param ds Maximum step size [m]
     * @param endpoint Whether to include the endpoint
     * @return Transfer matrices and positions
     */
    virtual std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, double ds, bool endpoint) const
        noexcept(false);

    /**
     * @brief Map a parent-frame coordinate into the element frame (longitudinal drift, then transverse offsets).
     * @param cood0 Parent-frame coordinate (zero coordinate if omitted)
     * @return Element-frame coordinate
     */
    Coordinate to_element_frame(const std::optional<Coordinate> &cood0) const noexcept;

    /**
     * @brief Convert an element-frame transfer matrix into the parent-frame one: D(-ds_) M D(ds_).
     *
     * The canonical drift Jacobian is constant; the geometric one depends on (px, py, delta), so the geometric
     * conversion evaluates D(ds_) at the parent-frame entrance and D(-ds_) at the element-frame exit.
     * @param M Transfer matrix in the element frame
     * @param vec_parent_in Canonical vector at the entrance in the parent frame (used by the geometric method only)
     * @param vec_local_out Canonical vector at the exit in the element frame (used by the geometric method only)
     * @return Transfer matrix between the parent-frame coordinates
     */
    egret::Matrix6d to_parent_frame(const egret::Matrix6d &M, const egret::Vector6d &vec_parent_in,
                                    const egret::Vector6d &vec_local_out) const noexcept;

    /// @brief Whether the tracking method is canonical_fixed_delta.
    bool fixed_delta() const noexcept {
        return tracking_method_ == TrackingMethod::CANONICAL_FIXED_DELTA;
    }

    /// @brief Whether the tracking runs through the rigor machinery (canonical_rigor or canonical_fixed_delta).
    bool uses_rigor_machinery() const noexcept {
        return tracking_method_ == TrackingMethod::CANONICAL_RIGOR || fixed_delta();
    }

    /// @brief Whether the longitudinal offset ds is applied as the geometric drift x += L px / (1 + delta).
    bool offset_drift_geometric() const noexcept {
        return tracking_method_ == TrackingMethod::GEOMETRIC;
    }

    /// @brief Canonical map of a leaf element for the canonical2 tracking method. Leaf classes override it.
    virtual egret::Vector6d canonical2_map_vector(const egret::Vector6d &vec0, double ds) const noexcept(false);

    /// @brief Canonical map array of a leaf element for the canonical2 tracking method. Leaf classes override it.
    virtual egret::Matrix6Xd canonical2_map_vector_array(const egret::Vector6d &vec0, double ds, bool endpoint) const
        noexcept(false);

    /// @brief Element-frame transfer matrix of a leaf for the canonical2 tracking method. Leaf classes override it.
    virtual egret::Matrix6d canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood_local,
                                                             double ds) const noexcept(false);

    /// @brief Element-frame transfer matrices of a leaf for the canonical2 tracking method. Leaf classes override it.
    virtual std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, double ds, bool endpoint) const
        noexcept(false);

    /// @brief Transfer matrix and additive dispersion of a leaf for the geometric tracking method (v0.3.3).
    struct GeometricMatrix {
        /// 4 x 4 transfer matrix of (x, x', y, y') at fixed delta
        Eigen::Matrix4d tmat{Eigen::Matrix4d::Identity()};
        /// Additive dispersion (derivative of the transverse map with respect to delta)
        Eigen::Vector4d disp{Eigen::Vector4d::Zero()};
    };

    /// @brief Geometric map of a leaf element: (x, x', y, y') after the element. Leaf classes override it.
    /// @param geometric Geometric state (x, x', y, y', z, delta) in the element frame
    /// @param ds Maximum step size [m]
    virtual Eigen::Vector4d geometric_map_vector(const egret::Vector6d &geometric, double ds) const noexcept(false);

    /// @brief Geometric map array of a leaf element, 4 x N. Leaf classes override it.
    virtual Eigen::Matrix<double, 4, Eigen::Dynamic> geometric_map_vector_array(const egret::Vector6d &geometric,
                                                                                double ds, bool endpoint) const
        noexcept(false);

    /// @brief Geometric transfer matrix and additive dispersion of a leaf element. Leaf classes override it.
    virtual GeometricMatrix geometric_local_transfer_matrix(const egret::Vector6d &geometric, double ds) const
        noexcept(false);

    /// @brief Geometric transfer matrices and additive dispersions along a leaf element. Leaf classes override it.
    virtual std::tuple<std::vector<GeometricMatrix>, Eigen::ArrayXd>
    geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, double ds, bool endpoint) const
        noexcept(false);

    /// @brief Canonical map of a leaf for the geometric tracking method (converts to geometric variables and back).
    egret::Vector6d geometric_canonical_map_vector(const egret::Vector6d &vec0, double ds) const noexcept(false);

    /// @brief Canonical map array of a leaf for the geometric tracking method.
    egret::Matrix6Xd geometric_canonical_map_vector_array(const egret::Vector6d &vec0, double ds, bool endpoint) const
        noexcept(false);

    /// @brief Element-frame canonical Jacobian of a leaf for the geometric tracking method.
    egret::Matrix6d geometric_canonical_local_transfer_matrix(const std::optional<Coordinate> &cood_local,
                                                              double ds) const noexcept(false);

    /// @brief Element-frame canonical Jacobians along a leaf for the geometric tracking method.
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    geometric_canonical_local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, double ds,
                                                    bool endpoint) const noexcept(false);

    /// @brief Result of one integration step of the canonical_rigor tracking method.
    struct RigorStep {
        /// Canonical vector after the step
        egret::Vector6d vec{egret::Vector6d::Zero()};
        /// Step Jacobian (identity if it was not requested)
        egret::Matrix6d tmat{egret::Matrix6d::Identity()};
    };

    /// @brief Curvature h [1/m] of the reference path in the element (0 except for a bend).
    virtual double rigor_curvature() const noexcept {
        return 0.0;
    }

    /// @brief Transverse force F = -grad V per unit length (and its gradient) at (x, y), in the element frame.
    /// @param x Horizontal position [m]
    /// @param y Vertical position [m]
    /// @return Force and gradient; zero in the base class.
    virtual util::RigorForce rigor_field(double x, double y) const noexcept(false);

    /// @brief Whether the element-level canonical_rigor map has a closed form (force-free body, or constant force).
    /// @return True if one rigor_exact_map() call replaces the step loop of map_vector() and transfer_matrix(); the step
    ///         size and the integration method then have no effect on them. Trajectories inside the element
    ///         (the array APIs) still follow the step size.
    virtual bool rigor_exact_body() const noexcept {
        return false;
    }

    /// @brief Whether the straight body of a stepped element is the fixed-delta drift x += L px / P.
    /// @return True under canonical_fixed_delta; Drift, Steering and Dipole override it to keep the exact drift.
    virtual bool rigor_fixed_delta_drift() const noexcept {
        return fixed_delta();
    }

    /// @brief Whether the element uses the fixed-delta closed form (so its array APIs evaluate it at every position).
    virtual bool rigor_fixed_delta_closed_form() const noexcept {
        return false;
    }

    /// @brief Whether the canonical_rigor tracking method is implemented for this leaf class.
    virtual bool rigor_supported() const noexcept {
        return true;
    }

    /// @brief Whether a zero-length element still applies its field as a single thin kick.
    virtual bool rigor_acts_on_zero_length() const noexcept {
        return false;
    }

    /// @brief Single thin kick (weight 1) of the transverse force, used by zero-length elements.
    RigorStep rigor_thin_kick(const egret::Vector6d &vec, bool want_jacobian) const noexcept(false);

    /// @brief Closed-form map of the whole element, used when rigor_exact_body() is true.
    /// @param vec Canonical vector at the entrance
    /// @param beta0_sq Square of the reference velocity
    /// @param want_jacobian Compute the Jacobian if true
    /// @param length Length of the part of the element covered by the map [m] (the element length for a full pass)
    /// @return Final vector and Jacobian. The base class returns rigor_body() over the given length.
    virtual RigorStep rigor_exact_map(const egret::Vector6d &vec, double length, double beta0_sq,
                                      bool want_jacobian) const noexcept(false);

    /// @brief Exact force-free body (drift, or bend body for h != 0) of the canonical_rigor tracking.
    /// @param vec Canonical vector at the start of the body
    /// @param length Body length [m]
    /// @param beta0_sq Square of the reference velocity
    /// @param want_jacobian Compute the Jacobian if true
    /// @return Final vector and Jacobian
    RigorStep rigor_body(const egret::Vector6d &vec, double length, double beta0_sq, bool want_jacobian) const
        noexcept(false);

    /// @brief One step of the canonical_rigor tracking with the integration method of this element.
    /// @param vec Canonical vector at the start of the step
    /// @param ds Step length [m]
    /// @param beta0_sq Square of the reference velocity
    /// @param want_jacobian Compute the step Jacobian if true
    /// @return Final vector and Jacobian
    RigorStep rigor_step(const egret::Vector6d &vec, double ds, double beta0_sq, bool want_jacobian) const
        noexcept(false);

    /// @brief Canonical map of a leaf for the canonical_rigor tracking method.
    egret::Vector6d rigor_map_vector(const egret::Vector6d &vec0, double ds) const noexcept(false);

    /// @brief Canonical map array of a leaf for the canonical_rigor tracking method.
    egret::Matrix6Xd rigor_map_vector_array(const egret::Vector6d &vec0, double ds, bool endpoint) const
        noexcept(false);

    /// @brief Element-frame transfer matrix of a leaf for the canonical_rigor tracking method.
    egret::Matrix6d rigor_local_transfer_matrix(const std::optional<Coordinate> &cood_local, double ds) const
        noexcept(false);

    /// @brief Element-frame transfer matrices of a leaf for the canonical_rigor tracking method.
    std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    rigor_local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, double ds, bool endpoint) const
        noexcept(false);

public:
    /// @brief Integration method used by the tracking and transfer-matrix functions of this element.
    /// @return Integration method. For a composite element, the value last given to set_integration_method().
    IntegrationMethod integration_method() const noexcept {
        return integration_method_;
    }

    /// @brief Set the integration method of this element and, for a composite element, of all its descendants.
    /// @param method New integration method
    /// @note Quantities cached by a Ring (closed orbit, optics) are not recomputed; call Ring::update() again.
    virtual void set_integration_method(IntegrationMethod method);

    /// @brief Tracking method of this element.
    /// @return Tracking method. For a composite element, the value last given to set_tracking_method().
    TrackingMethod tracking_method() const noexcept {
        return tracking_method_;
    }

    /// @brief Set the tracking method of this element and, for a composite element, of all its descendants.
    /// @param method New tracking method
    /// @note Quantities cached by a Ring (closed orbit, optics) are not recomputed; call Ring::update() again.
    virtual void set_tracking_method(TrackingMethod method);

    /// @brief Beam energy used to derive beta0 for the rigorous tracking method.
    /// @return Beam energy [eV], or std::nullopt if unset (beta0 = 1).
    std::optional<double> beam_energy() const noexcept {
        return beam_energy_;
    }

    /// @brief Set the beam energy of this element and, for a composite element, of all its descendants.
    /// @param energy Beam energy [eV], or std::nullopt for beta0 = 1
    /// @note Quantities cached by a Ring (closed orbit, optics) are not recomputed; call Ring::update() again.
    virtual void set_beam_energy(std::optional<double> energy);

    /// @brief Velocity of the reference particle in units of c, derived from the beam energy.
    /// @return beta0 = sqrt(1 - 1 / gamma0^2); 1 if the beam energy is unset.
    /// @throws std::invalid_argument if the beam energy is not larger than the electron rest energy.
    double beta0() const noexcept(false);

    /// @brief Phase-slip coefficient 1 - beta0^2 = 1 / gamma0^2 (z' = (1 - beta0^2) delta per unit length).
    /// @return (m_e / E)^2; 0 if the beam energy is unset.
    /// @throws std::invalid_argument if the beam energy is not larger than the electron rest energy.
    double phase_slip() const noexcept(false);

    /**
     * @brief Construct a new Element object
     * @param name Object name
     * @param length Length of the element
     * @param angle Bending angle of the element
     * @param dx Transverse offset in x
     * @param dy Transverse offset in y
     * @param ds Longitudinal offset
     * @param tilt Tilt angle
     * @param info Additional info string
     */
    Element(const std::string &name, const double length, const double angle = 0.0, const double dx = 0.0,
            const double dy = 0.0, const double ds = 0.0, const double tilt = 0.0, const std::string &info = "")
        : Object(name), length_(length), angle_(angle), dx_(dx), dy_(dy), ds_(ds), tilt_(tilt), info_(info) {
    }
    /**
     * @brief Virtual destructor
     */
    virtual ~Element() noexcept = default;

    /**
     * @brief Get the length of the element.
     * @return double Length of the element
     */
    double length() const {
        return length_;
    }
    /**
     * @brief Get the bending angle of the element.
     * @return double Bending angle of the element
     */
    double angle() const {
        return angle_;
    }
    /**
     * @brief Get the transverse offset in x.
     * @return double Transverse offset in x
     */
    double dx() const {
        return dx_;
    }
    /**
     * @brief Get the transverse offset in y.
     * @return double Transverse offset in y
     */
    double dy() const {
        return dy_;
    }
    /**
     * @brief Get the longitudinal offset.
     * @return double Longitudinal offset
     */
    double ds() const {
        return ds_;
    }
    /**
     * @brief Get the tilt angle.
     * @return double Tilt angle
     */
    double tilt() const {
        return tilt_;
    }
    /**
     * @brief Get the additional info string.
     * @return const std::string& Additional info string
     */
    const std::string &info() const {
        return info_;
    }
    /**
     * @brief Get the vector of child elements.
     * @return const std::optional<std::vector<std::shared_ptr<Element>>>& Vector of child elements
     */
    const std::optional<std::vector<std::shared_ptr<Element>>> &elements() const {
        return elements_;
    }

    /**
     * @brief Set the length of the element.
     * @param length Length of the element
     */
    void length(const double length) {
        length_ = length;
    }
    /**
     * @brief Set the bending angle of the element.
     * @param angle Bending angle of the element
     */
    void angle(const double angle) {
        angle_ = angle;
    }
    /**
     * @brief Set the transverse offset in x.
     * @param dx Transverse offset in x
     */
    void dx(const double dx) {
        dx_ = dx;
    }
    /**
     * @brief Set the transverse offset in y.
     * @param dy Transverse offset in y
     */
    void dy(const double dy) {
        dy_ = dy;
    }
    /**
     * @brief Set the longitudinal offset.
     * @param ds Longitudinal offset
     */
    void ds(const double ds) {
        ds_ = ds;
    }
    /**
     * @brief Set the tilt angle.
     * @param tilt Tilt angle
     */
    void tilt(const double tilt) {
        tilt_ = tilt;
    }
    /**
     * @brief Set the additional info string.
     * @param info Additional info string
     */
    void info(const std::string &info) {
        info_ = info;
    }

    // Get s array based on length and step size.
    static Eigen::ArrayXd s_array(double length, double ds = 0.1, bool endpoint = false) noexcept(false);

    // Get s array for the element based on length and step size.
    Eigen::ArrayXd s_array(const double ds = 0.1, const bool endpoint = false) const noexcept(false) {
        return s_array(length_, ds, endpoint);
    }

    /**
     * @brief Canonical map of a leaf element in the element frame (no alignment offsets).
     *        The transfer matrix at vec0 is the Jacobian of this map.
     * @param vec0 Initial canonical vector (x, px, y, py, z, delta)
     * @param ds Maximum step size [m]
     * @return Canonical vector at the end of the element.
     */
    virtual egret::Vector6d map_vector(const egret::Vector6d &vec0, double ds = 0.1) const noexcept(false);

    /**
     * @brief Canonical map array along a leaf element in the element frame (no alignment offsets).
     * @param vec0 Initial canonical vector (x, px, y, py, z, delta)
     * @param ds Maximum step size [m]
     * @param endpoint Whether to include the endpoint
     * @return 6 x N canonical vectors on the grid of s_array(ds, endpoint).
     */
    virtual egret::Matrix6Xd map_vector_array(const egret::Vector6d &vec0, double ds = 0.1, bool endpoint = false) const
        noexcept(false);

    // Get the transfer matrix of the element
    virtual egret::Matrix6d transfer_matrix(const std::optional<Coordinate> &cood0 = std::nullopt,
                                            double ds = 0.1) const noexcept(false);

    // Get an array of transfer matrices through the element
    virtual std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
    transfer_matrix_array(const std::optional<Coordinate> &cood0 = std::nullopt, const double ds = 0.1,
                          const bool endpoint = false) const noexcept(false);

    // Get the additive dispersion vector of the element.
    virtual egret::Vector6d dispersion(const std::optional<Coordinate> &cood0 = std::nullopt, double ds = 0.1) const
        noexcept(false);

    // Get an array of additive dispersion vectors for the element.
    virtual std::tuple<egret::Matrix6Xd, Eigen::ArrayXd>
    dispersion_array(const std::optional<Coordinate> &cood0 = std::nullopt, const double ds = 0.1,
                     const bool endpoint = false) const noexcept(false);

    // Transfer a single coordinate through the element
    virtual std::tuple<Coordinate, std::optional<Envelope>, std::optional<Dispersion>>
    transfer(const Coordinate &cood0, const std::optional<Envelope> &evlp0 = std::nullopt,
             const std::optional<Dispersion> &disp0 = std::nullopt, double ds = 0.1) const noexcept(false);

    // Get a partial element starting from the specified longitudinal position
    virtual std::shared_ptr<Element> partial_element_from_s(double s) const noexcept(false);

    // Transfer coordinate, envelope, and dispersion from a given longitudinal position
    virtual std::tuple<Coordinate, std::optional<Envelope>, std::optional<Dispersion>>
    transfer_from_s(double s, const Coordinate &cood0, const std::optional<Envelope> &evlp0 = std::nullopt,
                    const std::optional<Dispersion> &disp0 = std::nullopt, double ds = 0.1) const noexcept(false);

    // Transfer coordinate array, envelope array, and dispersion array from a given longitudinal position
    virtual std::tuple<CoordinateArray, std::optional<EnvelopeArray>, std::optional<DispersionArray>>
    transfer_array_from_s(double s, const Coordinate &cood0, const std::optional<Envelope> &evlp0 = std::nullopt,
                          const std::optional<Dispersion> &disp0 = std::nullopt, double ds = 0.1,
                          bool endpoint = true) const noexcept(false);

    // Transfer coordinate array through the element
    virtual std::tuple<CoordinateArray, std::optional<EnvelopeArray>, std::optional<DispersionArray>>
    transfer_array(const Coordinate &cood0, const std::optional<Envelope> &evlp0 = std::nullopt,
                   const std::optional<Dispersion> &disp0 = std::nullopt, double ds = 0.1, bool endpoint = false) const
        noexcept(false);

    // Calculate radiation integrals through the element
    virtual std::tuple<double, double, double, double, double, double>
    radiation_integrals(const Coordinate &cood0, const Envelope &evlp0, const Dispersion &disp0, double ds = 0.1) const
        noexcept(false);

    // Simpson's rule integration
    static double simpson_integration(const Eigen::ArrayXd &y_array, double dx) noexcept(false);

    // Get element and local s from global s
    virtual std::tuple<const Element &, double> get_element_from_s(double s) const noexcept(false);

    // Get transfer matrix from s to the end of the element
    virtual egret::Matrix6d transfer_matrix_from_s(double s, const Coordinate &cood0, double ds = 0.1) const
        noexcept(false);

    // Get element at given indices if elements_ is set
    std::shared_ptr<Element> get_element(const std::vector<size_t> &indices) noexcept(false);

    // Set element at given indices if elements_ is set
    void set_element(const std::vector<size_t> &indices, std::shared_ptr<Element> &element) noexcept(false);

    // Get longitudinal position at given indices if elements_ is set
    double get_s(const std::vector<size_t> &indices) const noexcept(false);

    // Find indices of elements with given names if elements_ is set
    std::vector<std::vector<size_t>> find_index(const std::vector<std::string> &names) const noexcept(false);

    // Set indices for all child elements
    void set_indices(const std::vector<size_t> &indices = {}) noexcept;

    /**
     * @brief Get the indices of this element.
     * @return const std::vector<size_t>& Indices of this element.
     */
    const std::vector<size_t> &get_indices() const noexcept {
        return indices_;
    }

    /**
     * @brief Clone the Element object.
     * @return std::shared_ptr<Element> Shared pointer to the cloned Element object (of derived type)
     * @throws std::runtime_error if called on the base class.
     */
    virtual std::shared_ptr<Element> clone() const noexcept(false) {
        //return std::make_shared<Element>(*this);
        throw std::runtime_error("Do not call Element::clone() in the base class.");
    }
};
