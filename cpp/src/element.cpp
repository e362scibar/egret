/**
 * @file element.cpp
 * @brief Implementation of the Element class methods.
 * @author Hirokazu Maesaka
 * @date 2025
 */
// element.cpp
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

#include "egret/element.hpp"
#include "egret/drift_util.hpp"
#include <vector>
#include <cmath>
#include <ranges>

namespace eu = egret::util;

/**
 * @brief Generate an array of s values based on length and step size.
 * @param length Length of the element
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return Eigen::ArrayXd Array of s values
 */
Eigen::ArrayXd egret::Element::s_array(const double length, const double ds, const bool endpoint) noexcept(false) {
    const double abs_len = std::abs(length);
    const double abs_ds = std::abs(ds);
    if ((abs_len > abs_ds) || (endpoint && (abs_len > 0.0))) {
        const size_t n = static_cast<size_t>(std::ceil(abs_len / abs_ds));
        if (endpoint) {
            return Eigen::ArrayXd::LinSpaced(n + 1, 0.0, length);
        } else {
            const double ds2 = length / static_cast<double>(n);
            return Eigen::ArrayXd::LinSpaced(n, 0.0, length - ds2);
        }
    }
    // length is zero or smaller than ds and endpoint is false
    return Eigen::ArrayXd::Zero(1);
}

/**
 * @brief Set the integration method of this element and all its descendants.
 * @param method New integration method
 */
void egret::Element::set_integration_method(const IntegrationMethod method) {
    integration_method_ = method;
    if (!elements_) {
        return;
    }
    for (const auto &elem : *elements_) {
        elem->set_integration_method(method);
    }
}

/**
 * @brief Set the tracking method of this element and all its descendants.
 * @param method New tracking method
 */
void egret::Element::set_tracking_method(const TrackingMethod method) {
    tracking_method_ = method;
    if (!elements_) {
        return;
    }
    for (const auto &elem : *elements_) {
        elem->set_tracking_method(method);
    }
}

/**
 * @brief Set the beam energy of this element and all its descendants.
 * @param energy Beam energy [eV], or std::nullopt for beta0 = 1
 */
void egret::Element::set_beam_energy(const std::optional<double> energy) {
    beam_energy_ = energy;
    if (!elements_) {
        return;
    }
    for (const auto &elem : *elements_) {
        elem->set_beam_energy(energy);
    }
}

/**
 * @brief Velocity of the reference particle in units of c.
 * @return sqrt(1 - 1 / gamma0^2) with gamma0 = E / m_e, or 1 if the beam energy is unset.
 * @throws std::invalid_argument if the beam energy is not larger than the electron rest energy.
 */
double egret::Element::beta0() const noexcept(false) {
    if (!beam_energy_) {
        return 1.0;
    }
    if (!(*beam_energy_ > ELECTRON_REST_ENERGY_EV)) {
        throw std::invalid_argument("Element::beta0: the beam energy must exceed the electron rest energy.");
    }
    const double gamma0 = *beam_energy_ / ELECTRON_REST_ENERGY_EV;
    return std::sqrt(1.0 - 1.0 / (gamma0 * gamma0));
}

/**
 * @brief Phase-slip coefficient 1 - beta0^2 = 1 / gamma0^2 of the canonical2 longitudinal drift z' = (1 - beta0^2) delta.
 * @return (m_e / E)^2, or 0 if the beam energy is unset (beta0 = 1).
 * @throws std::invalid_argument if the beam energy is not larger than the electron rest energy.
 */
double egret::Element::phase_slip() const noexcept(false) {
    if (!beam_energy_) {
        return 0.0;
    }
    if (!(*beam_energy_ > ELECTRON_REST_ENERGY_EV)) {
        throw std::invalid_argument("Element::phase_slip: the beam energy must exceed the electron rest energy.");
    }
    const double inv_gamma0 = ELECTRON_REST_ENERGY_EV / *beam_energy_;
    return inv_gamma0 * inv_gamma0;
}

/**
 * @brief Canonical map of a leaf element; dispatches on the tracking method.
 * @param vec0 Initial canonical vector
 * @param ds Maximum step size
 * @return Canonical vector at the end of the element.
 * @throws std::runtime_error in the base class, or if the tracking method is not implemented.
 */
egret::Vector6d egret::Element::map_vector(const egret::Vector6d &vec0, const double ds) const noexcept(false) {
    if (tracking_method_ == TrackingMethod::CANONICAL_RIGOR) {
        return rigor_map_vector(vec0, ds);
    }
    if (tracking_method_ == TrackingMethod::GEOMETRIC) {
        return geometric_canonical_map_vector(vec0, ds);
    }
    egret::Vector6d out = canonical2_map_vector(vec0, ds);
    out(IDX_Z) += phase_slip() * length_ * vec0(IDX_DELTA);
    return out;
}

/// @brief Canonical2 map of a leaf element. Leaf subclasses override it.
egret::Vector6d egret::Element::canonical2_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    (void)vec0;
    (void)ds;
    throw std::runtime_error("Element::map_vector: not implemented in the base class.");
}

/**
 * @brief Canonical map array along a leaf element; dispatches on the tracking method.
 * @param vec0 Initial canonical vector
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return 6 x N canonical vectors.
 * @throws std::runtime_error in the base class, or if the tracking method is not implemented.
 */
egret::Matrix6Xd egret::Element::map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                  const bool endpoint) const noexcept(false) {
    if (tracking_method_ == TrackingMethod::CANONICAL_RIGOR) {
        return rigor_map_vector_array(vec0, ds, endpoint);
    }
    if (tracking_method_ == TrackingMethod::GEOMETRIC) {
        return geometric_canonical_map_vector_array(vec0, ds, endpoint);
    }
    egret::Matrix6Xd out = canonical2_map_vector_array(vec0, ds, endpoint);
    const double slip = phase_slip();
    if (slip == 0.0) {
        return out;
    }
    const Eigen::ArrayXd s_ary = s_array(ds, endpoint);
    out.row(IDX_Z) += slip * vec0(IDX_DELTA) * s_ary.matrix().transpose();
    return out;
}

/// @brief Canonical2 map array of a leaf element. Leaf subclasses override it.
egret::Matrix6Xd egret::Element::canonical2_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                             const bool endpoint) const noexcept(false) {
    (void)vec0;
    (void)ds;
    (void)endpoint;
    throw std::runtime_error("Element::map_vector_array: not implemented in the base class.");
}

/**
 * @brief Propagate coordinate, envelope, and dispersion through a leaf element (no alignment offsets).
 * @param cood Coordinate, updated in place.
 * @param evlp Envelope (optional), updated in place.
 * @param disp Dispersion (optional), updated in place.
 * @param ds Maximum step size
 */
void egret::Element::propagate_leaf(Coordinate &cood, std::optional<Envelope> &evlp, std::optional<Dispersion> &disp,
                                    const double ds) const noexcept(false) {
    const egret::Vector6d vec_out = map_vector(cood.vector(), ds);
    // The Jacobian is only needed for the envelope and the dispersion; skip it for pure tracking
    if (evlp || disp) {
        const egret::Matrix6d M = local_transfer_matrix(cood, ds);
        if (evlp) {
            evlp->transfer(M.topLeftCorner<4, 4>(), length_);
        }
        if (disp) {
            disp = Dispersion(eu::propagate_dispersion(M, disp->vector()), disp->s() + length_);
        }
    }
    cood = Coordinate(vec_out, cood.s() + length_);
}

/**
 * @brief Propagate arrays through a leaf element (no alignment offsets).
 * @param cood Initial coordinate.
 * @param evlp Initial envelope (optional).
 * @param disp Initial dispersion (optional).
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return Coordinate, envelope, and dispersion arrays.
 */
std::tuple<std::optional<egret::CoordinateArray>, std::optional<egret::EnvelopeArray>,
           std::optional<egret::DispersionArray>>
egret::Element::propagate_leaf_array(const Coordinate &cood, const std::optional<Envelope> &evlp,
                                     const std::optional<Dispersion> &disp, const double ds, const bool endpoint) const
    noexcept(false) {
    // The Jacobian array is only needed for the envelope and the dispersion; skip it for pure tracking
    if (!evlp && !disp) {
        const Eigen::ArrayXd s_track = s_array(ds, endpoint);
        return std::make_tuple(std::optional<CoordinateArray>(
                                   CoordinateArray(map_vector_array(cood.vector(), ds, endpoint), s_track + cood.s())),
                               std::optional<EnvelopeArray>{}, std::optional<DispersionArray>{});
    }
    const auto [M_array, s_ary] = local_transfer_matrix_array(cood, ds, endpoint);
    const auto cood_array = CoordinateArray(map_vector_array(cood.vector(), ds, endpoint), s_ary + cood.s());
    std::optional<EnvelopeArray> evlp_array = std::nullopt;
    if (evlp) {
        std::vector<Eigen::Matrix4d> M4_array;
        M4_array.reserve(M_array.size());
        for (const auto &M : M_array) {
            M4_array.push_back(M.topLeftCorner<4, 4>());
        }
        evlp_array = EnvelopeArray::transport(*evlp, M4_array, s_ary);
    }
    std::optional<DispersionArray> disp_array = std::nullopt;
    if (disp) {
        egret::Matrix6Xd disp_vector_array(egret::STATE_DIM, s_ary.size());
        for (const size_t i : std::views::iota(0u, static_cast<size_t>(s_ary.size()))) {
            disp_vector_array.col(i) = eu::propagate_dispersion(M_array[i], disp->vector());
        }
        disp_array = DispersionArray(disp_vector_array, s_ary + disp->s());
    }
    return std::make_tuple(std::optional<CoordinateArray>(cood_array), evlp_array, disp_array);
}

/**
 * @brief Get the transfer matrix for a given coordinate and step size.
 * @param cood0 Initial coordinate (optional)
 * @param ds Maximum step size for integration
 * @return egret::Matrix6d Transfer matrix of the element
 */
egret::Matrix6d egret::Element::transfer_matrix(const std::optional<Coordinate> &cood0, const double ds) const
    noexcept(false) {
    Coordinate cood = to_element_frame(cood0);
    const egret::Vector6d vec_parent_in = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    if (!elements_) {
        const egret::Matrix6d M_leaf = local_transfer_matrix(cood, ds);
        // The exit coordinate is only needed by the geometric offset drift
        const egret::Vector6d vec_out =
            (ds_ != 0.0 && offset_drift_geometric()) ? map_vector(cood.vector(), ds) : egret::Vector6d::Zero().eval();
        return to_parent_frame(M_leaf, vec_parent_in, vec_out);
    }
    egret::Matrix6d M = egret::Matrix6d::Identity();
    for (const auto &elem : *elements_) {
        M = elem->transfer_matrix(cood, ds) * M;
        std::tie(cood, std::ignore, std::ignore) = elem->transfer(cood, std::nullopt, std::nullopt, ds);
    }
    return to_parent_frame(M, vec_parent_in, cood.vector());
}

/**
 * @brief Transfer matrix of a leaf element in its own frame; dispatches on the tracking method.
 */
egret::Matrix6d egret::Element::local_transfer_matrix(const std::optional<Coordinate> &cood_local,
                                                      const double ds) const noexcept(false) {
    if (tracking_method_ == TrackingMethod::CANONICAL_RIGOR) {
        return rigor_local_transfer_matrix(cood_local, ds);
    }
    if (tracking_method_ == TrackingMethod::GEOMETRIC) {
        return geometric_canonical_local_transfer_matrix(cood_local, ds);
    }
    egret::Matrix6d M = canonical2_local_transfer_matrix(cood_local, ds);
    M(IDX_Z, IDX_DELTA) += phase_slip() * length_;
    return M;
}

/// @brief Canonical2 transfer matrix of a leaf element in its own frame. Leaf classes override it.
egret::Matrix6d egret::Element::canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood_local,
                                                                 const double ds) const noexcept(false) {
    (void)cood_local;
    (void)ds;
    throw std::runtime_error("Element::local_transfer_matrix: Do not call on base Element.");
}

/**
 * @brief Transfer matrices along a leaf element in its own frame; dispatches on the tracking method.
 */
std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Element::local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, const double ds,
                                            const bool endpoint) const noexcept(false) {
    if (tracking_method_ == TrackingMethod::CANONICAL_RIGOR) {
        return rigor_local_transfer_matrix_array(cood_local, ds, endpoint);
    }
    if (tracking_method_ == TrackingMethod::GEOMETRIC) {
        return geometric_canonical_local_transfer_matrix_array(cood_local, ds, endpoint);
    }
    auto result = canonical2_local_transfer_matrix_array(cood_local, ds, endpoint);
    const double slip = phase_slip();
    if (slip == 0.0) {
        return result;
    }
    auto &[M_array, s_ary] = result;
    for (const auto i : std::views::iota(std::size_t{0}, M_array.size())) {
        M_array[i](IDX_Z, IDX_DELTA) += slip * s_ary[static_cast<Eigen::Index>(i)];
    }
    return result;
}

/// @brief Canonical2 transfer matrices along a leaf element in its own frame. Leaf classes override it.
std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Element::canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood_local, const double ds,
                                                       const bool endpoint) const noexcept(false) {
    (void)cood_local;
    (void)ds;
    (void)endpoint;
    throw std::runtime_error("Element::local_transfer_matrix_array: Do not call on base Element.");
}

egret::Coordinate egret::Element::to_element_frame(const std::optional<Coordinate> &cood0) const noexcept {
    Coordinate cood = eu::drift_coordinate(cood0.value_or(Coordinate()), ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    return cood;
}

egret::Matrix6d egret::Element::to_parent_frame(const egret::Matrix6d &M, const egret::Vector6d &vec_parent_in,
                                                const egret::Vector6d &vec_local_out) const noexcept {
    if (ds_ == 0.0) {
        return M;
    }
    if (!offset_drift_geometric()) {
        // The canonical2 drift Jacobian is linear, so it does not depend on the coordinate
        const egret::Vector6d unused = egret::Vector6d::Zero();
        return eu::drift_matrix(unused, -ds_) * M * eu::drift_matrix(unused, ds_);
    }
    // The geometric drift Jacobian depends on (px, py, delta): evaluate it at the entrance and at the exit
    return eu::drift_matrix(vec_local_out, -ds_, true) * M * eu::drift_matrix(vec_parent_in, ds_, true);
}

/**
 * @brief Get an array of transfer matrices for a given coordinate and step size.
 * @param cood0 Initial coordinate (optional)
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd> Array of transfer matrices and s array
 */
std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Element::transfer_matrix_array(const std::optional<Coordinate> &cood0, const double ds,
                                      const bool endpoint) const noexcept(false) {
    Coordinate cood = to_element_frame(cood0);
    const egret::Vector6d vec_parent_in = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    // Exit coordinates are only needed by the geometric offset drift
    const bool need_exit_vectors = ds_ != 0.0 && offset_drift_geometric();
    if (!elements_) {
        auto [M_leaf_array, s_leaf] = local_transfer_matrix_array(cood, ds, endpoint);
        const egret::Matrix6Xd vec_out_array =
            need_exit_vectors ? map_vector_array(cood.vector(), ds, endpoint) : egret::Matrix6Xd();
        for (const size_t i : std::views::iota(0u, M_leaf_array.size())) {
            const egret::Vector6d vec_out = need_exit_vectors ? vec_out_array.col(static_cast<Eigen::Index>(i)).eval()
                                                              : egret::Vector6d::Zero().eval();
            M_leaf_array[i] = to_parent_frame(M_leaf_array[i], vec_parent_in, vec_out);
        }
        return std::make_tuple(std::move(M_leaf_array), std::move(s_leaf));
    }
    double s = 0.0;
    egret::Matrix6d M = egret::Matrix6d::Identity();
    Eigen::ArrayXd s_array;
    std::vector<egret::Matrix6d> M_array;
    std::vector<egret::Vector6d> vec_out_list; // element-frame coordinates at the samples (geometric offset drift)
    for (const auto &elem : *elements_) {
        const auto [M_sub_array, s_sub_array] = elem->transfer_matrix_array(cood, ds, false);
        for (const auto &M_sub : M_sub_array) {
            M_array.push_back(M_sub * M); // include the transfer matrix accumulated upstream
        }
        if (need_exit_vectors) {
            const auto cood_sub_array = std::get<0>(elem->transfer_array(cood, std::nullopt, std::nullopt, ds, false));
            for (const auto j : std::views::iota(Eigen::Index{0}, static_cast<Eigen::Index>(s_sub_array.size()))) {
                vec_out_list.push_back(cood_sub_array.vector_array().col(j));
            }
        }
        const size_t prev_size = s_array.size();
        const size_t sub_size = s_sub_array.size();
        s_array.conservativeResize(prev_size + sub_size);
        s_array.tail(sub_size) = s + s_sub_array;
        s += elem->length();
        M = elem->transfer_matrix(cood, ds) * M;
        std::tie(cood, std::ignore, std::ignore) = elem->transfer(cood, std::nullopt, std::nullopt, ds);
    }
    if (endpoint) {
        const size_t s_size = s_array.size();
        s_array.conservativeResize(s_size + 1);
        s_array(s_size) = s;
        M_array.push_back(M);
        vec_out_list.push_back(cood.vector());
    }
    for (const size_t i : std::views::iota(0u, M_array.size())) {
        const egret::Vector6d vec_out = need_exit_vectors ? vec_out_list[i] : egret::Vector6d::Zero().eval();
        M_array[i] = to_parent_frame(M_array[i], vec_parent_in, vec_out);
    }
    return std::make_tuple(M_array, s_array);
}

/**
 * @brief Get the additive dispersion vector of the element.
 * @param cood0 Initial coordinate (optional)
 * @param ds Maximum step size for integration
 * @return egret::Vector6d Additive dispersion vector
 */
egret::Vector6d egret::Element::dispersion(const std::optional<Coordinate> &cood0, const double ds) const
    noexcept(false) {
    if (!elements_) {
        // Leaf element: delta column of the transfer matrix without the trivial delta entry
        return eu::additive_dispersion(transfer_matrix(cood0, ds));
    }
    Coordinate cood = eu::drift_coordinate(cood0.value_or(Coordinate()), ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    std::optional<Dispersion> disp = Dispersion();
    for (const auto &elem : *elements_) {
        std::tie(cood, std::ignore, disp) = elem->transfer(cood, std::nullopt, disp, ds);
    }
    cood.x(cood.x() + dx_);
    cood.y(cood.y() + dy_);
    disp = eu::drift_dispersion(*disp, -ds_, cood, offset_drift_geometric());
    return disp->vector();
}

/**
 * @brief Get an array of additive dispersion vectors for a given coordinate and step size.
 * @param cood0 Initial coordinate (optional)
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return std::tuple<egret::Matrix6Xd, Eigen::ArrayXd> Array of additive dispersion vectors and s array
 */
std::tuple<egret::Matrix6Xd, Eigen::ArrayXd>
egret::Element::dispersion_array(const std::optional<Coordinate> &cood0, const double ds, const bool endpoint) const
    noexcept(false) {
    if (!elements_) {
        // Leaf element: delta columns of the transfer matrices without the trivial delta entry
        const auto [tmat_array, s_leaf] = transfer_matrix_array(cood0, ds, endpoint);
        egret::Matrix6Xd disp_leaf(egret::STATE_DIM, s_leaf.size());
        for (const size_t i : std::views::iota(0u, static_cast<size_t>(s_leaf.size()))) {
            disp_leaf.col(i) = eu::additive_dispersion(tmat_array[i]);
        }
        return std::make_tuple(disp_leaf, s_leaf);
    }
    double s = 0.0;
    Coordinate cood = eu::drift_coordinate(cood0.value_or(Coordinate()), ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    std::optional<Dispersion> disp = Dispersion();
    DispersionArray disp_array(egret::Matrix6Xd(egret::STATE_DIM, 0), Eigen::ArrayXd(0));
    CoordinateArray cood_track(egret::Matrix6Xd(egret::STATE_DIM, 0), Eigen::ArrayXd(0));
    //Eigen::ArrayXd s_array;
    //egret::Matrix6Xd disp_vec_array(4, 0);
    for (const auto &elem : *elements_) {
        // A leaf's additive dispersion is the delta column of its own transfer matrices, so one matrix array serves
        // both parts. A composite child also handles its own offsets in dispersion_array(), which is called instead.
        const auto [tmat_array, s_sub_array] = elem->transfer_matrix_array(cood, ds, false);
        const size_t sub_size = s_sub_array.size();
        egret::Matrix6Xd disp_sub_array(egret::STATE_DIM, sub_size);
        if (elem->elements()) {
            disp_sub_array = std::get<0>(elem->dispersion_array(cood, ds, false));
        } else {
            for (const size_t i : std::views::iota(0u, sub_size)) {
                disp_sub_array.col(i) = eu::additive_dispersion(tmat_array[i]);
            }
        }
        auto disp_upstream_array = egret::Matrix6Xd(egret::STATE_DIM, sub_size);
        for (const size_t i : std::views::iota(0u, sub_size)) {
            disp_upstream_array.col(i) = tmat_array[i] * disp->vector();
        }
        if (ds_ != 0.0) {
            const auto [cood_sub, evlp_sub, disp_sub] =
                elem->transfer_array(cood, std::nullopt, std::nullopt, ds, false);
            cood_track.append(cood_sub);
        }
        disp_array.append(DispersionArray(disp_sub_array + disp_upstream_array, s_sub_array + s));
        s += elem->length();
        std::tie(cood, std::ignore, disp) = elem->transfer(cood, std::nullopt, disp, ds);
    }
    if (endpoint) {
        auto disp_sub_array = egret::Matrix6Xd(egret::STATE_DIM, 1);
        disp_sub_array.col(0) = disp->vector();
        const auto s_sub_array = Eigen::ArrayXd::Constant(1, disp->s());
        disp_array.append(DispersionArray(disp_sub_array, s_sub_array));
        if (ds_ != 0.0) {
            cood_track.append(CoordinateArray(cood.vector(), Eigen::ArrayXd::Constant(1, cood.s())));
        }
    }
    if (ds_ != 0.0) {
        egret::Matrix6Xd vec = cood_track.vector_array();
        vec.row(egret::IDX_X).array() += dx_;
        vec.row(egret::IDX_Y).array() += dy_;
        cood_track = CoordinateArray(vec, cood_track.s_array());
    }
    disp_array = eu::drift_dispersion_array(disp_array, -ds_, cood_track, offset_drift_geometric());
    return std::make_tuple(disp_array.vector_array(), disp_array.s_array());
}

/**
 * @brief Transfer a single coordinate through the element.
 * @param cood0 Initial coordinate
 * @param evlp0 Initial envelope (optional)
 * @param disp0 Initial dispersion (optional)
 * @param ds Maximum step size
 * @return std::tuple<egret::Coordinate, std::optional<egret::Envelope>, std::optional<egret::Dispersion>> Transfer results
 */
std::tuple<egret::Coordinate, std::optional<egret::Envelope>, std::optional<egret::Dispersion>>
egret::Element::transfer(const Coordinate &cood0, const std::optional<Envelope> &evlp0,
                         const std::optional<Dispersion> &disp0, const double ds) const noexcept(false) {
    Coordinate cood = eu::drift_coordinate(cood0, ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    std::optional<Envelope> evlp =
        evlp0 ? std::optional<Envelope>(eu::drift_envelope(*evlp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    std::optional<Dispersion> disp =
        disp0 ? std::optional<Dispersion>(eu::drift_dispersion(*disp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    if (elements_) {
        for (const auto &elem : *elements_) {
            std::tie(cood, evlp, disp) = elem->transfer(cood, evlp, disp, ds);
        }
    } else {
        propagate_leaf(cood, evlp, disp, ds);
    }
    cood.x(cood.x() + dx_);
    cood.y(cood.y() + dy_);
    if (evlp) {
        *evlp = eu::drift_envelope(*evlp, -ds_, cood, offset_drift_geometric());
    }
    if (disp) {
        *disp = eu::drift_dispersion(*disp, -ds_, cood, offset_drift_geometric());
    }
    cood = eu::drift_coordinate(cood, -ds_, offset_drift_geometric());
    return std::make_tuple(cood, evlp, disp);
}

/**
* @brief Transfer an array of coordinates through the element.
* @param cood0 Initial coordinate
* @param evlp0 Initial envelope
* @param disp0 Initial dispersion
* @param ds Maximum step size
* @param endpoint Whether to include the endpoint
* @return std::tuple of CoordinateArray, EnvelopeArray, DispersionArray
*/
std::tuple<egret::CoordinateArray, std::optional<egret::EnvelopeArray>, std::optional<egret::DispersionArray>>
egret::Element::transfer_array(const Coordinate &cood0, const std::optional<Envelope> &evlp0,
                               const std::optional<Dispersion> &disp0, const double ds, const bool endpoint) const
    noexcept(false) {
    Coordinate cood = eu::drift_coordinate(cood0, ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    std::optional<Envelope> evlp =
        evlp0 ? std::optional<Envelope>(eu::drift_envelope(*evlp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    std::optional<Dispersion> disp =
        disp0 ? std::optional<Dispersion>(eu::drift_dispersion(*disp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    std::optional<CoordinateArray> cood_array = std::nullopt;
    std::optional<EnvelopeArray> evlp_array = std::nullopt;
    std::optional<DispersionArray> disp_array = std::nullopt;
    if (elements_) {
        for (const auto &elem : *elements_) {
            const auto [cood_sub, evlp_sub, disp_sub] = elem->transfer_array(cood, evlp, disp, ds, false);
            if (cood_array) {
                cood_array->append(cood_sub);
            } else {
                cood_array = cood_sub;
            }
            if (evlp_array) {
                evlp_array->append(*evlp_sub);
            } else if (evlp_sub) {
                evlp_array = *evlp_sub;
            }
            if (disp_array) {
                disp_array->append(*disp_sub);
            } else if (disp_sub) {
                disp_array = *disp_sub;
            }
            std::tie(cood, evlp, disp) = elem->transfer(cood, evlp, disp, ds);
        }
        if (endpoint || !cood_array) {
            const Eigen::ArrayXd s_array = Eigen::ArrayXd::Constant(1, cood.s());
            if (cood_array) {
                cood_array->append(CoordinateArray(cood.vector(), s_array));
            } else {
                cood_array = CoordinateArray(cood.vector(), s_array);
            }
            if (evlp) {
                const auto evlp_end = std::vector<Eigen::Matrix4d>{evlp->cov()};
                const auto T_end = std::vector<Eigen::Matrix2d>{evlp->T()};
                const auto psix_end = Eigen::ArrayXd::Constant(1, evlp->psix());
                const auto psiy_end = Eigen::ArrayXd::Constant(1, evlp->psiy());
                if (evlp_array) {
                    evlp_array->append(EnvelopeArray(evlp_end, s_array, T_end, psix_end, psiy_end));
                } else {
                    evlp_array = EnvelopeArray(evlp_end, s_array, T_end, psix_end, psiy_end);
                }
            }
            if (disp) {
                const auto disp_end = egret::Matrix6Xd(disp->vector());
                if (disp_array) {
                    disp_array->append(DispersionArray(disp_end, s_array));
                } else {
                    disp_array = DispersionArray(disp_end, s_array);
                }
            }
        }
    } else {
        std::tie(cood_array, evlp_array, disp_array) = propagate_leaf_array(cood, evlp, disp, ds, endpoint);
    }
    cood_array->x_array(cood_array->x_array() + dx_);
    cood_array->y_array(cood_array->y_array() + dy_);
    if (evlp_array) {
        *evlp_array = eu::drift_envelope_array(*evlp_array, -ds_, *cood_array, offset_drift_geometric());
    }
    if (disp_array) {
        *disp_array = eu::drift_dispersion_array(*disp_array, -ds_, *cood_array, offset_drift_geometric());
    }
    *cood_array = eu::drift_coordinate_array(*cood_array, -ds_, offset_drift_geometric());
    return std::make_tuple(*cood_array, evlp_array, disp_array);
}

/**
 * @brief Calculate radiation integrals through the element.
 * @param cood0 Initial coordinate
 * @param evlp0 Initial envelope
 * @param disp0 Initial dispersion
 * @param ds Maximum step size
 * @return std::tuple<double, double, double, double, double, double> Radiation integrals (I2, I4, I5u, I5v, I4u, I4v)
 */
std::tuple<double, double, double, double, double, double>
egret::Element::radiation_integrals(const Coordinate &cood0, const Envelope &evlp0, const Dispersion &disp0,
                                    const double ds) const noexcept(false) {
    if (!elements_) {
        // Default: zero radiation integrals
        //return std::make_tuple(0., 0., 0., 0., 0., 0.);
        throw std::runtime_error("Element::radiation_integrals: Do not call on base Element.");
    }
    Coordinate cood = cood0;
    std::optional<Envelope> evlp = evlp0;
    std::optional<Dispersion> disp = disp0;
    double I2 = 0.;
    double I4 = 0.;
    double I5u = 0.;
    double I5v = 0.;
    double I4u = 0.;
    double I4v = 0.;
    for (const auto &elem : *elements_) {
        double i2, i4, i5u, i5v, i4u, i4v;
        if (elem->length() == 0.0) {
            continue;
        }
        std::tie(i2, i4, i5u, i5v, i4u, i4v) = elem->radiation_integrals(cood, *evlp, *disp, ds);
        I2 += i2;
        I4 += i4;
        I5u += i5u;
        I5v += i5v;
        I4u += i4u;
        I4v += i4v;
        std::tie(cood, evlp, disp) = elem->transfer(cood, evlp, disp, ds);
    }
    return std::make_tuple(I2, I4, I5u, I5v, I4u, I4v);
}

/**
 * @brief Get the element and local s from a global s position.
 * @param s Global s position
 * @return std::tuple<const Element&, double> Tuple of the element reference and local s.
 */
std::tuple<const egret::Element &, double> egret::Element::get_element_from_s(const double s) const noexcept(false) {
    if (s < 0. || s > length_) {
        throw std::out_of_range("s is out of range in this element.");
    }
    if (elements_) {
        double s_accum = 0.;
        for (const auto &elem : *elements_) {
            if (s >= s_accum && s < s_accum + elem->length()) {
                return elem->get_element_from_s(s - s_accum);
            }
            s_accum += elem->length();
        }
        // Should not reach here
        throw std::runtime_error("Internal error in get_element_from_s.");
    } else {
        return {(*this), s};
    }
}

/**
 * @brief Get the transfer matrix from a given s position to the end of the element.
 * @param s Longitudinal position within the element
 * @param cood0 Initial coordinate at position s
 * @param ds Maximum step size
 * @return egret::Matrix6d Transfer matrix from position s to the end of the element
 */
egret::Matrix6d egret::Element::transfer_matrix_from_s(const double s, const egret::Coordinate &cood0,
                                                       const double ds) const noexcept(false) {
    if (s < 0. || s > length_) {
        throw std::out_of_range("s is out of range in this element.");
    }
    Coordinate cood = eu::drift_coordinate(cood0, ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    if (elements_) {
        double s_accum = 0.;
        egret::Matrix6d M_total = egret::Matrix6d::Identity();
        for (const auto &elem : *elements_) {
            if (s >= s_accum && s < s_accum + elem->length()) {
                M_total = elem->transfer_matrix_from_s(s - s_accum, cood, ds);
                std::tie(cood, std::ignore, std::ignore) =
                    elem->transfer_from_s(s - s_accum, cood, std::nullopt, std::nullopt, ds);
            } else if (s < s_accum) {
                const auto M = elem->transfer_matrix(cood, ds); // Matrix6d
                M_total = M * M_total;
                std::tie(cood, std::ignore, std::ignore) = elem->transfer(cood, std::nullopt, std::nullopt, ds);
            }
            s_accum += elem->length();
        }
        return to_parent_frame(M_total, cood0.vector(), cood.vector());
    }
    const auto elem = partial_element_from_s(s);
    const bool need_exit_vector = ds_ != 0.0 && offset_drift_geometric();
    const egret::Vector6d vec_out =
        need_exit_vector ? elem->map_vector(cood.vector(), ds) : egret::Vector6d::Zero().eval();
    return to_parent_frame(elem->local_transfer_matrix(cood, ds), cood0.vector(), vec_out);
}

/**
 * @brief Get a partial element starting from a given s position.
 * @param s Longitudinal position within the element
 * @return std::shared_ptr<egret::Element> Partial element
 */
std::shared_ptr<egret::Element> egret::Element::partial_element_from_s(const double s) const noexcept(false) {
    if (s < 0. || s > length_) {
        throw std::out_of_range("s is out of range in this element.");
    }
    auto elem = clone();
    elem->length(elem->length() - s);
    return elem;
}

/**
 * @brief Transfer coordinate, envelope, and dispersion from a given s position.
 * @param s Longitudinal position within the element
 * @param cood0 Initial coordinate
 * @param evlp0 Initial envelope (optional)
 * @param disp0 Initial dispersion (optional)
 * @param ds Maximum step size
 * @return std::tuple<egret::Coordinate, std::optional<egret::Envelope>, std::optional<egret::Dispersion>> Transfer results
 */
std::tuple<egret::Coordinate, std::optional<egret::Envelope>, std::optional<egret::Dispersion>>
egret::Element::transfer_from_s(const double s, const Coordinate &cood0, const std::optional<Envelope> &evlp0,
                                const std::optional<Dispersion> &disp0, const double ds) const noexcept(false) {
    if (s < 0. || s > length_) {
        throw std::out_of_range("s is out of range in this element.");
    }
    Coordinate cood = eu::drift_coordinate(cood0, ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    std::optional<Envelope> evlp =
        evlp0 ? std::optional<Envelope>(eu::drift_envelope(*evlp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    std::optional<Dispersion> disp =
        disp0 ? std::optional<Dispersion>(eu::drift_dispersion(*disp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    if (elements_) {
        double s_accum = 0.;
        for (const auto &elem : *elements_) {
            if (s >= s_accum && s < s_accum + elem->length()) {
                std::tie(cood, evlp, disp) = elem->transfer_from_s(s - s_accum, cood, evlp, disp, ds);
            } else if (s < s_accum) {
                std::tie(cood, evlp, disp) = elem->transfer(cood, evlp, disp, ds);
            }
            s_accum += elem->length();
        }
    } else {
        const auto elem = partial_element_from_s(s);
        elem->propagate_leaf(cood, evlp, disp, ds);
    }
    cood.x(cood.x() + dx_);
    cood.y(cood.y() + dy_);
    if (evlp) {
        *evlp = eu::drift_envelope(*evlp, -ds_, cood, offset_drift_geometric());
    }
    if (disp) {
        *disp = eu::drift_dispersion(*disp, -ds_, cood, offset_drift_geometric());
    }
    cood = eu::drift_coordinate(cood, -ds_, offset_drift_geometric());
    return std::make_tuple(cood, evlp, disp);
}

/**
 * @brief Transfer coordinate array, envelope array, and dispersion array from a given s position.
 * @param s Longitudinal position within the element
 * @param cood0 Initial coordinate
 * @param evlp0 Initial envelope (optional)
 * @param disp0 Initial dispersion (optional)
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return std::tuple<egret::CoordinateArray, std::optional<egret::EnvelopeArray>, std::optional<egret::DispersionArray>> Transfer results
 */
std::tuple<egret::CoordinateArray, std::optional<egret::EnvelopeArray>, std::optional<egret::DispersionArray>>
egret::Element::transfer_array_from_s(const double s, const Coordinate &cood0, const std::optional<Envelope> &evlp0,
                                      const std::optional<Dispersion> &disp0, const double ds,
                                      const bool endpoint) const noexcept(false) {
    if (s < 0. || s > length_) {
        throw std::out_of_range("s is out of range in this element.");
    }
    Coordinate cood = eu::drift_coordinate(cood0, ds_, offset_drift_geometric());
    cood.x(cood.x() - dx_);
    cood.y(cood.y() - dy_);
    std::optional<Envelope> evlp =
        evlp0 ? std::optional<Envelope>(eu::drift_envelope(*evlp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    std::optional<Dispersion> disp =
        disp0 ? std::optional<Dispersion>(eu::drift_dispersion(*disp0, ds_, cood0, offset_drift_geometric()))
              : std::nullopt;
    auto cood_array = CoordinateArray(egret::Matrix6Xd(egret::STATE_DIM, 0), Eigen::ArrayXd());
    std::optional<EnvelopeArray> evlp_array = std::nullopt;
    std::optional<DispersionArray> disp_array = std::nullopt;
    if (elements_) {
        double s0 = 0.;
        for (const auto &elem : *elements_) {
            if (s >= s0 && s < s0 + elem->length()) {
                const auto [cood_sub, evlp_sub, disp_sub] =
                    elem->transfer_array_from_s(s - s0, cood, evlp, disp, ds, false);
                cood_array.append(cood_sub);
                if (evlp_sub) {
                    if (evlp_array) {
                        evlp_array->append(*evlp_sub);
                    } else {
                        evlp_array = *evlp_sub;
                    }
                }
                if (disp_sub) {
                    if (disp_array) {
                        disp_array->append(*disp_sub);
                    } else {
                        disp_array = *disp_sub;
                    }
                }
                std::tie(cood, evlp, disp) = elem->transfer_from_s(s - s0, cood, evlp, disp, ds);
            } else if (s < s0) {
                const auto [cood_sub, evlp_sub, disp_sub] = elem->transfer_array(cood, evlp, disp, ds, false);
                cood_array.append(cood_sub);
                if (evlp_sub) {
                    if (evlp_array) {
                        evlp_array->append(*evlp_sub);
                    } else {
                        evlp_array = *evlp_sub;
                    }
                }
                if (disp_sub) {
                    if (disp_array) {
                        disp_array->append(*disp_sub);
                    } else {
                        disp_array = *disp_sub;
                    }
                }
                std::tie(cood, evlp, disp) = elem->transfer(cood, evlp, disp, ds);
            }
            s0 += elem->length();
        }
        if (endpoint || cood_array.s_array().size() == 0) {
            const Eigen::ArrayXd s_array = Eigen::ArrayXd::Constant(1, cood.s());
            cood_array.append(CoordinateArray(cood.vector(), s_array));
            if (evlp) {
                const auto cov_end = std::vector<Eigen::Matrix4d>{evlp->cov()};
                const std::vector<Eigen::Matrix2d> T_end{evlp->T()};
                const Eigen::ArrayXd psix_end = Eigen::ArrayXd::Constant(1, evlp->psix());
                const Eigen::ArrayXd psiy_end = Eigen::ArrayXd::Constant(1, evlp->psiy());
                const Eigen::ArrayXd evlp_s_array = Eigen::ArrayXd::Constant(1, evlp->s());
                if (evlp_array) {
                    evlp_array->append(EnvelopeArray(cov_end, evlp_s_array, T_end, psix_end, psiy_end));
                } else {
                    evlp_array = EnvelopeArray(cov_end, evlp_s_array, T_end, psix_end, psiy_end);
                }
            }
            if (disp) {
                const auto disp_end = egret::Matrix6Xd(disp->vector());
                const auto disp_s_array = Eigen::ArrayXd::Constant(1, disp->s());
                if (disp_array) {
                    disp_array->append(DispersionArray(disp_end, disp_s_array));
                } else {
                    disp_array = DispersionArray(disp_end, disp_s_array);
                }
            }
        }
    } else {
        const auto elem = partial_element_from_s(s);
        std::optional<CoordinateArray> cood_leaf;
        std::tie(cood_leaf, evlp_array, disp_array) = elem->propagate_leaf_array(cood, evlp, disp, ds, endpoint);
        cood_array = *cood_leaf;
    }
    cood_array.x_array(cood_array.x_array() + dx_);
    cood_array.y_array(cood_array.y_array() + dy_);
    if (evlp_array) {
        *evlp_array = eu::drift_envelope_array(*evlp_array, -ds_, cood_array, offset_drift_geometric());
    }
    if (disp_array) {
        *disp_array = eu::drift_dispersion_array(*disp_array, -ds_, cood_array, offset_drift_geometric());
    }
    cood_array = eu::drift_coordinate_array(cood_array, -ds_, offset_drift_geometric());
    return std::make_tuple(cood_array, evlp_array, disp_array);
}

/**
 * @brief Perform numerical integration using Simpson's rule.
 * @param y_array Array of function values at equally spaced points
 * @param dx Spacing between points
 * @return double Approximate integral value
 * @throws std::runtime_error if the number of points is less than 2
 */
double egret::Element::simpson_integration(const Eigen::ArrayXd &y_array, const double dx) noexcept(false) {
    const size_t n = y_array.size();
    if (n < 2)
        throw std::runtime_error("Need at least 2 points.");
    // n == 2 --> trapezoidal rule
    if (n == 2) {
        return dx * 0.5 * (y_array[0] + y_array[1]);
    }
    // n is odd --> 1/3 rule
    if ((n - 1) % 2 == 0) {
        // I = dx/3 * (y0 + yn + 4*(odd index) + 2*(even index, except both ends))
        const auto odd = y_array(Eigen::seq(1, n - 2, 2));
        const auto even = y_array(Eigen::seq(2, n - 3, 2));
        return dx / 3.0 * (y_array[0] + y_array[n - 1] + 4.0 * odd.sum() + 2.0 * even.sum());
    }
    // n is even --> 1/3 rule up to n-3, and 3/8 rule for last 4 points
    int m = n - 4; // 1/3 rule end index
    double I = 0.;
    // 1/3 rule part
    if (m > 0) {
        const auto odd = y_array(Eigen::seq(1, m - 1, 2));
        const auto even = y_array(Eigen::seq(2, m - 2, 2));
        I += dx / 3.0 * (y_array[0] + y_array[m] + 4.0 * odd.sum() + 2.0 * even.sum());
    }
    // 3/8 rule part
    // I = 3*dx/8 * (y0 + 3*y1 + 3*y2 + y3)
    I += 3.0 * dx / 8.0 * (y_array[m] + 3.0 * y_array[m + 1] + 3.0 * y_array[m + 2] + y_array[m + 3]);
    return I;
}

/**
 * @brief Get element at given indices
 * @param indices Indices of the element
 * @return std::shared_ptr<egret::Element> Element at the given indices
 * @throws std::runtime_error if this element does not have child elements
 * @throws std::invalid_argument if indices are invalid
 * @throws std::out_of_range if indices are out of range
 */
std::shared_ptr<egret::Element> egret::Element::get_element(const std::vector<size_t> &indices) noexcept(false) {
    if (!elements_) {
        throw std::runtime_error("This element does not have child elements.");
    }
    if (indices.empty()) {
        throw std::invalid_argument("Indices vector is empty in Element::get_element.");
    }
    const size_t index = indices[0];
    const auto &elem = elements_->at(index);
    if (indices.size() == 1) {
        return elem;
    }
    return elem->get_element(std::vector<size_t>(indices.begin() + 1, indices.end()));
}

/**
 * @brief Set element at given indices if elements_ is set
 * @param indices Indices of the element
 * @param new_element New element to set
 * @throws std::runtime_error if this element does not have child elements
 * @throws std::invalid_argument if indices are invalid
 * @throws std::out_of_range if indices are out of range
 */
void egret::Element::set_element(const std::vector<size_t> &indices,
                                 std::shared_ptr<egret::Element> &new_element) noexcept(false) {
    if (!elements_) {
        throw std::runtime_error("This element does not have child elements.");
    }
    if (indices.empty()) {
        throw std::invalid_argument("Indices vector is empty in Element::set_element.");
    }
    if (indices.size() >= new_element->get_indices().size()) {
        new_element->set_indices(indices);
    }
    const size_t index = indices[0];
    if (indices.size() == 1) {
        elements_->at(index) = new_element;
        return;
    }
    auto &elem = elements_->at(index);
    elem->set_element(std::vector<size_t>(indices.begin() + 1, indices.end()), new_element);
}

/**
 * @brief Get the longitudinal position at given indices
 * @param indices Indices of the element
 * @return double Longitudinal position at the given indices
 * @throws std::runtime_error if this element does not have child elements
 * @throws std::invalid_argument if indices are invalid
 * @throws std::out_of_range if indices are out of range
 */
double egret::Element::get_s(const std::vector<size_t> &indices) const noexcept(false) {
    if (!elements_) {
        throw std::runtime_error("This element does not have child elements.");
    }
    if (indices.empty()) {
        throw std::invalid_argument("Indices vector is empty in Element::get_s.");
    }
    const size_t index = indices[0];
    double s = 0.0;
    for (const size_t i : std::views::iota(0u, index)) {
        s += elements_->at(i)->length();
    }
    if (indices.size() > 1) {
        s += elements_->at(index)->get_s(std::vector<size_t>(indices.begin() + 1, indices.end()));
    }
    return s;
}

/**
 * @brief Find indices of every element whose name starts with one of the given names.
 * @param names Vector of names to search for
 * @return std::vector<std::vector<size_t>> Vector of indices of matching elements
 * @throws std::runtime_error if this element does not have child elements
 */
std::vector<std::vector<size_t>> egret::Element::find_index(const std::vector<std::string> &names) const
    noexcept(false) {
    if (!elements_) {
        throw std::runtime_error("This element does not have child elements.");
    }
    std::vector<std::vector<size_t>> indices;
    for (const size_t i : std::views::iota(0u, elements_->size())) {
        const auto &elem = elements_->at(i);
        if (elem->elements_) {
            std::vector<std::vector<size_t>> sub_indices = elem->find_index(names);
            for (auto &sub_index : sub_indices) {
                sub_index.insert(sub_index.begin(), i);
                indices.push_back(sub_index);
            }
        } else {
            for (const auto &name : names) {
                if (elem->name().starts_with(name)) {
                    indices.push_back({i});
                }
            }
        }
    }
    return indices;
}

/**
 * @brief Set the indices of this element and its child elements recursively.
 * @param indices Indices of the element
 */
void egret::Element::set_indices(const std::vector<size_t> &indices) noexcept {
    indices_ = indices;
    if (!elements_) {
        return;
    }
    for (size_t i : std::views::iota(0u, elements_->size())) {
        const auto &elem = elements_->at(i);
        std::vector<size_t> new_indices = indices;
        new_indices.push_back(i);
        elem->set_indices(new_indices);
    }
}
