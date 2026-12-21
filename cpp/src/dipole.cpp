/**
 * @file dipole.cpp
 * @brief Dipole element implementation
 * @author Hirokazu Maesaka
 * @date 2025
 */
// dipole.cpp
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

#include "egret/dipole.hpp"

#include <cmath>
#include <ranges>
#include <stdexcept>

#include "egret/fixed_delta_util.hpp"
#include "egret/geometric_magnet_util.hpp"

/**
 * @brief Construct a new egret::Dipole object.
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
egret::Dipole::Dipole(const std::string &name, const double length, const double angle, const double k1,
                      const double e1, const double e2, const double h1, const double h2, const double dx,
                      const double dy, const double ds, const double tilt, const std::string &info) noexcept(false)
    : Element(name, length, angle, dx, dy, ds, tilt, info), k1_(k1), e1_(e1), e2_(e2), h1_(h1), h2_(h2) {
    if (angle == 0.0) {
        throw std::invalid_argument("Angle is zero.");
    }
}

std::pair<egret::util::PlaneStrength, egret::util::PlaneStrength>
egret::Dipole::plane_strengths(const double delta) const noexcept {
    const double curvature = 1.0 / rho();
    util::PlaneStrength strength_x;
    strength_x.k = k1_ + curvature * curvature;
    strength_x.f = curvature * delta;
    strength_x.f_d = curvature;
    util::PlaneStrength strength_y;
    strength_y.k = -k1_;
    return {strength_x, strength_y};
}

egret::util::LinearMagnetMap egret::Dipole::magnet_map(const egret::Vector6d &vec0,
                                                       const Eigen::ArrayXd &s) const noexcept {
    const auto [strength_x, strength_y] = plane_strengths(vec0(egret::IDX_DELTA));
    return util::linear_magnet_map(vec0, s, strength_x, strength_y, 0.0);
}

egret::Matrix6d egret::Dipole::canonical2_local_transfer_matrix(const std::optional<Coordinate> &cood0,
                                                                const double ds) const noexcept(false) {
    (void)ds;
    const egret::Vector6d vec0 = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    const auto [strength_x, strength_y] = plane_strengths(vec0(egret::IDX_DELTA));
    return util::linear_magnet_point(vec0, length_, strength_x, strength_y, 0.0).jacobian;
}

std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Dipole::canonical2_local_transfer_matrix_array(const std::optional<Coordinate> &cood0, const double ds,
                                                      const bool endpoint) const noexcept(false) {
    const egret::Vector6d vec0 = cood0 ? cood0->vector() : egret::Vector6d::Zero().eval();
    const Eigen::ArrayXd s_ary = Element::s_array(ds, endpoint);
    return std::make_tuple(magnet_map(vec0, s_ary).jacobians, s_ary);
}

egret::Vector6d egret::Dipole::canonical2_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    (void)ds;
    const auto [strength_x, strength_y] = plane_strengths(vec0(egret::IDX_DELTA));
    return util::linear_magnet_point(vec0, length_, strength_x, strength_y, 0.0).vector;
}

egret::Matrix6Xd egret::Dipole::canonical2_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                            const bool endpoint) const noexcept(false) {
    return magnet_map(vec0, Element::s_array(ds, endpoint)).vectors;
}

/**
 * @brief Get a partial dipole starting from the specified longitudinal position.
 * @param s Start position along the element (m)
 * @return std::shared_ptr<egret::Element> Shared pointer to the generated partial dipole
 * @throw std::out_of_range If s is outside the range [0, length_]
 */
std::shared_ptr<egret::Element> egret::Dipole::partial_element_from_s(const double s) const noexcept(false) {
    if (s < 0. || s > length_) {
        throw std::out_of_range("s is out of range in this element.");
    }
    const double length = length_ - s;
    const double angle = (length_ == 0.0) ? angle_ : angle_ * length / length_;
    auto elem = std::make_shared<Dipole>(name() + "_part_from_" + std::to_string(s), length, angle, k1_, e1_, e2_, h1_,
                                         h2_, dx_, dy_, ds_ + s, tilt_, info_);
    elem->integration_method_ = integration_method_;
    elem->tracking_method_ = tracking_method_;
    elem->beam_energy_ = beam_energy_;
    return elem;
}

/**
 * @brief Calculate radiation integrals through the dipole.
 * @param cood0 Initial coordinate
 * @param evlp0 Initial envelope
 * @param disp0 Initial dispersion
 * @param ds Maximum step size (m)
 * @return std::tuple<double, double, double, double, double, double> Tuple of radiation integrals I2, I4, I5u, I5v, I4u, I4v
 */
std::tuple<double, double, double, double, double, double>
egret::Dipole::radiation_integrals(const Coordinate &cood0, const Envelope &evlp0, const Dispersion &disp0,
                                   const double ds) const noexcept(false) {
    const double kappa = angle_ / length_;
    const auto &[cood_array, evlp_array, disp_array] = transfer_array(cood0, evlp0, disp0, ds, true);
    const size_t n = evlp_array->size();
    Eigen::Matrix<double, 4, Eigen::Dynamic> dispuv(4, n);
    for (const size_t i : std::views::iota(0u, n)) {
        Eigen::Vector4d disp_vec = disp_array->vector_array().col(i).head<4>();
        if (tracking_method_ == TrackingMethod::GEOMETRIC) {
            // The geometric dispersion is the derivative of (x, x', y, y') with x' = px / (1 + delta): remove the
            // slope of the orbit from the canonical eta_px = (1 + delta) eta_x' + x'.
            const egret::Vector6d vec = cood_array.vector_array().col(i);
            const double scale = 1.0 / (1.0 + vec(egret::IDX_DELTA));
            for (const auto idx : {egret::IDX_PX, egret::IDX_PY}) {
                disp_vec(idx) = (disp_vec(idx) - vec(idx) * scale) * scale;
            }
        }
        dispuv.col(i) = evlp_array->T_matrix(i) * disp_vec;
    }
    const double dz = evlp_array->ds();
    const double kappa2 = kappa * kappa;
    const double kappa3 = kappa2 * kappa;
    const auto tau_array = evlp_array->tau_array(); // ArrayXd
    const auto eta_x_array = disp_array->x_array(); // ArrayXd
    const Eigen::ArrayXd eta_u_array = dispuv.row(0);
    const Eigen::ArrayXd etap_u_array = dispuv.row(1);
    const Eigen::ArrayXd eta_v_array = dispuv.row(2);
    const Eigen::ArrayXd etap_v_array = dispuv.row(3);
    const auto bu_array = evlp_array->bu_array(); // ArrayXd
    const auto au_array = evlp_array->au_array(); // ArrayXd
    const auto gu_array = evlp_array->gu_array(); // ArrayXd
    const auto bv_array = evlp_array->bv_array(); // ArrayXd
    const auto av_array = evlp_array->av_array(); // ArrayXd
    const auto gv_array = evlp_array->gv_array(); // ArrayXd
    const double I2 = length_ * kappa2;
    const double I4 = simpson_integration(eta_x_array * kappa * (kappa2 + 2.0 * k1_), dz);
    const double I4u = simpson_integration(tau_array * eta_u_array * kappa * (kappa2 + 2.0 * k1_), dz);
    const double I4v = I4 - I4u;
    const double I5u = simpson_integration(kappa3 * (bu_array * etap_u_array * etap_u_array +
                                                     2.0 * au_array * eta_u_array * etap_u_array +
                                                     gu_array * eta_u_array * eta_u_array),
                                           dz);
    const double I5v = simpson_integration(kappa3 * (bv_array * etap_v_array * etap_v_array +
                                                     2.0 * av_array * eta_v_array * etap_v_array +
                                                     gv_array * eta_v_array * eta_v_array),
                                           dz);
    return std::make_tuple(I2, I4, I5u, I5v, I4u, I4v);
}

egret::Element::RigorStep egret::Dipole::rigor_exact_map(const egret::Vector6d &vec, const double length,
                                                         const double beta0_sq, const bool want_jacobian) const
    noexcept(false) {
    if (k1_ == 0.0) {
        return rigor_body(vec, length, beta0_sq, want_jacobian);
    }
    const double curvature = rigor_curvature();
    const util::FixedDeltaPlane plane_x{curvature * curvature + k1_, curvature, 0.0};
    const util::FixedDeltaPlane plane_y{-k1_, 0.0, 0.0};
    RigorStep out;
    out.vec = util::fixed_delta_map(vec, length, beta0_sq, plane_x, plane_y);
    if (want_jacobian) {
        out.tmat = util::fixed_delta_jacobian(vec, length, beta0_sq, plane_x, plane_y);
    }
    return out;
}

egret::util::RigorForce egret::Dipole::rigor_field(const double x, const double y) const noexcept(false) {
    util::RigorForce force;
    force.fx = -k1_ * x;
    force.fy = k1_ * y;
    force.gxx = -k1_;
    force.gyy = k1_;
    return force;
}

Eigen::Vector4d egret::Dipole::geometric_map_vector(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    (void)ds;
    const util::GeometricBend bend{length_, angle_, k1_};
    const double delta = geometric(egret::IDX_DELTA);
    return util::geometric_dipole_matrix(bend, length_, delta) * geometric.head<4>() +
           util::geometric_dipole_inhomogeneous_dispersion(bend, length_, delta) * delta;
}

Eigen::Matrix<double, 4, Eigen::Dynamic>
egret::Dipole::geometric_map_vector_array(const egret::Vector6d &geometric, const double ds, const bool endpoint) const
    noexcept(false) {
    const util::GeometricBend bend{length_, angle_, k1_};
    const double delta = geometric(egret::IDX_DELTA);
    const auto s_ary = Element::s_array(ds, endpoint);
    Eigen::Matrix<double, 4, Eigen::Dynamic> out(4, s_ary.size());
    for (const auto i : std::views::iota(Eigen::Index{0}, static_cast<Eigen::Index>(s_ary.size()))) {
        out.col(i) = util::geometric_dipole_matrix(bend, s_ary[i], delta) * geometric.head<4>() +
                     util::geometric_dipole_inhomogeneous_dispersion(bend, s_ary[i], delta) * delta;
    }
    return out;
}

egret::Element::GeometricMatrix egret::Dipole::geometric_local_transfer_matrix(const egret::Vector6d &geometric,
                                                                               const double ds) const noexcept(false) {
    (void)ds;
    const util::GeometricBend bend{length_, angle_, k1_};
    const double delta = geometric(egret::IDX_DELTA);
    GeometricMatrix gm;
    gm.tmat = util::geometric_dipole_matrix(bend, length_, delta);
    gm.disp = util::geometric_dipole_inhomogeneous_dispersion(bend, length_, delta) +
              delta * util::geometric_dipole_inhomogeneous_dispersion_derivative(bend, length_, delta) +
              util::geometric_dipole_matrix_derivative(bend, length_, delta) * geometric.head<4>();
    return gm;
}

std::tuple<std::vector<egret::Element::GeometricMatrix>, Eigen::ArrayXd>
egret::Dipole::geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, const double ds,
                                                     const bool endpoint) const noexcept(false) {
    const util::GeometricBend bend{length_, angle_, k1_};
    const double delta = geometric(egret::IDX_DELTA);
    const auto s_ary = Element::s_array(ds, endpoint);
    std::vector<GeometricMatrix> gm_array;
    gm_array.reserve(s_ary.size());
    for (const double s : s_ary) {
        GeometricMatrix gm;
        gm.tmat = util::geometric_dipole_matrix(bend, s, delta);
        gm.disp = util::geometric_dipole_inhomogeneous_dispersion(bend, s, delta) +
                  delta * util::geometric_dipole_inhomogeneous_dispersion_derivative(bend, s, delta) +
                  util::geometric_dipole_matrix_derivative(bend, s, delta) * geometric.head<4>();
        gm_array.push_back(gm);
    }
    return std::make_tuple(std::move(gm_array), s_ary);
}
