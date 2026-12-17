/**
 * @file element_geometric.cpp
 * @brief Element-level dispatch of the geometric tracking method (the v0.3.3 maps).
 * @author Hirokazu Maesaka
 * @date 2026
 */
// element_geometric.cpp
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

#include <ranges>
#include <stdexcept>
#include <string>

#include "egret/element.hpp"
#include "egret/geometric_util.hpp"

namespace eu = egret::util;

namespace {
    /// Number of transverse components of the geometric map (x, x', y, y')
    constexpr Eigen::Index TRANSVERSE_DIM = 4;

    /// @brief Geometric state after a leaf: the transverse part of the map with z and delta unchanged.
    egret::Vector6d with_transverse(const egret::Vector6d &geometric_in, const Eigen::Vector4d &transverse) {
        egret::Vector6d out = geometric_in;
        out.head<TRANSVERSE_DIM>() = transverse;
        return out;
    }
} // namespace

/// @brief Geometric map of a leaf element. Leaf subclasses override it.
Eigen::Vector4d egret::Element::geometric_map_vector(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    (void)geometric;
    (void)ds;
    throw std::runtime_error("Element::map_vector: the geometric tracking method is not implemented for " + name_ +
                             " yet.");
}

/// @brief Geometric map array of a leaf element. Leaf subclasses override it.
Eigen::Matrix<double, 4, Eigen::Dynamic>
egret::Element::geometric_map_vector_array(const egret::Vector6d &geometric, const double ds, const bool endpoint) const
    noexcept(false) {
    (void)geometric;
    (void)ds;
    (void)endpoint;
    throw std::runtime_error("Element::map_vector_array: the geometric tracking method is not implemented for " +
                             name_ + " yet.");
}

/// @brief Geometric transfer matrix of a leaf element. Leaf subclasses override it.
egret::Element::GeometricMatrix egret::Element::geometric_local_transfer_matrix(const egret::Vector6d &geometric,
                                                                                const double ds) const noexcept(false) {
    (void)geometric;
    (void)ds;
    throw std::runtime_error("Element::local_transfer_matrix: the geometric tracking method is not implemented for " +
                             name_ + " yet.");
}

/// @brief Geometric transfer matrix array of a leaf element. Leaf subclasses override it.
std::tuple<std::vector<egret::Element::GeometricMatrix>, Eigen::ArrayXd>
egret::Element::geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, const double ds,
                                                      const bool endpoint) const noexcept(false) {
    (void)geometric;
    (void)ds;
    (void)endpoint;
    throw std::runtime_error(
        "Element::local_transfer_matrix_array: the geometric tracking method is not implemented for " + name_ +
        " yet.");
}

/**
 * @brief Canonical map of a leaf for the geometric tracking method.
 * @param vec0 Initial canonical vector
 * @param ds Maximum step size
 * @return Canonical vector at the end of the element. z and delta are unchanged.
 */
egret::Vector6d egret::Element::geometric_canonical_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    const egret::Vector6d geometric = eu::to_geometric(vec0);
    return eu::to_canonical(with_transverse(geometric, geometric_map_vector(geometric, ds)));
}

/**
 * @brief Canonical map array of a leaf for the geometric tracking method.
 * @param vec0 Initial canonical vector
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return 6 x N canonical vectors
 */
egret::Matrix6Xd egret::Element::geometric_canonical_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                                      const bool endpoint) const noexcept(false) {
    const egret::Vector6d geometric = eu::to_geometric(vec0);
    const auto transverse = geometric_map_vector_array(geometric, ds, endpoint); // 4 x N
    egret::Matrix6Xd out(egret::STATE_DIM, transverse.cols());
    for (const auto i : std::views::iota(Eigen::Index{0}, transverse.cols())) {
        out.col(i) = eu::to_canonical(with_transverse(geometric, transverse.col(i)));
    }
    return out;
}

/**
 * @brief Element-frame canonical Jacobian of a leaf for the geometric tracking method.
 * @param cood_local Initial coordinate in the element frame (zero if omitted)
 * @param ds Maximum step size
 * @return 6 x 6 Jacobian d c_out / d c_in
 */
egret::Matrix6d egret::Element::geometric_canonical_local_transfer_matrix(const std::optional<Coordinate> &cood_local,
                                                                          const double ds) const noexcept(false) {
    const egret::Vector6d geometric =
        eu::to_geometric(cood_local ? cood_local->vector() : egret::Vector6d::Zero().eval());
    const GeometricMatrix gm = geometric_local_transfer_matrix(geometric, ds);
    const egret::Vector6d geometric_out = with_transverse(geometric, geometric_map_vector(geometric, ds));
    return eu::geometric_jacobian_to_canonical(eu::geometric_jacobian(gm.tmat, gm.disp), geometric, geometric_out);
}

/**
 * @brief Element-frame canonical Jacobians along a leaf for the geometric tracking method.
 * @param cood_local Initial coordinate in the element frame (zero if omitted)
 * @param ds Maximum step size
 * @param endpoint Whether to include the endpoint
 * @return Jacobians and positions
 */
std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Element::geometric_canonical_local_transfer_matrix_array(const std::optional<Coordinate> &cood_local,
                                                                const double ds, const bool endpoint) const
    noexcept(false) {
    const egret::Vector6d geometric =
        eu::to_geometric(cood_local ? cood_local->vector() : egret::Vector6d::Zero().eval());
    const auto [gm_array, s_ary] = geometric_local_transfer_matrix_array(geometric, ds, endpoint);
    const auto transverse = geometric_map_vector_array(geometric, ds, endpoint); // 4 x N
    std::vector<egret::Matrix6d> M_array;
    M_array.reserve(gm_array.size());
    for (const auto i : std::views::iota(std::size_t{0}, gm_array.size())) {
        const egret::Vector6d geometric_out = with_transverse(geometric, transverse.col(static_cast<Eigen::Index>(i)));
        M_array.push_back(eu::geometric_jacobian_to_canonical(
            eu::geometric_jacobian(gm_array[i].tmat, gm_array[i].disp), geometric, geometric_out));
    }
    return std::make_tuple(std::move(M_array), s_ary);
}
