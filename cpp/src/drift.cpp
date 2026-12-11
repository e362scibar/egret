/**
 * @file drift.cpp
 * @brief Drift element class implementation
 * @author Hirokazu Maesaka
 * @date 2025
 */
// drift.cpp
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

#include "egret/drift.hpp"
#include "egret/drift_util.hpp"
#include <ranges>

namespace eu = egret::util;

egret::Matrix6d egret::Drift::transfer_matrix(const double length, const egret::Vector6d &vec0) noexcept(false) {
    return eu::drift_matrix(vec0, length);
}

std::tuple<std::vector<egret::Matrix6d>, Eigen::ArrayXd>
egret::Drift::transfer_matrix_array(const double length, const double ds, const bool endpoint,
                                    const egret::Vector6d &vec0) noexcept(false) {
    const auto s_ary = s_array(length, ds, endpoint);
    std::vector<egret::Matrix6d> M_array;
    M_array.reserve(s_ary.size());
    for (const double s : s_ary) {
        M_array.push_back(eu::drift_matrix(vec0, s));
    }
    return std::make_tuple(M_array, s_ary);
}

egret::Vector6d egret::Drift::map_vector(const egret::Vector6d &vec0, const double ds,
                                         const IntegrationMethod method) const noexcept(false) {
    (void)ds;
    (void)method;
    return eu::drift_map(vec0, length_);
}

egret::Matrix6Xd egret::Drift::map_vector_array(const egret::Vector6d &vec0, const double ds, const bool endpoint,
                                                const IntegrationMethod method) const noexcept(false) {
    (void)method;
    const auto s_ary = s_array(length_, ds, endpoint);
    egret::Matrix6Xd out(egret::STATE_DIM, s_ary.size());
    for (const size_t i : std::views::iota(0u, static_cast<size_t>(s_ary.size()))) {
        out.col(static_cast<Eigen::Index>(i)) = eu::drift_map(vec0, s_ary[static_cast<Eigen::Index>(i)]);
    }
    return out;
}
