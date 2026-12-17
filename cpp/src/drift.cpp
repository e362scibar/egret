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

egret::Vector6d egret::Drift::canonical2_map_vector(const egret::Vector6d &vec0, const double ds) const
    noexcept(false) {
    (void)ds;
    return eu::drift_map(vec0, length_);
}

egret::Matrix6Xd egret::Drift::canonical2_map_vector_array(const egret::Vector6d &vec0, const double ds,
                                                           const bool endpoint) const noexcept(false) {
    const auto s_ary = s_array(length_, ds, endpoint);
    egret::Matrix6Xd out(egret::STATE_DIM, s_ary.size());
    for (const size_t i : std::views::iota(0u, static_cast<size_t>(s_ary.size()))) {
        out.col(static_cast<Eigen::Index>(i)) = eu::drift_map(vec0, s_ary[static_cast<Eigen::Index>(i)]);
    }
    return out;
}

namespace {
    /// @brief Drift of (x, x', y, y') over a length.
    Eigen::Vector4d geometric_drift(const egret::Vector6d &geometric, const double length) {
        Eigen::Vector4d out = geometric.head<4>();
        out(egret::IDX_X) += length * geometric(egret::IDX_PX);
        out(egret::IDX_PX) = geometric(egret::IDX_PX);
        out(egret::IDX_Y) += length * geometric(egret::IDX_PY);
        out(egret::IDX_PY) = geometric(egret::IDX_PY);
        return out;
    }

    /// @brief 4 x 4 drift matrix of (x, x', y, y').
    Eigen::Matrix4d geometric_drift_matrix(const double length) {
        Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
        M(egret::IDX_X, egret::IDX_PX) = length;
        M(egret::IDX_Y, egret::IDX_PY) = length;
        return M;
    }
} // namespace

Eigen::Vector4d egret::Drift::geometric_map_vector(const egret::Vector6d &geometric, const double ds) const
    noexcept(false) {
    (void)ds;
    return geometric_drift(geometric, length_);
}

Eigen::Matrix<double, 4, Eigen::Dynamic>
egret::Drift::geometric_map_vector_array(const egret::Vector6d &geometric, const double ds, const bool endpoint) const
    noexcept(false) {
    const auto s_ary = s_array(length_, ds, endpoint);
    Eigen::Matrix<double, 4, Eigen::Dynamic> out(4, s_ary.size());
    for (const auto i : std::views::iota(Eigen::Index{0}, static_cast<Eigen::Index>(s_ary.size()))) {
        out.col(i) = geometric_drift(geometric, s_ary[i]);
    }
    return out;
}

egret::Element::GeometricMatrix egret::Drift::geometric_local_transfer_matrix(const egret::Vector6d &geometric,
                                                                              const double ds) const noexcept(false) {
    (void)geometric;
    (void)ds;
    GeometricMatrix gm;
    gm.tmat = geometric_drift_matrix(length_);
    return gm;
}

std::tuple<std::vector<egret::Element::GeometricMatrix>, Eigen::ArrayXd>
egret::Drift::geometric_local_transfer_matrix_array(const egret::Vector6d &geometric, const double ds,
                                                    const bool endpoint) const noexcept(false) {
    (void)geometric;
    const auto s_ary = s_array(length_, ds, endpoint);
    std::vector<GeometricMatrix> gm_array;
    gm_array.reserve(s_ary.size());
    for (const double s : s_ary) {
        GeometricMatrix gm;
        gm.tmat = geometric_drift_matrix(s);
        gm_array.push_back(gm);
    }
    return std::make_tuple(std::move(gm_array), s_ary);
}
