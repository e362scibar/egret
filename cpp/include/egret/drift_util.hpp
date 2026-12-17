/**
 * @file drift_util.hpp
 * @brief Shared drift helper utilities.
 * @author Hirokazu Maesaka
 * @date 2025
 */
// drift_util.hpp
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

#include "egret/coordinate.hpp"
#include "egret/coordinatearray.hpp"
#include "egret/dispersion.hpp"
#include "egret/dispersionarray.hpp"
#include "egret/envelope.hpp"
#include "egret/envelopearray.hpp"
#include "egret/state.hpp"
#include <cmath>
#include <ranges>

namespace egret::util {

    /**
 * @brief Exact drift map in canonical variables (strict second-order Hamiltonian H = (px^2 + py^2) / 2).
 * @param vec Canonical vector (x, px, y, py, z, delta).
 * @param length Drift length [m].
 * @param geometric If true, use the geometric drift x += L px / (1 + delta) instead.
 * @return Canonical vector after the drift.
 */
    inline egret::Vector6d drift_map(const egret::Vector6d &vec, const double length, const bool geometric = false) {
        egret::Vector6d out = vec;
        // The geometric drift advances the position by the slope x' = px / (1 + delta)
        const double slope_scale = geometric ? 1.0 / (1.0 + vec(egret::IDX_DELTA)) : 1.0;
        out(egret::IDX_X) += length * slope_scale * vec(egret::IDX_PX);
        out(egret::IDX_Y) += length * slope_scale * vec(egret::IDX_PY);
        return out;
    }

    /**
 * @brief Jacobian of the drift map at the given canonical vector.
 * @param vec Canonical vector (x, px, y, py, z, delta).
 * @param length Drift length [m].
 * @param geometric If true, differentiate the geometric drift map.
 * @return 6 x 6 Jacobian.
 */
    inline egret::Matrix6d drift_matrix(const egret::Vector6d &vec, const double length, const bool geometric = false) {
        egret::Matrix6d M = egret::Matrix6d::Identity();
        if (!geometric) {
            // the strict second-order drift map is linear and does not depend on the vector
            M(egret::IDX_X, egret::IDX_PX) = length;
            M(egret::IDX_Y, egret::IDX_PY) = length;
            return M;
        }
        const double inv_scale = 1.0 / (1.0 + vec(egret::IDX_DELTA));
        M(egret::IDX_X, egret::IDX_PX) = length * inv_scale;
        M(egret::IDX_Y, egret::IDX_PY) = length * inv_scale;
        M(egret::IDX_X, egret::IDX_DELTA) = -length * vec(egret::IDX_PX) * inv_scale * inv_scale;
        M(egret::IDX_Y, egret::IDX_DELTA) = -length * vec(egret::IDX_PY) * inv_scale * inv_scale;
        return M;
    }

    /**
 * @brief Propagate a dispersion vector: M[:, :5] * disp[:5] + M[:, 5]. The delta entry stays zero.
 * @param M 6 x 6 transfer matrix.
 * @param disp_vec Dispersion vector.
 * @return Propagated dispersion vector.
 */
    inline egret::Vector6d propagate_dispersion(const egret::Matrix6d &M, const egret::Vector6d &disp_vec) {
        egret::Vector6d out =
            M.leftCols<egret::IDX_DELTA>() * disp_vec.head<egret::IDX_DELTA>() + M.col(egret::IDX_DELTA);
        out(egret::IDX_DELTA) = 0.0;
        return out;
    }

    /**
 * @brief Additive dispersion vector of a transfer matrix (its delta column with the delta entry set to zero).
 * @param M 6 x 6 transfer matrix.
 * @return Additive dispersion vector.
 */
    inline egret::Vector6d additive_dispersion(const egret::Matrix6d &M) {
        egret::Vector6d out = M.col(egret::IDX_DELTA);
        out(egret::IDX_DELTA) = 0.0;
        return out;
    }

    inline egret::Coordinate drift_coordinate(const egret::Coordinate &cood, const double length,
                                              const bool geometric = false) {
        if (length == 0.0) {
            return cood;
        }
        return egret::Coordinate(drift_map(cood.vector(), length, geometric), cood.s());
    }

    inline egret::CoordinateArray drift_coordinate_array(const egret::CoordinateArray &cood_array, const double length,
                                                         const bool geometric = false) {
        if (length == 0.0) {
            return cood_array;
        }
        egret::Matrix6Xd vec_array = cood_array.vector_array();
        for (const auto i : std::views::iota(0, static_cast<int>(vec_array.cols()))) {
            vec_array.col(i) = drift_map(cood_array.vector_array().col(i), length, geometric);
        }
        return egret::CoordinateArray(vec_array, cood_array.s_array());
    }

    /// @brief Propagate a dispersion through a drift that starts at the given coordinate.
    inline egret::Dispersion drift_dispersion(const egret::Dispersion &disp, const double length,
                                              const egret::Coordinate &cood, const bool geometric = false) {
        if (length == 0.0) {
            return disp;
        }
        return egret::Dispersion(propagate_dispersion(drift_matrix(cood.vector(), length, geometric), disp.vector()),
                                 disp.s());
    }

    /// @brief Propagate a dispersion array through a drift that starts at the given coordinates.
    inline egret::DispersionArray drift_dispersion_array(const egret::DispersionArray &disp_array, const double length,
                                                         const egret::CoordinateArray &cood_array,
                                                         const bool geometric = false) {
        if (length == 0.0) {
            return disp_array;
        }
        egret::Matrix6Xd vec_array = disp_array.vector_array();
        for (const auto i : std::views::iota(0, static_cast<int>(vec_array.cols()))) {
            vec_array.col(i) = propagate_dispersion(drift_matrix(cood_array.vector_array().col(i), length, geometric),
                                                    disp_array.vector_array().col(i));
        }
        return egret::DispersionArray(vec_array, disp_array.s_array());
    }

    /// @brief Propagate an envelope through a drift that starts at the given coordinate (effective length L/(1+delta)).
    inline egret::Envelope drift_envelope(const egret::Envelope &evlp, const double length,
                                          const egret::Coordinate &cood, const bool geometric = false) {
        if (length == 0.0) {
            return evlp;
        }
        const Eigen::Matrix4d M4 = drift_matrix(cood.vector(), length, geometric).topLeftCorner<4, 4>();
        const double leff = M4(0, 1);
        Eigen::Matrix2d M2 = Eigen::Matrix2d::Identity();
        M2(0, 1) = leff;
        Eigen::Matrix2d M2m = Eigen::Matrix2d::Identity();
        M2m(0, 1) = -leff;
        const Eigen::Matrix4d cov = M4 * evlp.cov() * M4.transpose();
        const Eigen::Matrix2d T = M2 * evlp.T() * M2m;
        const double psix = evlp.psix() + std::atan2(leff, evlp.bu() - evlp.au() * leff);
        const double psiy = evlp.psiy() + std::atan2(leff, evlp.bv() - evlp.av() * leff);
        return egret::Envelope(cov, evlp.s(), T, psix, psiy);
    }

    /// @brief Propagate an envelope array through a drift that starts at the given coordinates.
    inline egret::EnvelopeArray drift_envelope_array(const egret::EnvelopeArray &evlp_array, const double length,
                                                     const egret::CoordinateArray &cood_array,
                                                     const bool geometric = false) {
        if (length == 0.0) {
            return evlp_array;
        }
        auto cov_array = evlp_array.cov_array();
        auto T_array = evlp_array.T_array();
        auto psix_array = evlp_array.psix_array();
        auto psiy_array = evlp_array.psiy_array();
        const auto bu_array = evlp_array.bu_array();
        const auto au_array = evlp_array.au_array();
        const auto bv_array = evlp_array.bv_array();
        const auto av_array = evlp_array.av_array();
        const size_t n = cov_array.size();
        for (const size_t i : std::views::iota(0u, n)) {
            const Eigen::Matrix4d M4 =
                drift_matrix(cood_array.vector_array().col(i), length, geometric).topLeftCorner<4, 4>();
            const double leff = M4(0, 1);
            Eigen::Matrix2d M2 = Eigen::Matrix2d::Identity();
            M2(0, 1) = leff;
            Eigen::Matrix2d M2m = Eigen::Matrix2d::Identity();
            M2m(0, 1) = -leff;
            cov_array[i] = M4 * cov_array[i] * M4.transpose();
            if (i < T_array.size()) {
                T_array[i] = M2 * T_array[i] * M2m;
            }
            psix_array(i) += std::atan2(leff, bu_array(i) - au_array(i) * leff);
            psiy_array(i) += std::atan2(leff, bv_array(i) - av_array(i) * leff);
        }
        return egret::EnvelopeArray(cov_array, evlp_array.s_array(), T_array, psix_array, psiy_array);
    }
} // namespace egret::util
