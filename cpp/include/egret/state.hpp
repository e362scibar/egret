/**
 * @file state.hpp
 * @brief Dimension constants and Eigen aliases for the canonical 6D phase space
 * @author Hirokazu Maesaka
 * @date 2025
 */
// state.hpp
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

#include <Eigen/Dense>

namespace egret {
    //! Dimension of the canonical phase space (x, px, y, py, z, delta)
    inline constexpr int STATE_DIM = 6;
    //! Indices of the canonical phase-space components
    inline constexpr int IDX_X = 0;
    inline constexpr int IDX_PX = 1;
    inline constexpr int IDX_Y = 2;
    inline constexpr int IDX_PY = 3;
    inline constexpr int IDX_Z = 4;
    inline constexpr int IDX_DELTA = 5;

    //! 6D phase-space vector
    using Vector6d = Eigen::Matrix<double, STATE_DIM, 1>;
    //! 6 x 6 matrix
    using Matrix6d = Eigen::Matrix<double, STATE_DIM, STATE_DIM>;
    //! 6 x N matrix of phase-space vectors
    using Matrix6Xd = Eigen::Matrix<double, STATE_DIM, Eigen::Dynamic>;
}
