/**
 * @file coordinatearray.hpp
 * @brief Class representing an array of particle coordinates in 6D phase space
 * @author Hirokazu Maesaka
 * @date 2025
 */
// coordinatearray.hpp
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

#include "egret/coordinate.hpp"
#include "egret/basearray.hpp"
#include "egret/state.hpp"

namespace egret {
    class CoordinateArray;
}

/**
 * @brief Array of coordinates (6 x N matrix of canonical vectors).
 */
class egret::CoordinateArray : public egret::BaseArray {
protected:
    //! 6 x N matrix of vectors (x, px, y, py, z, delta)
    egret::Matrix6Xd vector_array_;

public:
    /**
     * @brief Construct the array.
     * @param vector_array 6 x N matrix of vectors
     * @param s_array Longitudinal positions (N)
     * @throws std::invalid_argument if sizes are inconsistent or s_array is not non-decreasing.
     */
    CoordinateArray(const egret::Matrix6Xd &vector_array, const Eigen::ArrayXd &s_array) noexcept(false);
    virtual ~CoordinateArray() = default;

    /// @brief Get the number of elements.
    size_t size() const {
        return vector_array_.cols();
    }
    /// @brief Get the 6 x N matrix of vectors.
    const egret::Matrix6Xd &vector_array() const {
        return vector_array_;
    }
    /// @brief Get the array of x position [m].
    Eigen::ArrayXd x_array() const {
        return vector_array_.row(0).array();
    }
    /// @brief Get the array of canonical momentum px/P0.
    Eigen::ArrayXd px_array() const {
        return vector_array_.row(1).array();
    }
    /// @brief Get the array of y position [m].
    Eigen::ArrayXd y_array() const {
        return vector_array_.row(2).array();
    }
    /// @brief Get the array of canonical momentum py/P0.
    Eigen::ArrayXd py_array() const {
        return vector_array_.row(3).array();
    }
    /// @brief Get the array of longitudinal displacement z [m].
    Eigen::ArrayXd z_array() const {
        return vector_array_.row(4).array();
    }
    /// @brief Get the array of canonical energy deviation delta.
    Eigen::ArrayXd delta_array() const {
        return vector_array_.row(5).array();
    }
    /// @brief Get the array of x' = px/(1+delta) [rad].
    Eigen::ArrayXd xp_array() const {
        return vector_array_.row(1).array() / (1.0 + vector_array_.row(5).array());
    }
    /// @brief Get the array of y' = py/(1+delta) [rad].
    Eigen::ArrayXd yp_array() const {
        return vector_array_.row(3).array() / (1.0 + vector_array_.row(5).array());
    }

    /**
     * @brief Set the 6 x N matrix of vectors.
     * @throws std::invalid_argument if the number of columns does not match s_array.
     */
    void vector_array(const egret::Matrix6Xd &vector_array) noexcept(false);
    /// @brief Set the array of x position [m]. @throws std::invalid_argument if the length does not match s_array.
    void x_array(const Eigen::ArrayXd &x_array) noexcept(false);
    /// @brief Set the array of canonical momentum px/P0. @throws std::invalid_argument if the length does not match s_array.
    void px_array(const Eigen::ArrayXd &px_array) noexcept(false);
    /// @brief Set the array of y position [m]. @throws std::invalid_argument if the length does not match s_array.
    void y_array(const Eigen::ArrayXd &y_array) noexcept(false);
    /// @brief Set the array of canonical momentum py/P0. @throws std::invalid_argument if the length does not match s_array.
    void py_array(const Eigen::ArrayXd &py_array) noexcept(false);
    /// @brief Set the array of longitudinal displacement z [m]. @throws std::invalid_argument if the length does not match s_array.
    void z_array(const Eigen::ArrayXd &z_array) noexcept(false);
    /// @brief Set the array of canonical energy deviation delta. @throws std::invalid_argument if the length does not match s_array.
    void delta_array(const Eigen::ArrayXd &delta_array) noexcept(false);
    /// @brief Set the array of x' = px/(1+delta) [rad] using the current delta. @throws std::invalid_argument if the length does not match s_array.
    void xp_array(const Eigen::ArrayXd &xp_array) noexcept(false);
    /// @brief Set the array of y' = py/(1+delta) [rad] using the current delta. @throws std::invalid_argument if the length does not match s_array.
    void yp_array(const Eigen::ArrayXd &yp_array) noexcept(false);

    /// @brief Append another array to this one.
    void append(const CoordinateArray &other) noexcept(false);
    /// @brief Get the Coordinate at s by linear interpolation.
    /// @throws std::invalid_argument if fewer than two points or s is out of range.
    Coordinate from_s(double s) const noexcept(false);
};
