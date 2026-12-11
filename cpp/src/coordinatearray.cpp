/**
 * @file coordinatearray.cpp
 * @brief Implementation of CoordinateArray
 * @author Hirokazu Maesaka
 * @date 2025
 */
// coordinatearray.cpp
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

#include "egret/coordinatearray.hpp"

#include <algorithm>
#include <stdexcept>

egret::CoordinateArray::CoordinateArray(const egret::Matrix6Xd &vector_array,
                                        const Eigen::ArrayXd &s_array) noexcept(false)
    : BaseArray(s_array), vector_array_(vector_array) {
    if (s_array_.size() != vector_array_.cols()) {
        throw std::invalid_argument("Size of s_array does not match number of columns in vector_array");
    }
    if (!std::is_sorted(s_array_.data(), s_array_.data() + s_array_.size())) {
        throw std::invalid_argument("s_array must be non-decreasing");
    }
}

void egret::CoordinateArray::vector_array(const egret::Matrix6Xd &vector_array) noexcept(false) {
    check_length(vector_array.cols(), "vector_array");
    vector_array_ = vector_array;
}

void egret::CoordinateArray::x_array(const Eigen::ArrayXd &x_array) noexcept(false) {
    check_length(x_array.size(), "x_array");
    vector_array_.row(0) = x_array.transpose();
}

void egret::CoordinateArray::px_array(const Eigen::ArrayXd &px_array) noexcept(false) {
    check_length(px_array.size(), "px_array");
    vector_array_.row(1) = px_array.transpose();
}

void egret::CoordinateArray::y_array(const Eigen::ArrayXd &y_array) noexcept(false) {
    check_length(y_array.size(), "y_array");
    vector_array_.row(2) = y_array.transpose();
}

void egret::CoordinateArray::py_array(const Eigen::ArrayXd &py_array) noexcept(false) {
    check_length(py_array.size(), "py_array");
    vector_array_.row(3) = py_array.transpose();
}

void egret::CoordinateArray::z_array(const Eigen::ArrayXd &z_array) noexcept(false) {
    check_length(z_array.size(), "z_array");
    vector_array_.row(4) = z_array.transpose();
}

void egret::CoordinateArray::delta_array(const Eigen::ArrayXd &delta_array) noexcept(false) {
    check_length(delta_array.size(), "delta_array");
    vector_array_.row(5) = delta_array.transpose();
}

void egret::CoordinateArray::xp_array(const Eigen::ArrayXd &xp_array) noexcept(false) {
    check_length(xp_array.size(), "xp_array");
    vector_array_.row(1) = (xp_array * (1.0 + vector_array_.row(5).transpose().array())).transpose();
}

void egret::CoordinateArray::yp_array(const Eigen::ArrayXd &yp_array) noexcept(false) {
    check_length(yp_array.size(), "yp_array");
    vector_array_.row(3) = (yp_array * (1.0 + vector_array_.row(5).transpose().array())).transpose();
}

void egret::CoordinateArray::append(const CoordinateArray &other) noexcept(false) {
    const auto n = vector_array_.cols() + other.vector_array_.cols();
    egret::Matrix6Xd new_vector_array(egret::STATE_DIM, n);
    new_vector_array << vector_array_, other.vector_array_;
    vector_array_.swap(new_vector_array);
    Eigen::ArrayXd new_s_array(n);
    new_s_array << s_array_, other.s_array_;
    s_array_.swap(new_s_array);
}

egret::Coordinate egret::CoordinateArray::from_s(const double s) const noexcept(false) {
    if (s_array_.size() < 2) {
        throw std::invalid_argument("CoordinateArray must contain at least two points for interpolation");
    }
    // Same interval selection (including tolerance and clamping) as the Python reference
    const size_t idx = index_from_s(s);
    const double s0 = s_array_[idx];
    const double s1 = s_array_[idx + 1];
    const double ds = s1 - s0;
    if (ds == 0.0) {
        return Coordinate(0.5 * (vector_array_.col(idx) + vector_array_.col(idx + 1)), s);
    }
    const double a0 = (s1 - s) / ds;
    const double a1 = (s - s0) / ds;
    return Coordinate(a0 * vector_array_.col(idx) + a1 * vector_array_.col(idx + 1), s);
}
