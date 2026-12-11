/**
 * @file coordinate.hpp
 * @brief Class representing a particle coordinate in 6D phase space
 * @author Hirokazu Maesaka
 * @date 2025
 */
// coordinate.hpp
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

#include "egret/state.hpp"

namespace egret {
    class Coordinate;
}

/**
 * @brief Class representing a particle coordinate in canonical 6D phase space (x, px, y, py, z, delta).
 */
class egret::Coordinate {
protected:
    //! 6D vector (x, px, y, py, z, delta)
    egret::Vector6d vector_;
    //! Longitudinal position s along the reference orbit
    double s_;

public:
    /**
     * @brief Construct the object.
     * @param vector 6D vector (x, px, y, py, z, delta)
     * @param s Longitudinal position
     */
    explicit Coordinate(const egret::Vector6d &vector = egret::Vector6d::Zero(), const double s = 0.0)
        : vector_(vector), s_(s) {
    }
    virtual ~Coordinate() = default;

    /// @brief Get the 6D vector.
    const egret::Vector6d &vector() const {
        return vector_;
    }
    /// @brief Get the longitudinal position s.
    double s() const {
        return s_;
    }
    /// @brief Get x position [m].
    double x() const {
        return vector_(0);
    }
    /// @brief Get canonical momentum px/P0.
    double px() const {
        return vector_(1);
    }
    /// @brief Get y position [m].
    double y() const {
        return vector_(2);
    }
    /// @brief Get canonical momentum py/P0.
    double py() const {
        return vector_(3);
    }
    /// @brief Get longitudinal displacement z [m].
    double z() const {
        return vector_(4);
    }
    /// @brief Get canonical energy deviation delta.
    double delta() const {
        return vector_(5);
    }
    /// @brief Get x' = px/(1+delta) [rad].
    double xp() const {
        return vector_(1) / (1.0 + vector_(5));
    }
    /// @brief Get y' = py/(1+delta) [rad].
    double yp() const {
        return vector_(3) / (1.0 + vector_(5));
    }

    /// @brief Set the 6D vector.
    void vector(const egret::Vector6d &vector) {
        vector_ = vector;
    }
    /// @brief Set the longitudinal position s.
    void s(const double s) {
        s_ = s;
    }
    /// @brief Set x position [m].
    void x(const double x) {
        vector_(0) = x;
    }
    /// @brief Set canonical momentum px/P0.
    void px(const double px) {
        vector_(1) = px;
    }
    /// @brief Set y position [m].
    void y(const double y) {
        vector_(2) = y;
    }
    /// @brief Set canonical momentum py/P0.
    void py(const double py) {
        vector_(3) = py;
    }
    /// @brief Set longitudinal displacement z [m].
    void z(const double z) {
        vector_(4) = z;
    }
    /// @brief Set canonical energy deviation delta.
    void delta(const double delta) {
        vector_(5) = delta;
    }
    /// @brief Set x' = px/(1+delta) [rad] using the current delta.
    void xp(const double xp) {
        vector_(1) = xp * (1.0 + vector_(5));
    }
    /// @brief Set y' = py/(1+delta) [rad] using the current delta.
    void yp(const double yp) {
        vector_(3) = yp * (1.0 + vector_(5));
    }
};
