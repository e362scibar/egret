/**
 * @file dispersion.hpp
 * @brief Class representing an energy dispersion in 6D phase space
 * @author Hirokazu Maesaka
 * @date 2025
 */
// dispersion.hpp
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
    class Dispersion;
}

/**
 * @brief Class representing an energy dispersion in canonical 6D phase space (x, px, y, py, z, delta).
 */
class egret::Dispersion {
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
    explicit Dispersion(const egret::Vector6d &vector = egret::Vector6d::Zero(), const double s = 0.0)
        : vector_(vector), s_(s) {
    }
    virtual ~Dispersion() = default;

    /// @brief Get the 6D vector.
    const egret::Vector6d &vector() const {
        return vector_;
    }
    /// @brief Get the longitudinal position s.
    double s() const {
        return s_;
    }
    /// @brief Get horizontal dispersion [m].
    double x() const {
        return vector_(0);
    }
    /// @brief Get horizontal momentum dispersion.
    double px() const {
        return vector_(1);
    }
    /// @brief Get vertical dispersion [m].
    double y() const {
        return vector_(2);
    }
    /// @brief Get vertical momentum dispersion.
    double py() const {
        return vector_(3);
    }
    /// @brief Get longitudinal dispersion [m].
    double z() const {
        return vector_(4);
    }
    /// @brief Get energy deviation derivative.
    double delta() const {
        return vector_(5);
    }

    /// @brief Set the 6D vector.
    void vector(const egret::Vector6d &vector) {
        vector_ = vector;
    }
    /// @brief Set the longitudinal position s.
    void s(const double s) {
        s_ = s;
    }
    /// @brief Set horizontal dispersion [m].
    void x(const double x) {
        vector_(0) = x;
    }
    /// @brief Set horizontal momentum dispersion.
    void px(const double px) {
        vector_(1) = px;
    }
    /// @brief Set vertical dispersion [m].
    void y(const double y) {
        vector_(2) = y;
    }
    /// @brief Set vertical momentum dispersion.
    void py(const double py) {
        vector_(3) = py;
    }
    /// @brief Set longitudinal dispersion [m].
    void z(const double z) {
        vector_(4) = z;
    }
    /// @brief Set energy deviation derivative.
    void delta(const double delta) {
        vector_(5) = delta;
    }
};
