/**
 * @file geometric_util.cpp
 * @brief Conversions between canonical and geometric coordinates for the geometric tracking method.
 * @author Hirokazu Maesaka
 * @date 2026
 */
// geometric_util.cpp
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

#include "egret/geometric_util.hpp"

egret::Vector6d egret::util::to_geometric(const egret::Vector6d &canonical) {
    egret::Vector6d out = canonical;
    const double scale = 1.0 + canonical(egret::IDX_DELTA);
    out(egret::IDX_PX) = canonical(egret::IDX_PX) / scale;
    out(egret::IDX_PY) = canonical(egret::IDX_PY) / scale;
    return out;
}

egret::Vector6d egret::util::to_canonical(const egret::Vector6d &geometric) {
    egret::Vector6d out = geometric;
    const double scale = 1.0 + geometric(egret::IDX_DELTA);
    out(egret::IDX_PX) = geometric(egret::IDX_PX) * scale;
    out(egret::IDX_PY) = geometric(egret::IDX_PY) * scale;
    return out;
}

egret::Matrix6d egret::util::geometric_jacobian(const Eigen::Matrix4d &tmat, const Eigen::Vector4d &disp) {
    egret::Matrix6d jac = egret::Matrix6d::Identity();
    jac.topLeftCorner<4, 4>() = tmat;
    jac.block<4, 1>(0, egret::IDX_DELTA) = disp;
    return jac;
}

egret::Matrix6d egret::util::geometric_jacobian_to_canonical(const egret::Matrix6d &jac_geometric,
                                                             const egret::Vector6d &geometric_in,
                                                             const egret::Vector6d &geometric_out) {
    const double scale_in = 1.0 + geometric_in(egret::IDX_DELTA);
    const double scale_out = 1.0 + geometric_out(egret::IDX_DELTA);
    // S = dc/dg at the exit: diag(1, 1 + delta, 1, 1 + delta, 1, 1) plus the delta column (0, x', 0, y', 0, 0)
    egret::Matrix6d s_out = egret::Matrix6d::Identity();
    s_out(egret::IDX_PX, egret::IDX_PX) = scale_out;
    s_out(egret::IDX_PY, egret::IDX_PY) = scale_out;
    s_out(egret::IDX_PX, egret::IDX_DELTA) = geometric_out(egret::IDX_PX);
    s_out(egret::IDX_PY, egret::IDX_DELTA) = geometric_out(egret::IDX_PY);
    // S^-1 = dg/dc at the entrance: diag(1, 1 / (1 + delta), ...) plus the delta column (0, -x' / (1 + delta), ...)
    egret::Matrix6d s_in_inv = egret::Matrix6d::Identity();
    s_in_inv(egret::IDX_PX, egret::IDX_PX) = 1.0 / scale_in;
    s_in_inv(egret::IDX_PY, egret::IDX_PY) = 1.0 / scale_in;
    s_in_inv(egret::IDX_PX, egret::IDX_DELTA) = -geometric_in(egret::IDX_PX) / scale_in;
    s_in_inv(egret::IDX_PY, egret::IDX_DELTA) = -geometric_in(egret::IDX_PY) / scale_in;
    return s_out * jac_geometric * s_in_inv;
}
