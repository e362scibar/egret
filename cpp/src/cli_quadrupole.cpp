// cli_quadrupole.cpp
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

#include <iostream>
#include <Eigen/Dense>
#include "egret/quadrupole.hpp"
#include "egret/drift.hpp"

namespace {

    /// Number of printed rows and columns (the transverse block of the 6x6 transfer matrix)
    constexpr int PRINT_DIM = 4;

    /// @brief Print the transverse 4x4 block of a transfer matrix as rows.
    void print_transverse_block(const egret::Matrix6d &tmat) {
        for (int i = 0; i < PRINT_DIM; ++i) {
            for (int j = 0; j < PRINT_DIM; ++j) {
                std::cout << tmat(i, j);
                if (j < PRINT_DIM - 1) {
                    std::cout << ' ';
                }
            }
            std::cout << '\n';
        }
    }

} // namespace

int main(int argc, char **argv) {
    double length = 0.5;
    double k1 = 1.2;
    double tilt = 0.13;
    if (argc > 1) {
        length = std::atof(argv[1]);
    }
    if (argc > 2) {
        k1 = std::atof(argv[2]);
    }
    if (argc > 3) {
        tilt = std::atof(argv[3]);
    }
    std::cout.setf(std::ios::scientific);
    // The default tracking method is canonical_rigor (numerical); the analytic canonical2 map is the reference here
    egret::Quadrupole quad("Q0", length, k1, 0.0, 0.0, 0.0, tilt);
    quad.set_tracking_method(egret::Element::TrackingMethod::CANONICAL2);
    print_transverse_block(quad.transfer_matrix(std::nullopt));
    // test polymorphism
    std::unique_ptr<egret::Element> elem = std::make_unique<egret::Quadrupole>("Q1", length, k1);
    std::cout << "Transfer matrix from polymorphic call:\n";
    print_transverse_block(elem->transfer_matrix());
    std::unique_ptr<egret::Element> elem2 = std::make_unique<egret::Drift>("D1", length);
    std::cout << "Drift transfer matrix from polymorphic call:\n";
    print_transverse_block(elem2->transfer_matrix());
    return 0;
}
