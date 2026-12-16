// SPDX-License-Identifier: GPL-3.0-or-later
//
// HydraY - UCI chess engine
// Copyright (C) 2022-2026 Thomas Ghione, Andrea Vaccari, Daniele Ferretti,
//                         Simone Tomasella, Alex Bonello
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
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

// Checks the C++ forward of the deep net against the Rust oracle
// (nnue/trainer/src/bin/sanity_deep.rs), and the scalar forward against the
// SIMD one. A standalone program, not linked into ./chess.
//
//   g++ -std=c++23 -O2 -march=native nnue/tools/deepcheck.cpp nnue/nnue_deep.cpp -o /tmp/deepcheck
//   /tmp/deepcheck <net.bin> [fen]...
//
// The accumulator comes from position.hpp, shared with the other tools.

#include "position.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace NNUE::Deep;
using namespace NNUE::Deep::tools;

int main(int argc, char** argv) {
    if (argc < 2) return fail(2, "usage: deepcheck <net.bin> [fen]...\n");
    static NetworkDeep net;
    if (!loadFromFile(argv[1], net) || net.fileThreats) {
        return fail(1, "cannot load %s (threat inputs are not supported here)\n", argv[1]);
    }
    std::printf("%s: layout OK (%d output buckets, %zu B payload)\n", argv[1],
                net.fileBuckets, payloadBytes(net.fileBuckets, false));

    std::vector<RefPosition> cases;
    std::vector<std::string> owned;
    if (argc > 2) {
        for (int i = 2; i < argc; ++i) owned.emplace_back(argv[i]);
        for (const auto& f : owned) cases.push_back({f.c_str(), f.c_str()});
    } else {
        cases.assign(std::begin(REF_POSITIONS), std::end(REF_POSITIONS));
    }

    alignas(64) int16_t us[HIDDEN], them[HIDDEN];
    NormPos pos;
    for (const auto& c : cases) {
        if (!parseFenNormPos(c.fen, pos)) return fail(1, "invalid FEN: %s\n", c.fen);
        accumulatePos(net, nullptr, pos, us, them);
        const int32_t sc = forwardScalar(net, us, them, pos.outBucket);
        const int32_t sd = forwardSimd(net, us, them, pos.outBucket);
        if (sc != sd) return fail(1, "scalar/SIMD MISMATCH on '%s': %d vs %d\n", c.label, sc, sd);
        std::printf("%s: %d cp (stm)\n", c.label, sc);
    }
    return 0;
}
