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

#include <algorithm>
#include <iostream>
#include <string_view>

#include "./ascii_utils.hpp"
#include "./engine/bench.hpp"
#include "./engine/engine.hpp"
#include "./engine/perft.hpp"
#include "./uci/uci.hpp"
#include "./nnue/datagen.hpp"
#include "./nnue/nnue.hpp"
#include "./nnue/selftest.hpp"

int main(int argc, char *argv[]) {

    std::ios_base::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string_view mode = (argc >= 2) ? argv[1] : "uci";
    // These load their own net.
    if (mode == "datagen")       return NNUE::runDatagen(argc, argv);
    if (mode == "datagen-dump")  return NNUE::runDatagenDump(argc, argv);
    if (mode == "nnue-selftest") return NNUE::runSelfTest(argc, argv);

    // Before any Board is built, so its constructor fills the accumulator.
    if (!NNUE::activateEmbedded()) {
        std::cerr << "fatal: embedded NNUE network failed validation - rebuild with a valid nnue/net/hydray.nnue\n";
        return 1;
    }

    if (mode == "perft") return engine::runPerftCommand(argc, argv);
    if (mode == "bench") return engine::runBenchCommand(argc, argv);

    while (mode.starts_with('-')) mode.remove_prefix(1);
    if (!std::ranges::equal(mode, std::string_view("uci"), {}, ascii::toLower)) {
        std::cerr << "usage: chess [uci | bench | perft | datagen | datagen-dump | nnue-selftest] ...\n";
        return 1;
    }

    engine::Engine engine;
    uci::UCI(engine).mainLoop();
}
