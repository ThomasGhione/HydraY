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

#include "selftest.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>

#include "../board/board.hpp"
#include "../board/piece.hpp"
#include "../engine/sort/move_generator.hpp"
#include "accumulator.hpp"
#include "nnue.hpp"

namespace NNUE {

namespace {

bool accumulatorMatchesScratch(const chess::Board& b, const char* context, int game, int ply) {
    b.ensureNnueAccumulatorClean();
    const chess::Board scratch(b.boardToFen());   // its frame is a from-scratch rebuild
    const Accumulator& inc = b.accumulator();
    const Accumulator& ref = scratch.accumulator();
    const bool same = std::memcmp(inc.v, ref.v, sizeof(inc.v)) == 0
                   && inc.base[0] == ref.base[0] && inc.base[1] == ref.base[1]
                   && inc.flip[0] == ref.flip[0] && inc.flip[1] == ref.flip[1]
                   && !inc.dirty[0] && !inc.dirty[1];
    if (!same) {
        std::cout << "MISMATCH (" << context << ") game " << game << " ply " << ply
                  << "\n  fen: " << b.boardToFen() << "\n";
        return false;
    }
    return true;
}

} // namespace

int runSelfTest(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: ./chess nnue-selftest <net.bin> [games]\n";
        return 1;
    }
    if (!loadNetwork(argv[2])) return 1;
    const int games = (argc >= 4) ? std::max(1, std::atoi(argv[3])) : 200;

    // Reference evals: must match nnue/trainer/src/bin/sanity.rs on the same
    // net. The mirrored pair must be exactly equal (perspective encoding).
    const auto& refs = Deep::REF_POSITIONS;
    int32_t mirrorPair[2] = {0, 0};
    for (size_t i = 0; i < std::size(refs); ++i) {
        chess::Board b(refs[i].fen);
        const int32_t cp = evaluate(b);
        if (i == 2 || i == 3) mirrorPair[i - 2] = cp;
        std::cout << refs[i].label << ": " << cp << " cp (stm)\n";
    }
    if (mirrorPair[0] != mirrorPair[1]) {
        std::cout << "FAIL: mirrored pair differs (" << mirrorPair[0] << " vs "
                  << mirrorPair[1] << ")\n";
        return 1;
    }

    // Random walks. At every ply a probe move is played and evaluated one ply
    // deeper, then unwound, and the main line is checked only every few plies,
    // so frames are computed from ancestors several moves back, as in a search.
    // Covers captures/EP/castling/promotions and king bucket crossings; every
    // check compares with a board built from scratch.
    std::mt19937_64 rng(0xC0FFEE);
    uint64_t positions = 0;
    for (int game = 0; game < games; ++game) {
        chess::Board b{};
        for (int ply = 0; ply < 220; ++ply) {
            const MoveList legal = engine::MoveGenerator::generateLegalMoves(b);
            if (legal.is_empty() || b.isFiftyMoveRule() || b.hasInsufficientMaterialDraw()) break;

            chess::Board::MoveState st{};
            const chess::Move& probe = legal[rng() % static_cast<uint64_t>(legal.size)];
            b.doMove(probe, st);
            const MoveList replies = engine::MoveGenerator::generateLegalMoves(b);
            if (!replies.is_empty()) {
                chess::Board::MoveState replyState{};
                const chess::Move& reply = replies[static_cast<size_t>(ply) % static_cast<size_t>(replies.size)];
                b.doMove(reply, replyState);
                if (!accumulatorMatchesScratch(b, "probe reply", game, ply)) return 1;
                b.undoMove(reply, replyState);
            }
            if (ply % 2 == 0 && !accumulatorMatchesScratch(b, "probe", game, ply)) return 1;
            b.undoMove(probe, st);
            if (ply % 3 == 0 && !accumulatorMatchesScratch(b, "do+undo", game, ply)) return 1;

            const chess::Move& m = legal[rng() % static_cast<uint64_t>(legal.size)];
            b.doMove(m, st);
            if (ply % 4 == 3 && !accumulatorMatchesScratch(b, "doMove", game, ply)) return 1;
            ++positions;
        }
    }

    std::cout << "nnue-selftest OK: " << positions << " positions across "
              << games << " games, incremental == scratch everywhere\n";
    return 0;
}

} // namespace NNUE
