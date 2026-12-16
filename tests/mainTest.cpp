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

#include "ut.hpp"
#include "../board/board.hpp"
#include "../board/piece.hpp"
#include "../engine/perft.hpp"
#include "../engine/search/searcher.hpp"
#include "../engine/sort/move_generator.hpp"
#include "../nnue/nnue.hpp"

#include <cassert>

namespace {

void testQuiescenceScoresThreefoldAsDrawBeforeStaticEval() {
    // 7 men (output bucket 1): the 3-man version sat in bucket 0, which the
    // v3 net evaluates near 0 (Syzygy adjudication starves it of endgames).
    chess::Board board("k7/pp6/8/8/8/8/PP6/K6R w - - 0 1");

    for (int i = 0; i < 8; ++i) {
        const std::string_view m = std::string_view("h1g1a8b8g1h1b8a8").substr(4 * (i % 4), 4);
        assert(engine::MoveGenerator::playIfLegal(board, {chess::parseSquare(m.substr(0, 2)), chess::parseSquare(m.substr(2, 2))}));
    }

    assert(board.isThreefoldRepetition());
    assert(NNUE::evaluate(board) > 0);

    TT tt;
    engine::SearchRuntime runtime{};
    runtime.transpositionTable = &tt;
    const int32_t qScore = engine::Searcher::quiescenceSearch(board, runtime, engine::NEG_INF, engine::POS_INF, 0);

    assert(qScore < 0);
}

void testRootDrawTerminalDoesNotSearchFallbackMove() {
    chess::Board board("k7/8/8/8/8/8/8/KB6 w - - 0 1");
    TT tt;
    engine::SearchRuntime runtime{};
    runtime.transpositionTable = &tt;

    assert(board.hasInsufficientMaterialDraw());
    const chess::Move bestMove = engine::Searcher::searchBestMove(board, runtime, 4);

    // A terminal-draw root returns a legal fallback move without searching.
    assert(chess::isValidSquare(bestMove.from));
    assert(chess::isValidSquare(bestMove.to));
    assert(runtime.eval == 0);
    assert(runtime.nodesSearched == 0);
}

void testBoardMoveRejectsWrongSideToMove() {
    chess::Board board;
    assert(!engine::MoveGenerator::playIfLegal(board, {chess::parseSquare("e7"), chess::parseSquare("e5")}));
    assert(board.getActiveColor() == chess::Board::WHITE);
    assert(engine::MoveGenerator::playIfLegal(board, {chess::parseSquare("e2"), chess::parseSquare("e4")}));
    assert(!engine::MoveGenerator::playIfLegal(board, {chess::parseSquare("d2"), chess::parseSquare("d4")}));
}

// Exhaustive move-generation check: the standard perft positions against their
// published node counts. Depth 4 is ~11M nodes (well under a second) and
// already covers castling, en passant, promotions, pins and evasions; deeper
// runs are available on demand via `./chess perft suite <depth>`.
void testPerftStandardPositions() {
    // Called outside the assert so the check survives a -DNDEBUG build.
    const bool passed = engine::runPerftSuite(4, /*verbose=*/false);
    assert(passed);
    (void)passed;
}

} // namespace

void registerBoardSuite();

int main(){
    // Tests drive Board/Searcher directly, so nobody else activates the net.
    if (!NNUE::activateEmbedded()) return 1;
    testPerftStandardPositions();
    testQuiescenceScoresThreefoldAsDrawBeforeStaticEval();
    testRootDrawTerminalDoesNotSearchFallbackMove();
    testBoardMoveRejectsWrongSideToMove();

    // Run the registered ut suites now: left to the runner's destructor they
    // execute during static destruction, after the network they build Boards
    // with has been freed.
    registerBoardSuite();
    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
