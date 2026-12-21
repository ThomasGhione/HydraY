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

#pragma once

#include <array>
#include <cstdint>

#include "../../board/board.hpp"
#include "../../tt/tt.hpp"
#include "../movelist.hpp"
#include "../search/search_constants.hpp"
#include "movepicker.hpp"

namespace engine {

struct SearchRuntime;

// What the search and the sorter need to know about a move before playing it.
struct MoveTraits {
    int  fromType;
    int  victimType;   // PAWN for en passant, EMPTY for a non-capture
    bool isCapture;
    bool isPromotion;
};

// Classifies the moves of the position b stands on now: the en passant square
// and the promotion rank are kept, so b may play and undo moves between calls.
class MoveClassifier {
    const chess::Board& b;
    chess::Square enPassant;
    int promotionRank;

public:
    explicit MoveClassifier(const chess::Board& board) noexcept
        : b(board), enPassant(b.getEnPassant()),
          promotionRank(chess::Board::promotionRank(b.getActiveColor() == chess::Board::WHITE)) {}

    __attribute__((always_inline)) MoveTraits operator()(const chess::Move& m) const noexcept {
        using chess::Board;
        const int fromType = b.get(m.from) & Board::MASK_PIECE_TYPE;
        const int toType   = b.get(m.to)   & Board::MASK_PIECE_TYPE;
        const bool ep = m.to == enPassant && fromType == Board::PAWN && toType == Board::EMPTY
                     && chess::file(m.from) != chess::file(m.to);
        return {fromType, ep ? static_cast<int>(Board::PAWN) : toType, toType != Board::EMPTY || ep,
                fromType == Board::PAWN && chess::rank(m.to) == promotionRank};
    }
};

// The butterfly cell of a quiet move in its side's history, by whether the
// opponent attacks the squares it leaves and reaches.
template<typename History>
__attribute__((always_inline)) inline auto& quietCell(History& history, uint64_t threats, int from, int to) noexcept {
    return history[(threats >> from) & 1][(threats >> to) & 1][from][to];
}

// The continuation-history rows of a node, by CONT_PLIES; null where the line has none.
using ContRows = std::array<int16_t*, CONT_N>;

namespace Sorter {

// Scores the moves in picker. encodedHashMove is the TT move from the caller's
// node probe (0 = none); threats = b.attackedBy(opponent).
void scoreLegalMoves(MovePicker& picker, int ply, const chess::Board& b, const SearchRuntime& runtime,
                     uint16_t encodedHashMove, const chess::Move* previousMove,
                     bool* outHashMoveIsLegal, uint64_t threats, const ContRows& contHist = {}) noexcept;

MovePicker sortTacticalMoves(const MoveList& tacticalMoves, const chess::Board& b,
                             int32_t standPat, int32_t alpha, int ply) noexcept;

// Captures, en passant and promotions first, both groups in generation order.
void sortEvasionsForcingFirst(MoveList& evasions, const chess::Board& b) noexcept;

bool givesCheckAfterQuietMoveFast(const chess::Board& b, const chess::Move& m,
                                  int fromPieceType, int oppKingSq, uint64_t occ) noexcept;

} // namespace Sorter

} // namespace engine
