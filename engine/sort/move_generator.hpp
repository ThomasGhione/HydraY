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

#include <cstdint>

#include "../../board/board.hpp"
#include "../movelist.hpp"
#include "sorter.hpp"

namespace engine::MoveGenerator {

// `checkers` is Board::checkersTo for the side to move (0 = not in check).
MoveList generateLegalMoves(const chess::Board& b, uint64_t checkers) noexcept;
// The same into `moves`, which must be empty: no copy of the list.
void generateLegalMoves(const chess::Board& b, uint64_t checkers, MoveList& moves) noexcept;
inline MoveList generateLegalMoves(const chess::Board& b) noexcept {
    return generateLegalMoves(b, b.checkersTo(b.getActiveColor()));
}

// Legal captures (en passant included) and promotions.
MoveList generateTacticalMoves(const chess::Board& b) noexcept;

MovePicker generateQSearchEvasions(const chess::Board& b, uint64_t checkers) noexcept;

// Plays `move` (coordinates and promotion piece, as UCI gives them) if it is
// legal here; otherwise returns false and leaves the board as it was.
bool playIfLegal(chess::Board& b, chess::Move move) noexcept;

} // namespace engine::MoveGenerator
