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

// Correction history: how far the search score has been landing from the
// static eval, keyed by sub-structures of the position and added back to the
// eval before the pruning gates read it. A cell is a fixed-point gravity
// statistic in [-CORR_HIST_LIMIT, CORR_HIST_LIMIT]: an update adds
// residual * depth * CORR_BONUS_RATE / 1280 units, and a full cell reads as
// CORR_HIST_LIMIT * weight / CORR_HIST_SCALE eval units.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>

#include "../../board/board.hpp"
#include "search_constants.hpp"

namespace engine {

// The update of every history table: delta > 0 is a bonus, delta < 0 a malus,
// and the decay scales with |delta|.
inline void applyHistoryGravity(int16_t& cell, int32_t delta, int32_t maxValue) noexcept {
    const int32_t value = cell + delta - cell * std::abs(delta) / maxValue;
    cell = static_cast<int16_t>(std::clamp<int32_t>(value, INT16_MIN, INT16_MAX));
}

struct CorrectionHistory {
    // [key][side to move][index], the keys in the order of cellsFor.
    int16_t table[4][2][CORR_HIST_SIZE] {};

    // Correction to add to the raw static eval (side-to-move relative).
    int32_t correction(const chess::Board& b) noexcept {
        const int64_t weights[4] = {CORR_WEIGHT_PAWN, CORR_WEIGHT_MINOR, CORR_WEIGHT_NON_PAWN, CORR_WEIGHT_NON_PAWN};
        const auto cells = cellsFor(b);
        const int64_t sum = std::transform_reduce(cells.begin(), cells.end(), weights, int64_t{0}, std::plus{},
                                                  [](const int16_t* cell, int64_t w) { return w * *cell; });
        return static_cast<int32_t>(sum * CORR_HIST_WEIGHT_PCT / (int64_t{CORR_HIST_SCALE} * 100));
    }

    // Moves b's cells towards the search score by their share of bonus, in
    // 128ths. Forced inline: as a call it reshaped searchPosition and cost 1%.
    __attribute__((always_inline)) void update(const chess::Board& b, int32_t bonus) noexcept {
        const int32_t shares[4] = {128, CORR_UPDATE_MINOR, CORR_UPDATE_NON_PAWN, CORR_UPDATE_NON_PAWN};
        const auto cells = cellsFor(b);
        for (int k = 0; k < 4; ++k) applyHistoryGravity(*cells[k], bonus * shares[k] / 128, CORR_HIST_LIMIT);
    }

    void clear() noexcept { std::memset(this, 0, sizeof(*this)); }

private:
    using enum chess::Board::piece_id;
    struct Term { chess::Board::piece_id type; int side; uint64_t factor; };

    // Multiply-shift: the top bits of each product depend on every bit of its
    // bitboard, and distinct odd multipliers keep piece types from aliasing.
    template<Term... T>
    static size_t index(const chess::Board& b) noexcept {
        return static_cast<size_t>(((b.bb[T.type][T.side] * T.factor) + ...) >> (64 - CORR_HIST_BITS));
    }
    template<int Side>
    static size_t nonPawnIndex(const chess::Board& b) noexcept {
        return index<Term{KNIGHT, Side, 0x1D8E4E27C47D124F}, Term{BISHOP, Side, 0xBF58476D1CE4E5B9},
                     Term{ROOK, Side, 0x94D049BB133111EB}, Term{QUEEN, Side, 0xC2B2AE3D27D4EB4F},
                     Term{KING, Side, 0x165667B19E3779F9}>(b);
    }

    std::array<int16_t*, 4> cellsFor(const chess::Board& b) noexcept {
        const int stm = chess::Board::colorToIndex(b.getActiveColor());
        return {&table[0][stm][index<Term{PAWN, 0, 0x9E3779B97F4A7C15}, Term{PAWN, 1, 0xD6E8FEB86659FD93}>(b)],
                &table[1][stm][index<Term{KNIGHT, 0, 0xA0761D6478BD642F}, Term{KNIGHT, 1, 0xE7037ED1A0B428DB},
                                     Term{BISHOP, 0, 0x8EBC6AF09C88C6E3}, Term{BISHOP, 1, 0x589965CC75374CC3}>(b)],
                &table[2][stm][nonPawnIndex<0>(b)], &table[3][stm][nonPawnIndex<1>(b)]};
    }
};

} // namespace engine
