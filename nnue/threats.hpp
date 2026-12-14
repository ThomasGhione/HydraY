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

// Threat inputs: "piece a on square s attacks piece v on square t". The
// reference is nnue/trainer/src/threats.rs, which describes the feature set;
// this file must index every feature exactly as it does.
//
// Pieces are numbered from a perspective, 0-5 its own P N B R Q K and 6-11 the
// opponent's; squares are in its view, LERF with its own pawns moving up and
// the king's file mirror applied, as for the piece features.

#include <array>
#include <bit>
#include <cstdint>

#include "../board/piece.hpp"

namespace NNUE {

inline constexpr int THREAT_FEATURES = 63'554;
// Every piece attacks at most 8 others, and at most 32 pieces stand on the board.
inline constexpr int MAX_ACTIVE_THREATS = 256;

namespace threats {

inline constexpr int PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5;
inline constexpr uint64_t BACK_RANKS = 0xFF000000000000FFULL;

// The squares piece (0-11) on sq attacks on an empty board: the engine's
// tables (a8 = 0) mirrored. No pawn stands on a back rank, so none attacks
// from there.
constexpr uint64_t emptyBoardAttacks(int piece, int sq) noexcept {
    const int e = sq ^ 56;
    switch (piece % 6) {
        case PAWN:   return (BACK_RANKS >> sq & 1) ? 0 : std::byteswap(pieces::PAWN_ATTACKS[piece / 6][e]);
        case KNIGHT: return std::byteswap(pieces::KNIGHT_ATTACKS[e]);
        case BISHOP: return std::byteswap(pieces::Bishop::EMPTY_ATTACKS[e]);
        case ROOK:   return std::byteswap(pieces::Rook::EMPTY_ATTACKS[e]);
        case QUEEN:  return std::byteswap(pieces::Bishop::EMPTY_ATTACKS[e] | pieces::Rook::EMPTY_ATTACKS[e]);
        default:     return std::byteswap(pieces::KING_ATTACKS[e]);
    }
}

inline constexpr auto EMPTY_BOARD_ATTACKS = [] {
    std::array<std::array<uint64_t, 64>, 12> table{};
    for (int piece = 0; piece < 12; ++piece)
        for (int sq = 0; sq < 64; ++sq) table[piece][sq] = emptyBoardAttacks(piece, sq);
    return table;
}();

// King on king, checks (* -> opp K), and the pairs where the victim always attacks back.
constexpr bool pairIsFeature(int a, int v) noexcept {
    const int ta = a % 6, tv = v % 6;
    return !(ta == KING && tv == KING) && !(tv == KING && a / 6 != v / 6)
        && !(ta == PAWN && (tv == BISHOP || tv == QUEEN || tv == KING))
        && !(tv == QUEEN && (ta == BISHOP || ta == ROOK || ta == KING));
}

constexpr bool mutual(int a, int v) noexcept {
    return a % 6 == v % 6 && (a % 6 != PAWN || a / 6 != v / 6);
}

// The victim squares that index the features of a on `from` against v.
constexpr uint64_t targets(int a, int v, int from) noexcept {
    uint64_t m = EMPTY_BOARD_ATTACKS[a][from];
    if (v % 6 == PAWN) m &= ~BACK_RANKS;
    if (mutual(a, v)) m &= ~((2ULL << from) - 1);
    return m;
}

// The 108 feature pairs (29 type pairs in 4 colour combinations, minus the 8
// check pairs * -> opp K) get one entry per attacker square; every other pair
// points to an extra empty block, so a lookup needs no branch.
inline constexpr int VALID_PAIR_COUNT = 108;
inline constexpr uint16_t INVALID_PAIR_BASE = VALID_PAIR_COUNT * 64;

// The victim squares of a pair and attacker square, and the first feature.
struct Entry {
    uint64_t mask;
    uint32_t first;
};

struct Table {
    std::array<Entry, (VALID_PAIR_COUNT + 1) * 64> entries{};
    std::array<std::array<uint16_t, 12>, 12> pairBase{};
    int32_t total = 0;
};

inline constexpr Table TABLE = [] {
    Table t{};
    int pairIdx = 0;
    for (int a = 0; a < 12; ++a)
        for (int v = 0; v < 12; ++v) {
            if (!pairIsFeature(a, v)) {
                t.pairBase[a][v] = INVALID_PAIR_BASE;
                continue;
            }
            const uint16_t base = static_cast<uint16_t>(pairIdx * 64);
            t.pairBase[a][v] = base;
            for (int from = 0; from < 64; ++from) {
                const uint64_t mask = targets(a, v, from);
                t.entries[base + from] = {mask, static_cast<uint32_t>(t.total)};
                t.total += std::popcount(mask);
            }
            ++pairIdx;
        }
    return t;
}();
static_assert(TABLE.total == THREAT_FEATURES, "threats.rs counts 63,554");

constexpr bool tryIndexBase(uint32_t entryIdx, int to, uint32_t& out) noexcept {
    const Entry& e = TABLE.entries[entryIdx];
    if (!((e.mask >> to) & 1ULL)) return false;
#if defined(__BMI2__)
    if !consteval {
        out = e.first + static_cast<uint32_t>(std::popcount(_bzhi_u64(e.mask, static_cast<unsigned>(to))));
        return true;
    }
#endif
    out = e.first + static_cast<uint32_t>(std::popcount(e.mask & ((1ULL << to) - 1)));
    return true;
}

constexpr bool tryIndex(int a, int from, int v, int to, uint32_t& out) noexcept {
    return tryIndexBase(TABLE.pairBase[a][v] + from, to, out);
}

} // namespace threats

// [perspective][Board piece] -> relative piece 0-11.
inline constexpr std::array<std::array<uint8_t, 16>, 2> REL_PIECE = [] {
    std::array<std::array<uint8_t, 16>, 2> t{};
    for (int p = 0; p < 2; ++p)
        for (int pc = 0; pc < 16; ++pc)
            if ((pc & 0x7) >= 1 && (pc & 0x7) <= 6)
                t[p][pc] = static_cast<uint8_t>((((pc & 0x8) == 0) != (p == 1)) * 6 + (pc & 0x7) - 1);
    return t;
}();

// Both perspectives' pair bases by Board attacker and victim, perspective 1 in
// the high half.
inline constexpr std::array<std::array<uint32_t, 16>, 16> BOTH_PAIR_BASE = [] {
    std::array<std::array<uint32_t, 16>, 16> b{};
    for (int a = 0; a < 16; ++a)
        for (int v = 0; v < 16; ++v) {
            if ((a & 0x7) < 1 || (a & 0x7) > 6 || (v & 0x7) < 1 || (v & 0x7) > 6) {
                b[a][v] = threats::INVALID_PAIR_BASE | (static_cast<uint32_t>(threats::INVALID_PAIR_BASE) << 16);
                continue;
            }
            const uint32_t b0 = threats::TABLE.pairBase[REL_PIECE[0][a]][REL_PIECE[0][v]];
            const uint32_t b1 = threats::TABLE.pairBase[REL_PIECE[1][a]][REL_PIECE[1][v]];
            b[a][v] = b0 | (b1 << 16);
        }
    return b;
}();

// Whether attacker and victim pieces (Board encoding: bit 3 = colour, bits
// 0-2 = 1-6) can form a feature: then they have a pair base, in either view.
[[nodiscard]] constexpr bool threatPairIsFeature(uint8_t attacker, uint8_t victim) noexcept {
    return (BOTH_PAIR_BASE[attacker & 0xF][victim & 0xF] & 0xFFFF) != threats::INVALID_PAIR_BASE;
}

// Perspective p (0 = white) whose king puts the file mirror `flip`, on Board
// pieces and squares (a8 = 0).
struct ThreatPerspective {
    int p;
    int toView;
    explicit constexpr ThreatPerspective(int perspective, int flip) noexcept
        : p(perspective), toView((perspective == 0 ? 56 : 0) ^ flip) {}

    [[nodiscard]] constexpr int relPiece(uint8_t piece) const noexcept {
        return REL_PIECE[p][piece & 0xf];
    }
    [[nodiscard]] constexpr bool tryFeature(int relA, int fromView, uint8_t victim, uint8_t to, uint32_t& out) const noexcept {
        return threats::tryIndex(relA, fromView, relPiece(victim), to ^ toView, out);
    }
    [[nodiscard]] constexpr bool tryFeature(uint8_t attacker, uint8_t from, uint8_t victim, uint8_t to, uint32_t& out) const noexcept {
        return threats::tryIndex(relPiece(attacker), from ^ toView, relPiece(victim), to ^ toView, out);
    }
};

} // namespace NNUE
