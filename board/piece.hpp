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
#include <bit>
#include <cstdint>
#include <iterator>

#include "coords.hpp"

#if defined(__BMI2__)
#include <immintrin.h>
#endif

namespace pieces {

// The set squares of a bitboard, lowest first: for (int sq : bits(bb)).
struct bits {
    uint64_t bb;
    struct iterator {
        uint64_t bb;
        constexpr int operator*() const noexcept { return std::countr_zero(bb); }
        constexpr iterator& operator++() noexcept { bb &= bb - 1; return *this; }
        constexpr bool operator!=(std::default_sentinel_t) const noexcept { return bb != 0; }
    };
    constexpr iterator begin() const noexcept { return {bb}; }
    constexpr std::default_sentinel_t end() const noexcept { return {}; }
};

inline constexpr int8_t KNIGHT_OFFSET[8][2] = { {1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2} };
inline constexpr int8_t KING_OFFSET[8][2]   = { {1,1},{1,0},{1,-1},{0,-1},{-1,-1},{-1,0},{-1,1},{0,1} };
inline constexpr int8_t ROOK_DIRS[4][2]     = {{0, -1}, {0, 1}, {1, 0}, {-1, 0}};
inline constexpr int8_t BISHOP_DIRS[4][2]   = {{1, -1}, {-1, -1}, {1, 1}, {-1, 1}};

// Compile-time LUT factory: the N x Rest... table whose entry [i][j]... is
// gen(i, j, ...), of the type gen returns.
template<size_t N, size_t... Rest, typename Gen, typename... Idx>
constexpr auto table(Gen gen, Idx... idx) noexcept {
    const auto at = [&](int i) {
        if constexpr (sizeof...(Rest) == 0) return gen(idx..., i);
        else return table<Rest...>(gen, idx..., i);
    };
    std::array<decltype(at(0)), N> t{};
    for (int i = 0; i < static_cast<int>(N); ++i) t[i] = at(i);
    return t;
}
// A [side][64] table from each side's forward rank step (side 0 = white, -1).
constexpr auto sideSquareTable(auto gen) noexcept {
    return table<2, 64>([=](int side, int sq) { return gen(sq, static_cast<int8_t>(side == 0 ? -1 : 1)); });
}

// Classical ray-walk, compile-time table build only: stop at edge or blocker.
constexpr uint64_t slidingAttacks(int sq, uint64_t occ, const int8_t dirs[4][2]) noexcept {
    uint64_t attacks = 0ULL;
    const int f0 = chess::file(sq), r0 = chess::rank(sq);
    for (int d = 0; d < 4; ++d)
        for (int f = f0 + dirs[d][0], r = r0 + dirs[d][1];
             f >= 0 && f < 8 && r >= 0 && r < 8; f += dirs[d][0], r += dirs[d][1]) {
            attacks |= 1ULL << (r * 8 + f);
            if (occ & (1ULL << (r * 8 + f))) break;
        }
    return attacks;
}

// --- Sliding pieces: attack tables ---

// A square's mask and the start of its slice: the occupancy under the mask,
// through PEXT or a magic multiplier, indexes the 2^popcount(mask) entries of
// the slice.
struct MagicParams {
    uint64_t mask;
    uint32_t offset;
#if !defined(__BMI2__)
    uint32_t shift;
    uint64_t magic;
#endif
};

#if !defined(__BMI2__)
inline constexpr std::array<uint64_t, 64> ROOK_MAGICS = {
    0x1080004008801020ULL, 0x0840092002C03000ULL, 0x1900200010400900ULL, 0x0880100008000480ULL,
    0x4200100420080200ULL, 0x8100020100080400ULL, 0x0200040110886200ULL, 0x0200008040220411ULL,
    0x0404800084400220ULL, 0x0000401000402000ULL, 0x0086001081220440ULL, 0x0408800800100280ULL,
    0x000A001201040820ULL, 0x8848800200840080ULL, 0x4001000100040200ULL, 0x0442000102105084ULL,
    0x9080010020804100ULL, 0x0040404000201009ULL, 0x0000808010002009ULL, 0x2200090021D00100ULL,
    0x0008008008040080ULL, 0x0004004002010040ULL, 0x0011040008015042ULL, 0x00000A0001768104ULL,
    0x0000800080204009ULL, 0x2010004140002001ULL, 0x9800200280100080ULL, 0x1000100080080080ULL,
    0x0442000A00049020ULL, 0x2100040080020080ULL, 0x0800120400900148ULL, 0x0010040A00128541ULL,
    0x2800804000800030ULL, 0x1010002000400041ULL, 0x4000200011004100ULL, 0x0610008410800800ULL,
    0x0400802402800800ULL, 0xC100020080800400ULL, 0x0002000802000401ULL, 0x0182085882000401ULL,
    0x0220204000808000ULL, 0x2860100040024022ULL, 0x0001002004110040ULL, 0x99101042000A0020ULL,
    0x0004080004008080ULL, 0x0010040002008080ULL, 0x2012004881020004ULL, 0x8300842444820011ULL,
    0x0088403882010200ULL, 0x0820400080210100ULL, 0x0110910040A00300ULL, 0x0801100280080480ULL,
    0x0242009008200600ULL, 0x1002000489500200ULL, 0x0040800200010080ULL, 0x0091800041000080ULL,
    0x0000209300488001ULL, 0x04C1002414824001ULL, 0x020020000B001041ULL, 0x7000100004200901ULL,
    0x8002002004100802ULL, 0x30010002084C0007ULL, 0x0888221800813004ULL, 0x4000002840840112ULL,
};
inline constexpr std::array<uint64_t, 64> BISHOP_MAGICS = {
    0xA010041108003100ULL, 0x006082020A002900ULL, 0x6810010619200000ULL, 0x08281A0520000408ULL,
    0x0001104001000400ULL, 0x0018901008048400ULL, 0x00040A0210245280ULL, 0x000200210808A402ULL,
    0x9140048410821200ULL, 0x0800091010820041ULL, 0x20504804832202C0ULL, 0x0100091401081000ULL,
    0x8021011140000012ULL, 0x0810020804450400ULL, 0x208B0542109008A2ULL, 0x0080084A08040204ULL,
    0x0040E2A80811244CULL, 0x2505022008008108ULL, 0x0430220100420040ULL, 0x010A040420220040ULL,
    0x1105000290400000ULL, 0x0093001200822120ULL, 0x4000A62048043004ULL, 0x280120048A015004ULL,
    0x006090002A020814ULL, 0x44042000240800D0ULL, 0x01102800040A4400ULL, 0x1004080080220040ULL,
    0x0001001011004024ULL, 0x0010044000805040ULL, 0x0914041200820100ULL, 0x0004821012821480ULL,
    0x0024040500C05021ULL, 0x0088611002080200ULL, 0x0116080A00040020ULL, 0x4000020080080080ULL,
    0x2450450140840040ULL, 0x0000880201484100ULL, 0x0222020404020092ULL, 0x8081110600002E00ULL,
    0x2842101105000801ULL, 0x1100809008001025ULL, 0x00020202221C0400ULL, 0x0422014022009020ULL,
    0x0210046102100C00ULL, 0xC004008082029102ULL, 0x00AA461801101200ULL, 0x0404080080201108ULL,
    0x020542108C205002ULL, 0x0410544804100100ULL, 0x0040910841100000ULL, 0x0400200042021100ULL,
    0x00004204850400C0ULL, 0x0200100410A42102ULL, 0x1040020801210102ULL, 0x0805040410420000ULL,
    0x2884804130100200ULL, 0x800C262201242000ULL, 0x1058000194108800ULL, 0x0014221054420204ULL,
    0x0104000012A02200ULL, 0x0200881003300100ULL, 0x0140400202840100ULL, 0x0402020801010201ULL,
};
#endif

__attribute__((always_inline))
inline uint32_t sliderIndex(uint64_t occ, const MagicParams& p) noexcept {
#if defined(__BMI2__)
    return static_cast<uint32_t>(_pext_u64(occ, p.mask));
#else
    return static_cast<uint32_t>(((occ & p.mask) * p.magic) >> p.shift);
#endif
}

// The i-th occupancy subset of `mask` (i in [0, 2^popcount(mask))).
constexpr uint64_t occupancySubset(int i, uint64_t mask) noexcept {
    uint64_t occ = 0ULL;
    for (int b = 0; const int sq : bits(mask))
        if (i & (1 << b++)) occ |= 1ULL << sq;
    return occ;
}

// One slider type. A square's mask is its empty-board rays without the edge
// squares off its own rank and file: nothing stands behind them, so they
// never change the attacks. The slices, and so the table, are sized at
// compile time; the table is filled once at startup.
template<bool IsRook>
struct Slider {
    static constexpr auto& DIRS = IsRook ? ROOK_DIRS : BISHOP_DIRS;
    static constexpr std::array<uint64_t, 64> EMPTY_ATTACKS =
        table<64>([](int sq) { return slidingAttacks(sq, 0ULL, DIRS); });
    static constexpr std::array<MagicParams, 64> PARAMS = [] {
        std::array<MagicParams, 64> params{};
        uint32_t offset = 0;
        for (int sq = 0; sq < 64; ++sq) {
            const uint64_t edges = (0xFF000000000000FFULL & ~(0xFFULL << (8 * chess::rank(sq))))
                                 | (0x8181818181818181ULL & ~(0x0101010101010101ULL << chess::file(sq)));
            params[sq].mask = EMPTY_ATTACKS[sq] & ~edges;
            params[sq].offset = offset;
#if !defined(__BMI2__)
            params[sq].shift = 64 - std::popcount(params[sq].mask);
            params[sq].magic = (IsRook ? ROOK_MAGICS : BISHOP_MAGICS)[sq];
#endif
            offset += 1u << std::popcount(params[sq].mask);
        }
        return params;
    }();
    static constexpr size_t SIZE = PARAMS[63].offset + (size_t{1} << std::popcount(PARAMS[63].mask));
    static inline std::array<uint64_t, SIZE> lookup;

    static void init() noexcept {
        for (int sq = 0; sq < 64; ++sq)
            for (int i = 0; i < (1 << std::popcount(PARAMS[sq].mask)); ++i) {
                const uint64_t occ = occupancySubset(i, PARAMS[sq].mask);
                lookup[PARAMS[sq].offset + sliderIndex(occ, PARAMS[sq])] = slidingAttacks(sq, occ, DIRS);
            }
    }

    __attribute__((hot, always_inline))
    static uint64_t attacks(uint8_t sq, uint64_t occ) noexcept {
        const MagicParams& p = PARAMS[sq];
        return lookup[p.offset + sliderIndex(occ, p)];
    }
};
using Rook = Slider<true>;
using Bishop = Slider<false>;
static_assert(Rook::PARAMS[0].mask == 0x000101010101017EULL && Rook::PARAMS[63].mask == 0x7E80808080808000ULL
              && Bishop::PARAMS[0].mask == 0x0040201008040200ULL && Bishop::PARAMS[27].mask == 0x0040221400142200ULL,
              "relevant-occupancy masks");
static_assert(Rook::SIZE == 102400 && Bishop::SIZE == 5248, "800 KiB and 41 KiB of attack tables");

// --- Step pieces: attack tables ---
// Square convention: rank 0 = row 8 (top), rank 7 = row 1. White pawns move to
// a lower rank number, black to a higher one.

// The squares one (file, rank) offset away from sq that are on the board.
template<size_t N>
constexpr uint64_t stepAttacks(int sq, const int8_t (&offsets)[N][2]) noexcept {
    uint64_t a = 0ULL;
    for (const auto& o : offsets) {
        const int f = chess::file(sq) + o[0], r = chess::rank(sq) + o[1];
        if (f >= 0 && f < 8 && r >= 0 && r < 8) a |= 1ULL << (r * 8 + f);
    }
    return a;
}

// PAWN_ATTACKS[side][sq]: squares a pawn of `side` on sq attacks. The pawns of
// `side` that attack sq are the ones on PAWN_ATTACKS[side ^ 1][sq].
inline constexpr auto PAWN_ATTACKS = sideSquareTable([](int sq, int8_t dr) { return stepAttacks(sq, {{-1, dr}, {1, dr}}); });
inline constexpr auto PAWN_SINGLE_PUSH_TARGETS = sideSquareTable([](int sq, int8_t dr) { return stepAttacks(sq, {{0, dr}}); });
inline constexpr auto PAWN_DOUBLE_PUSH_TARGETS = sideSquareTable([](int sq, int8_t dr) {
    return chess::rank(sq) == (dr < 0 ? 6 : 1) ? stepAttacks(sq, {{0, static_cast<int8_t>(2 * dr)}}) : uint64_t{0};
});
inline constexpr std::array<uint64_t, 64> KNIGHT_ATTACKS = table<64>([](int sq) { return stepAttacks(sq, KNIGHT_OFFSET); });
inline constexpr std::array<uint64_t, 64> KING_ATTACKS   = table<64>([](int sq) { return stepAttacks(sq, KING_OFFSET); });

// Forward pushes; the double push only through an empty first square.
__attribute__((hot, always_inline))
inline constexpr uint64_t getPawnForwardPushes(uint8_t sq, bool isWhite, uint64_t occupancy) noexcept {
    const uint64_t one = PAWN_SINGLE_PUSH_TARGETS[!isWhite][sq] & ~occupancy;
    return one ? one | (PAWN_DOUBLE_PUSH_TARGETS[!isWhite][sq] & ~occupancy) : 0ULL;
}

// Piece-type move dispatch (compile-time branch on the piece-type code).
template<uint8_t PieceType>
[[nodiscard]] __attribute__((hot, always_inline))
inline constexpr uint64_t generateMovesByType(uint8_t sq, uint64_t occupancy) noexcept {
    if constexpr (PieceType == 0x2) return KNIGHT_ATTACKS[sq];                                              // KNIGHT
    if constexpr (PieceType == 0x3) return Bishop::attacks(sq, occupancy);                                  // BISHOP
    if constexpr (PieceType == 0x4) return Rook::attacks(sq, occupancy);                                    // ROOK
    if constexpr (PieceType == 0x5) return Rook::attacks(sq, occupancy) | Bishop::attacks(sq, occupancy);   // QUEEN
    if constexpr (PieceType == 0x6) return KING_ATTACKS[sq];                                                // KING
    return 0ULL;
}

} // namespace pieces
