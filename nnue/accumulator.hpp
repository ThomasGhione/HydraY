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

// Dual-perspective NNUE accumulator: v[0] = white's view, v[1] = black's view,
// each the sum of the piece and the threat features in one i16 row.
//
// Every feature of perspective p depends on the bucket and flip of p's own
// king, its Basis (network.hpp); a threat feature on the flip
// alone. Board keeps one accumulator per
// position along the current line, a frame: doMove pushes a frame holding the
// move's feature changes, undoMove pops it, and the values are computed only
// when something reads them, from the nearest computed ancestor under the
// same basis or from the Finny table (Board::ensureNnueAccumulatorClean).

#include <cstdint>
#include <cstring>
#include <utility>

#if defined(__SSE4_1__)
#include <immintrin.h>
#endif

#include "network.hpp"
#include "network_deep.hpp"

namespace NNUE {

// One feature change of a move: a piece added, removed or moved.
struct AccDelta {
    enum Kind : uint8_t { Add, Remove, Move };
    uint8_t kind;
    uint8_t piece;
    uint8_t from;   // Add/Remove: the square
    uint8_t to;     // Move only

    // Its feature changes as f(add, piece, square); invert undoes the move.
    template<typename F>
    __attribute__((always_inline)) void forEachChange(bool invert, F&& f) const noexcept {
        f(kind == Add ? !invert : invert, piece, from);
        if (kind == Move) f(!invert, piece, to);
    }
};

// A threat that appears or vanishes with a move, in Board's pieces and squares;
// the add flag is bit 7 of toAndAdd, so a delta is one 32-bit store.
struct alignas(4) ThreatDelta {
    uint8_t attacker;
    uint8_t from;
    uint8_t victim;
    uint8_t toAndAdd;

    static constexpr ThreatDelta make(uint8_t attacker, uint8_t from, uint8_t victim,
                                      uint8_t to, bool add) noexcept {
        return {attacker, from, victim, static_cast<uint8_t>(to | (add ? 0x80 : 0))};
    }
    [[nodiscard]] constexpr uint8_t to()  const noexcept { return static_cast<uint8_t>(toAndAdd & 0x3f); }
    [[nodiscard]] constexpr bool    add() const noexcept { return (toAndAdd & 0x80) != 0; }
};
static_assert(sizeof(ThreatDelta) == 4);

// A move changes at most four features: a promotion capture.
inline constexpr int ACC_MAX_DELTAS = 4;
// Threats change by the dozen. A move that changes more leaves its frame's
// list at ACC_THREATS_OVERFLOW, and the frames after it start from scratch.
inline constexpr int ACC_MAX_THREATS = 64;
inline constexpr uint8_t ACC_THREATS_OVERFLOW = 255;
// Frames in Board's ring: a power of two, at least MAX_PLY (a search line
// longer than the ring would overwrite its own ancestors).
inline constexpr int ACC_FRAMES = 128;
// A frame is computed from an ancestor at most this many moves back; past
// that the Finny refresh is the cheaper start.
inline constexpr int ACC_MAX_WALK = 8;

struct alignas(64) Accumulator {
    int16_t v[2][HIDDEN];
    Basis   basis[2];  // of each perspective's king
    bool    dirty[2];  // true = v[p] not computed for this position yet
    // The move from the previous frame, in the same cache line as the flags.
    uint8_t     ndelta;
    AccDelta    delta[ACC_MAX_DELTAS];
    uint8_t     nthreat;
    ThreatDelta threatDelta[ACC_MAX_THREATS];

    // By value: the change is built in a register and stored whole.
    __attribute__((always_inline)) void log(AccDelta d) noexcept { delta[ndelta++] = d; }

    // Weight row for one piece feature under an explicit basis: the live
    // perspectives use their own, the Finny cache rows hold a different one.
    [[nodiscard]] static inline const int16_t* rowFor(Basis basis, int p,
                                                      uint8_t piece, uint8_t index) noexcept {
        const int type = (piece & 0x7) - 1;      // P..K -> 0..5
        const bool black = (piece & 0x8) == 0;   // Board::WHITE = 0x8
        const int lerf = index ^ 56;
        const int sqView = (p == 1) ? (lerf ^ 56) : lerf;
        const bool isOpp = (p == 1) ? !black : black;
        const int feat768 = (isOpp ? 384 : 0) + type * 64 + sqView;
        return activeNetwork->l0w[basis.base + (feat768 ^ basis.flip)];
    }

    // Starts loading N lines from p: on an efficiency core the rows, spread
    // over megabytes, arrive too late for the kernel otherwise.
    template<int N, typename T>
    __attribute__((always_inline))
    static inline void prefetchLines([[maybe_unused]] const T* p) noexcept {
#if defined(__AVX2__)
        for (int l = 0; l < N; ++l) _mm_prefetch(reinterpret_cast<const char*>(p) + 64 * l, _MM_HINT_T0);
#endif
    }
    // A threat row's first line, and with `second` its next one.
    __attribute__((always_inline))
    static inline void prefetchThreatRow(const int8_t* row, bool second) noexcept {
        prefetchLines<1>(row);
        if (second) prefetchLines<1>(row + 64);
    }

    // One vector register of 16-bit lanes, modular like the row. A tile of a
    // row is what stays in eight of them while every weight row is added in.
#if defined(__AVX2__)
    static constexpr int LANES = 16;
#else
    static constexpr int LANES = 8;
#endif
    static constexpr int TILE = 8 * LANES;
    static_assert(HIDDEN % TILE == 0);
    using Lanes [[gnu::vector_size(2 * LANES)]] = uint16_t;

    // A register of a row's weights, i8 ones widened.
    template<typename W>
    __attribute__((always_inline)) static inline Lanes load(const W* p) noexcept {
#if defined(__SSE4_1__) && !defined(__AVX2__)
        // GCC 13 widens eight bytes in two halves through the generic conversion.
        if constexpr (sizeof(W) == 1) return reinterpret_cast<Lanes>(_mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
#endif
        using Raw [[gnu::vector_size(LANES * sizeof(W)), gnu::aligned(1), gnu::may_alias]] = W;
        return __builtin_convertvector(*reinterpret_cast<const Raw*>(p), Lanes);
    }
    __attribute__((always_inline)) static inline void store(int16_t* p, Lanes x) noexcept { std::memcpy(p, &x, sizeof(x)); }
    template<bool Add>
    __attribute__((always_inline)) static inline Lanes accum(Lanes acc, Lanes d) noexcept { return Add ? acc + d : acc - d; }

    // x... (the registers of a tile) +/-= the same tile of every row.
    template<bool Add, typename W>
    __attribute__((always_inline))
    static inline void applyWeightList(const W* const* __restrict rows, int n, int b, auto&... x) noexcept {
        const auto each = [&](auto weights) __attribute__((always_inline)) {
            int at = 0;
            ((x = accum<Add>(x, weights(at)), at += LANES), ...);
        };
        int k = 0;
        // With AVX2 two rows summed first: half the dependency chain on x.
        for (; LANES == 16 && k + 1 < n; k += 2)
            each([p0 = rows[k] + b, p1 = rows[k + 1] + b](int at) noexcept { return load(p0 + at) + load(p1 + at); });
        for (; k < n; ++k) each([p = rows[k] + b](int at) noexcept { return load(p + at); });
    }

    // row = f(src), a tile at a time: f(b, x...) updates the registers x of the tile at b.
    template<typename F>
    __attribute__((always_inline)) static inline void forTiles(int16_t* row, const int16_t* src, F&& f) noexcept {
        #pragma GCC unroll 1
        for (int b = 0; b < HIDDEN; b += TILE)
            [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                [&](auto... x) __attribute__((always_inline)) {
                    f(b, x...);
                    (store(&row[b] + LANES * I, x), ...);
                }(load(&src[b] + LANES * I)...);
            }(std::make_integer_sequence<int, 8>{});
    }

#if defined(__AVX2__)
    // Threat rows in the layout loadFromMemory gives them: a lane of block j
    // is 256 * w[16 + i] + w[i] + 128 exactly. r sums the lanes and q their
    // high bytes, so no row is widened; applyMixedRows takes w[i] back as
    // r - 256 q - 128 (adds - subs).
    template<bool Add, bool Prefetch>
    __attribute__((always_inline))
    static inline void applyThreatList(const int8_t* const* __restrict rows, int n, int b,
                                       Lanes (&r)[4], Lanes (&q)[4]) noexcept {
        const auto lanes = [&](int at, int j) noexcept { return load(reinterpret_cast<const int16_t*>(rows[at] + b + 32 * j)); };
        const auto high = [](Lanes w) noexcept { return reinterpret_cast<Lanes>(reinterpret_cast<__v16hi>(w) >> 8); };
        if constexpr (Prefetch) {
            if (b + 128 < HIDDEN)
                for (int k = 0; k < n; ++k) prefetchLines<2>(rows[k] + b + 128);
        }
        int k = 0;
        for (; k + 1 < n; k += 2)
            for (int j = 0; j < 4; ++j) {
                const Lanes w0 = lanes(k, j), w1 = lanes(k + 1, j);
                r[j] = accum<Add>(r[j], w0 + w1);
                q[j] = accum<Add>(q[j], high(w0) + high(w1));
            }
        if (k < n)
            for (int j = 0; j < 4; ++j) {
                const Lanes w = lanes(k, j);
                r[j] = accum<Add>(r[j], w);
                q[j] = accum<Add>(q[j], high(w));
            }
    }
#endif

    // row += add - sub over rows of i16 piece weights. Any number of rows
    // costs one pass over row: each tile of it stays in registers while every
    // row is added in.
    template<bool Prefetch>
    static inline void applyRows(int16_t* __restrict row,
                                 const int16_t* const* __restrict sub, int ns,
                                 const int16_t* const* __restrict add, int na) noexcept {
        if (ns == 0 && na == 0) return;
        forTiles(row, row, [&](int b, auto&... x) __attribute__((always_inline)) {
            if constexpr (Prefetch) {
                if (b + TILE < HIDDEN) {
                    for (int k = 0; k < ns; ++k) prefetchLines<4>(sub[k] + b + TILE);
                    for (int k = 0; k < na; ++k) prefetchLines<4>(add[k] + b + TILE);
                }
            }
            applyWeightList<false>(sub, ns, b, x...);
            applyWeightList<true>(add, na, b, x...);
        });
    }

    // row = src - psub + padd - tsub + tadd in one pass: S and A piece rows
    // (i16) and any number of threat rows (i8).
    template<int S, int A, bool Prefetch>
    static inline void applyMixedRows(int16_t* __restrict row, const int16_t* __restrict src,
                                      const int16_t* const* psub, const int16_t* const* padd,
                                      const int8_t* const* __restrict tsub, int tns,
                                      const int8_t* const* __restrict tadd, int tna) noexcept {
#if defined(__AVX2__)
        const auto bias = static_cast<uint16_t>(128 * (tna - tns));
        for (int b = 0; b < HIDDEN; b += TILE) {
            if constexpr (Prefetch) {
                if (b + TILE < HIDDEN) {
                    for (int k = 0; k < S; ++k) prefetchLines<4>(psub[k] + b + TILE);
                    for (int k = 0; k < A; ++k) prefetchLines<4>(padd[k] + b + TILE);
                }
            }
            Lanes r[4] = {}, q[4] = {};
            applyThreatList<false, Prefetch>(tsub, tns, b, r, q);
            applyThreatList<true, Prefetch>(tadd, tna, b, r, q);
            for (int j = 0; j < 4; ++j) {
                const int o = b + 32 * j;
                Lanes lo = r[j] - (q[j] << 8) - bias + load(src + o), hi = q[j] + load(src + o + 16);
                applyWeightList<false>(psub, S, o, lo, hi);
                applyWeightList<true>(padd, A, o, lo, hi);
                store(row + o, lo);
                store(row + o + 16, hi);
            }
        }
#else
        forTiles(row, src, [&](int b, auto&... x) __attribute__((always_inline)) {
            applyWeightList<false>(psub, S, b, x...);
            applyWeightList<true>(padd, A, b, x...);
            applyWeightList<false>(tsub, tns, b, x...);
            applyWeightList<true>(tadd, tna, b, x...);
        });
#endif
    }
};

// Finny table: one cached accumulator row per (perspective, king bucket, flip)
// with the piece bitboards it was built from, so a refresh is a diff against
// the cache instead of a rebuild. Any entry of the right basis is a valid
// start, even from another game: the table is per thread and never needs
// invalidation (the initial one is the empty board).
struct FinnyEntry {
    alignas(64) int16_t v[HIDDEN];
    uint64_t bb[2][6]; // [colorIndex][type-1], engine bit convention
};

struct FinnyTable {
    FinnyEntry entry[2][INPUT_BUCKETS][2]; // [perspective][bucket][flip?1:0]
    // Cache rows are only valid diff bases for the network they were built
    // with: re-initialise whenever the active network identity changes
    // (EvalFile swap at runtime).
    const Deep::NetworkDeep* builtFor = nullptr;

    inline void ensureInitialised() noexcept {
        if (builtFor == activeNetwork) [[likely]] return;
        const Deep::NetworkDeep& net = *activeNetwork;
        for (auto& perPersp : entry)
            for (auto& perBucket : perPersp)
                for (auto& e : perBucket) {
                    std::memcpy(e.v, net.l0b, sizeof(e.v));
                    std::memset(e.bb, 0, sizeof(e.bb));
                }
        builtFor = activeNetwork;
    }
};

} // namespace NNUE
