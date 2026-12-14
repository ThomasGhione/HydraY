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
#include <cstring>
#include <utility>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "../../board/board.hpp"
#include "../movelist.hpp"
#include "../search/search_constants.hpp"

namespace engine {

namespace Sorter {
int32_t staticExchangeEvaluation(const chess::Board& b, const chess::Move& m) noexcept;
}

// Deferred-SEE state of a move in the picker: its score is either already
// final, or a capture / quiet whose SEE (good-vs-bad split, hanging-quiet
// demotion) is resolved lazily by MovePicker::finalizeSee.
enum class SeePending : uint8_t { Final = 0, Capture = 1, Quiet = 2 };

// Incremental lazy-selection picker. The parallel arrays (moves/keys/seePending)
// are reordered only by nextMove() and fullSort(). Only [0, moves.size) is live:
// producers fill keys (setScore) and seePending for every live slot, the rest
// stays uninitialised and is never copied.
struct MovePicker {
    MoveList moves;
    // Selection key per live slot: the ordering score in the high 24 bits and
    // the inverted slot index in the low 8. The largest key is the highest
    // score, ties to the lowest slot, so one plain max finds the pick.
    uint32_t   keys[MAX_MOVES];
    SeePending seePending[MAX_MOVES];
    int  currentIndex = 0;
    const chess::Board* board = nullptr; // SEE source for deferred finalisation

    MovePicker() noexcept = default;
    MovePicker(const MovePicker& o) noexcept { *this = o; }
    inline MovePicker& operator=(const MovePicker& o) noexcept {
        if (this != &o) {
            moves = o.moves;
            board = o.board;
            currentIndex = o.currentIndex;
            std::memcpy(keys, o.keys, static_cast<size_t>(moves.size) * sizeof(keys[0]));
            std::memcpy(seePending, o.seePending, static_cast<size_t>(moves.size) * sizeof(seePending[0]));
        }
        return *this;
    }

    inline bool hasNext() const noexcept { return currentIndex < moves.size; }

    static constexpr uint32_t makeKey(int32_t score, int slot) noexcept {
        return (static_cast<uint32_t>(score + KEY_SCORE_BIAS) << 8) | static_cast<uint32_t>(255 - slot);
    }
    inline int32_t score(int slot) const noexcept {
        return static_cast<int32_t>(keys[slot] >> 8) - KEY_SCORE_BIAS;
    }
    inline void setScore(int slot, int32_t s) noexcept { keys[slot] = makeKey(s, slot); }

    // Resolve a deferred capture/quiet into its final score (good capture kept,
    // losing capture or hanging quiet demoted). Returns true if the score dropped
    // (so the caller must re-pick the max).
    inline bool finalizeSee(int idx) noexcept {
        const SeePending pending = seePending[idx];
        if (pending == SeePending::Final) return false;
        seePending[idx] = SeePending::Final;
        const int32_t see = Sorter::staticExchangeEvaluation(*board, moves[idx]);
        if (see >= 0) return false;                      // good capture / safe quiet: unchanged
        if (pending == SeePending::Capture) {            // losing capture
            setScore(idx, -CAPTURE_BASE_SCORE + see);
        } else {                                         // quiet that hangs material
            const int32_t cap = KILLER_2_SCORE - 1;
            const int32_t s = score(idx);
            setScore(idx, (s < cap ? s : cap) + see);
        }
        return true;
    }

    template<bool CheckSee = true>
    inline chess::Move nextMove() noexcept {
        while (currentIndex < moves.size) {
            uint32_t best;
#if defined(__AVX2__)
            if (moves.size - currentIndex >= 8) {
                // The first load is the last 8 keys: no scalar tail, no padding.
                const uint32_t* p = keys + currentIndex;
                const uint32_t* const end = keys + moves.size - 8;
                __m256i vmax = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(end));
                for (; p < end; p += 8) {
                    vmax = _mm256_max_epu32(vmax, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
                }
                __m128i m = _mm_max_epu32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
                m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
                m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
                best = static_cast<uint32_t>(_mm_cvtsi128_si32(m));
            } else {
                // At most 7 keys remain: disable auto-vectorisation so clang does not
                // emit a dead 32-wide vector loop and its invariant setup before the branch.
                best = keys[currentIndex];
#if defined(__clang__)
                #pragma clang loop vectorize(disable)
#endif
                for (int i = currentIndex + 1; i < moves.size; ++i) {
                    best = best > keys[i] ? best : keys[i];
                }
            }
#else
            best = keys[currentIndex];
            for (int i = currentIndex + 1; i < moves.size; ++i) {
                best = best > keys[i] ? best : keys[i];
            }
#endif
            const int bestIdx = 255 - static_cast<int>(best & 255u);

            // Deferred SEE: finalise the top candidate; only when it actually
            // demotes itself do we re-pick (a kept move is still the max).
            if constexpr (CheckSee) {
                if (finalizeSee(bestIdx)) {
                    continue;
                }
            }

            const chess::Move picked = moves[bestIdx];
            if (bestIdx != currentIndex) {
                // The move at currentIndex takes the picked one's slot, and
                // with it that slot's tie rank; slots < currentIndex are never read again.
                moves[bestIdx] = moves[currentIndex];
                if constexpr (CheckSee) seePending[bestIdx] = seePending[currentIndex];
                keys[bestIdx] = (keys[currentIndex] & ~255u) | static_cast<uint32_t>(255 - bestIdx);
            }

            ++currentIndex;
            return picked;
        }
        return {};
    }

    // Full descending insertion sort over [0, moves.size). Used by the root search.
    inline void fullSort() noexcept {
        for (int i = 0; i < moves.size; ++i) finalizeSee(i); // resolve deferred SEE before sorting
        // Stable on the score alone (the slot bytes go stale; the root only
        // reads the moves afterwards).
        for (int i = 1; i < moves.size; ++i) {
            const auto     keyMove  = moves[i];
            const uint32_t keyValue = keys[i];
            int j = i - 1;
            while (j >= 0 && (keys[j] >> 8) < (keyValue >> 8)) {
                keys[j + 1]  = keys[j];
                moves[j + 1] = moves[j];
                --j;
            }
            keys[j + 1]  = keyValue;
            moves[j + 1] = keyMove;
        }
    }

private:
    // Lifts every reachable score (losing captures sit near -11000, the hash
    // move at 100000) into the unsigned 24-bit field.
    static constexpr int32_t KEY_SCORE_BIAS = 65536;
    static_assert(MAX_MOVES <= 256, "slot indices must fit the key's low byte");
};

} // namespace engine
