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

// Feature space and l0 prefix shared by every net format:
//   768x4kb_hm -> 768 per perspective.
//
// What comes AFTER l0 lives in network_deep.hpp; this header stops at the
// accumulator, which is all board.hpp needs for the hot-path hooks.
//
// Input features are king-bucketed and horizontally mirrored (bullet
// ChessBucketsMirrored semantics - sanity.rs is the reference):
//   for perspective X with own king on ksq_X (LERF, from X's own view):
//     flip_X   = 7 if file(ksq_X) > 3 else 0
//     bucket_X = KING_BUCKET_MAP[ksq_X]
//     feature  = 768*bucket_X + (feat768 ^ flip_X)
//   where feat768 = isOpp*384 + type*64 + sq_from_X and `^ flip` flips the
//   file of the square component only.
// Output: material-count buckets, see network_deep.hpp.
//
// The struct mirrors the leading bytes of bullet's quantised.bin (little-endian
// i16; l0f factoriser already merged into l0w at save).

#include <array>
#include <cstdint>

#include "../board/piece.hpp"

namespace NNUE {

inline constexpr int INPUTS = 768;
inline constexpr int HIDDEN = 768;
inline constexpr int INPUT_BUCKETS = 4;

// The same literal as BUCKET_LAYOUT in trainer_deep.rs, sanity.rs and
// sanity_deep.rs: files a-d per rank, rank 1 first; e-h fold onto d-a.
inline constexpr uint8_t BUCKET_LAYOUT[32] = {
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
};
// Expanded to the 64 LERF squares as bullet's ChessBucketsMirrored::new does.
inline constexpr auto KING_BUCKET_MAP = pieces::table<64>([](int sq) {
    return BUCKET_LAYOUT[(sq / 8) * 4 + (sq % 8 < 4 ? sq % 8 : 7 - sq % 8)];
});

// What the features of a perspective depend on besides the pieces: the feature
// base of its king's bucket (768 * bucket) and the file flip (0 or 7).
struct Basis {
    int32_t base, flip;
    constexpr bool operator==(const Basis&) const noexcept = default;
};
// The basis of a perspective whose own king, seen from it, sits on `lerfKsq`.
[[nodiscard]] inline constexpr Basis kingBasis(int lerfKsq) noexcept {
    return {INPUTS * KING_BUCKET_MAP[lerfKsq], (lerfKsq & 0x7) > 3 ? 7 : 0};
}

namespace Deep { struct NetworkDeep; }

// Non-null once a network is loaded (see NNUE::loadNetwork in nnue.hpp). Read
// in Board's piece-update hot path; written only with no search running. The
// accumulator reads its l0 arrays straight out of it.
extern const Deep::NetworkDeep* activeNetwork;

} // namespace NNUE
