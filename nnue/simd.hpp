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

// Vector registers at the machine's own width, 32 bytes with AVX2 and 16
// without: the kernels are written once in terms of BYTES and LANES. AVX2's
// packs, unpacks and hadd work on each 128-bit half as SSE's do.

#include <cstdint>

#if defined(__SSE4_1__)
#include <immintrin.h>
#endif

namespace NNUE::simd {

#if defined(__AVX2__)
inline constexpr int BYTES = 32;
#else
inline constexpr int BYTES = 16;
#endif
inline constexpr int LANES = BYTES / 2;

using U16 [[gnu::vector_size(BYTES)]] = uint16_t;   // unsigned: sums are modular
using I32 [[gnu::vector_size(BYTES)]] = int32_t;
using U32 [[gnu::vector_size(BYTES)]] = uint32_t;
using F32 [[gnu::vector_size(BYTES)]] = float;
using Bits [[gnu::vector_size(BYTES)]] = long long;  // __m128i or __m256i, what the instructions take

// The same bits as another register type.
template<typename V>
__attribute__((always_inline)) constexpr V as(auto v) noexcept { return reinterpret_cast<V>(v); }

// The same instruction at both widths, only the native one instantiated.
constexpr auto native(auto sse, auto avx) noexcept {
    if constexpr (BYTES == 32) return avx;
    else                       return sse;
}

// LANES values of 16 bits from p, i8 ones widened. No alignment needed.
template<typename T>
__attribute__((always_inline)) inline U16 load(const T* p) noexcept {
#if defined(__SSE4_1__)
    // GCC 13 widens bytes in two halves through the generic conversion.
    if constexpr (sizeof(T) == 1)
        return as<U16>(native([](auto* at) { return _mm_cvtepi8_epi16(_mm_loadl_epi64(at)); },
                              [](auto* at) { return _mm256_cvtepi8_epi16(_mm_loadu_si128(at)); })(reinterpret_cast<const __m128i*>(p)));
#endif
    using Raw [[gnu::vector_size(LANES * sizeof(T)), gnu::aligned(1), gnu::may_alias]] = T;
    return __builtin_convertvector(*reinterpret_cast<const Raw*>(p), U16);
}
// Any register to or from memory, bit by bit.
template<typename V>
__attribute__((always_inline)) inline V loadBits(const void* p) noexcept { V v; __builtin_memcpy(&v, p, sizeof(v)); return v; }
__attribute__((always_inline)) inline void store(void* p, auto v) noexcept { __builtin_memcpy(p, &v, sizeof(v)); }

// The largest of n values, at least a register of them: the first load is the
// last ones, so there is no scalar tail.
__attribute__((always_inline)) inline uint32_t maxOf(const uint32_t* p, int n) noexcept {
    const auto larger = [](auto a, auto b) __attribute__((always_inline)) { return a > b ? a : b; };
    const uint32_t* const last = p + n - BYTES / 4;
    U32 top = loadBits<U32>(last);
    for (; p < last; p += BYTES / 4) top = larger(top, loadBits<U32>(p));
    // Folded in half until one value is left; the first fold does nothing to 16 bytes.
    const auto four = larger(__builtin_shufflevector(top, top, 0, 1, 2, 3), __builtin_shufflevector(top, top, 4, 5, 6, 7));
    const auto two = larger(four, __builtin_shufflevector(four, four, 2, 3, 0, 1));
    return larger(two, __builtin_shufflevector(two, two, 1, 0, 3, 2))[0];
}

#if defined(__SSE4_1__)
inline constexpr auto packus     = native(_mm_packus_epi16, _mm256_packus_epi16);
inline constexpr auto unpacklo   = native(_mm_unpacklo_epi8, _mm256_unpacklo_epi8);
inline constexpr auto unpackhi   = native(_mm_unpackhi_epi8, _mm256_unpackhi_epi8);
inline constexpr auto mulhi      = native(_mm_mulhi_epu16, _mm256_mulhi_epu16);
inline constexpr auto madd       = native(_mm_madd_epi16, _mm256_madd_epi16);
inline constexpr auto hadd       = native(_mm_hadd_epi32, _mm256_hadd_epi32);
inline constexpr auto movemask   = native(_mm_movemask_ps, _mm256_movemask_ps);
inline constexpr auto broadcast8 = native([](auto x) { return _mm_unpacklo_epi64(x, x); }, _mm256_broadcastq_epi64);
inline constexpr auto minps      = native(_mm_min_ps, _mm256_min_ps);
inline constexpr auto maxps      = native(_mm_max_ps, _mm256_max_ps);
// hadd's result as consecutive outputs: AVX2 leaves the middle quarters swapped.
inline constexpr auto inOrder    = native([](auto x) { return x; }, [](auto x) { return _mm256_permute4x64_epi64(x, 0xD8); });
#endif

} // namespace NNUE::simd
