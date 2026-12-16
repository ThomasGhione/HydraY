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

#include "network_deep.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace NNUE::Deep {

namespace {

// Floating-point SCReLU, as in bullet's graph: clamp to [0,1] and square.
[[nodiscard]] inline float screlu(float x) noexcept {
    const float y = std::clamp(x, 0.0f, 1.0f);
    return y * y;
}

// Exact half-away-from-zero round to int32 (bit-identical to std::lround for
// every finite float in int32 range, verified exhaustively over all 2.5B floats
// with |x| < 2^23; floats >= 2^23 are already exact integers and unchanged by +half).
[[nodiscard]] inline int32_t fastLround(float x) noexcept {
    return static_cast<int32_t>(x + std::copysign(0x1.fffffep-2f, x));
}

// The linear output layer, from l1's activations to centipawns.
[[nodiscard]] inline int32_t outputLayer(const NetworkDeep& net, const float* a1, int outputBucket) noexcept {
    float y = net.l2b[outputBucket];
    for (int o = 0; o < L1_SIZE; ++o) y += a1[o] * net.l2w[outputBucket][o];
    return fastLround(y * net.outputScale);
}

// CReLU + pairwise product: HIDDEN accumulators -> PAIRWISE_OUT values in [0, QA]. The
// division by QA is integer and truncating, as in sanity_deep.rs.
inline void pairwise(const int16_t* acc, int32_t* out) noexcept {
    for (int j = 0; j < PAIRWISE_OUT; ++j) {
        const int32_t a = std::clamp<int32_t>(acc[j], 0, QA);
        const int32_t b = std::clamp<int32_t>(acc[j + PAIRWISE_OUT], 0, QA);
        out[j] = a * b / QA;
    }
}

} // namespace

int32_t forwardScalar(const NetworkDeep& net,
                      const int16_t* accStm, const int16_t* accNtm,
                      int outputBucket) noexcept {
    int32_t hl1[HIDDEN];
    pairwise(accStm, hl1);
    pairwise(accNtm, hl1 + PAIRWISE_OUT);

    float a1[L1_SIZE];
    for (int o = 0; o < L1_SIZE; ++o) {
        const int8_t* row = net.l1w[outputBucket][o];
        int32_t sum = 0;
        for (int i = 0; i < HIDDEN; ++i) {
            sum += hl1[i] * static_cast<int32_t>(row[i]);
        }
        a1[o] = screlu(static_cast<float>(sum) / static_cast<float>(QA * QB)
                       + net.l1b[outputBucket][o]);
    }
    return outputLayer(net, a1, outputBucket);
}

// ---------------------------------------------------------------------------
// Vectorised forward
//
// The pairwise pass stays on 16-bit lanes throughout, and that is not just
// convenience:
//   - a and b are in [0, QA] = [0, 255], so a*b <= 65025, which fits EXACTLY in
//     a u16. `mullo_epi16` returns the right value;
//   - the division by 255 becomes `mulhi_epu16(x, 32897) >> 7`, which is
//     floor(x*32897 / 2^23) == x/255 for every x in [0, 65025]. Checked at the
//     two endpoints that matter: 254 -> 0 and 65025 -> 255.
//
// For l1's dot product the obvious route would be `maddubs_epi16`, which chews
// through 32 values per instruction. It CANNOT be used: it saturates to i16,
// and here its addends reach 255*127*2 = 64770, well past 32767. It would
// saturate silently -- the net would play worse with no test noticing. Two
// exact routes remain:
//   - AVX-VNNI `dpbusd`: accumulates in i32, 32 multiplications per instruction;
//   - AVX2 `madd_epi16`: accumulates in i32, 16 per instruction.
// The first is twice as fast but needs a CPU that supports it, hence the
// fallback and the requirement that the two paths be checked against each
// other.
// ---------------------------------------------------------------------------

#if defined(__AVX2__)
#include <immintrin.h>

namespace {

inline __m256i loadAcc(const int16_t* acc, int j) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + j));
}

// 32 i16 accumulators -> 32 pairwise values in [0, QA], in i16 lanes.
[[maybe_unused]] inline __m256i pairwiseBlock(const int16_t* acc, int j) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa   = _mm256_set1_epi16(static_cast<int16_t>(QA));
    const __m256i lo = loadAcc(acc, j);
    const __m256i hi = loadAcc(acc, j + PAIRWISE_OUT);
    const __m256i a  = _mm256_min_epi16(_mm256_max_epi16(lo, zero), qa);
    const __m256i b  = _mm256_min_epi16(_mm256_max_epi16(hi, zero), qa);
    const __m256i p  = _mm256_mullo_epi16(a, b);              // <= 65025, exact in u16
    const __m256i m  = _mm256_mulhi_epu16(p, _mm256_set1_epi16(static_cast<int16_t>(32897)));
    return _mm256_srli_epi16(m, 7);                            // == p / 255
}

// For every 8-bit mask, the positions of the set bits. Turns a movemask result
// into the list of non-zero groups in one step. Uses uint8_t when all indices
// plus the zero-padding slot (HIDDEN / 4) fit in a byte (e.g. HIDDEN == 768),
// halving the LUT (2 KiB vs 4 KiB) and letting emit add bases as one 64-bit op.
using NnzIdx = std::conditional_t<(HIDDEN / 4 <= 255), uint8_t, uint16_t>;
struct NnzTable {
    NnzIdx idx[256][8];
    constexpr NnzTable() : idx{} {
        for (int m = 0; m < 256; ++m) {
            int c = 0;
            for (int b = 0; b < 8; ++b)
                if ((m & (1 << b)) != 0) idx[m][c++] = static_cast<NnzIdx>(b);
        }
    }
};
[[maybe_unused]] inline constexpr NnzTable NNZ{};

#if !defined(__AVXVNNI__)
// Four accumulators -> four integers in one go. Only the i16-lane path needs
// it: the sparse path already gets its outputs separated per lane and has
// nothing to reduce.
// The summation order differs from a linear reduction, but these are integers:
// exact and associative, so the result is identical.
inline void reduce4(__m256i a0, __m256i a1, __m256i a2, __m256i a3, int32_t* out) noexcept {
    const __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    _mm_store_si128(reinterpret_cast<__m128i*>(out),
                    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
}
#endif

// SCReLU + l2w elementwise products over all L1_SIZE outputs, then exact
// sequential summation in order 0..L1_SIZE-1 so the result stays bit-identical
// to forwardScalar's IEEE-754 accumulation.
inline int32_t activateAndOutput(const int32_t* sums, const NetworkDeep& net, int outputBucket) noexcept {
    const __m256 scale = _mm256_set1_ps(static_cast<float>(QA * QB));
    const __m256 zero  = _mm256_setzero_ps();
    const __m256 one   = _mm256_set1_ps(1.0f);
    const float* bias  = net.l1b[outputBucket];
    const float* l2w   = net.l2w[outputBucket];
    alignas(32) float prod[L1_SIZE];
    for (int o = 0; o < L1_SIZE; o += 8) {
        const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i*>(sums + o));
        __m256 z = _mm256_div_ps(_mm256_cvtepi32_ps(raw), scale);
        z = _mm256_add_ps(z, _mm256_loadu_ps(bias + o));
        z = _mm256_min_ps(_mm256_max_ps(z, zero), one);
        const __m256 a1 = _mm256_mul_ps(z, z);
        _mm256_store_ps(prod + o, _mm256_mul_ps(a1, _mm256_loadu_ps(l2w + o)));
    }
    float y = net.l2b[outputBucket];
    for (int o = 0; o < L1_SIZE; ++o) y += prod[o];
    return fastLround(y * net.outputScale);
}
static_assert(L1_SIZE % 8 == 0, "activateAndOutput works eight outputs at a time");

} // namespace
#endif // __AVX2__

#if defined(__SSE4_1__) && !defined(__AVX2__)
#include <smmintrin.h>

namespace {

// The builds without AVX2 (x86-64-v2): the same sparse L1 as below, driven by
// the non-zero groups of four inputs, with pmaddwd on i16 lanes (exact).
int32_t forwardSse(const NetworkDeep& net, const int16_t* accStm, const int16_t* accNtm,
                   int outputBucket) noexcept {
    const __m128i zero = _mm_setzero_si128();
    const __m128i qa   = _mm_set1_epi16(static_cast<int16_t>(QA));
    const __m128i div  = _mm_set1_epi16(static_cast<int16_t>(32897));
    // 8 pairwise values in i16 lanes, as pairwiseBlock computes them.
    const auto block = [&](const int16_t* acc, int j) noexcept {
        const auto clamped = [&](int at) noexcept {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(acc + at));
            return _mm_min_epi16(_mm_max_epi16(v, zero), qa);
        };
        const __m128i p = _mm_mullo_epi16(clamped(j), clamped(j + PAIRWISE_OUT));
        return _mm_srli_epi16(_mm_mulhi_epu16(p, div), 7);
    };

    alignas(16) uint8_t h[HIDDEN];
    uint16_t nnz[HIDDEN / 4];
    int count = 0;
    for (int s = 0; s < 2; ++s) {
        const int16_t* acc = s == 0 ? accStm : accNtm;
        for (int j = 0; j < PAIRWISE_OUT; j += 16) {
            const int at = s * PAIRWISE_OUT + j;
            const __m128i v = _mm_packus_epi16(block(acc, j), block(acc, j + 8));
            _mm_store_si128(reinterpret_cast<__m128i*>(h + at), v);
            const int mask = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v, zero))) ^ 0xF;
            for (int g = 0; g < 4; ++g) {
                nnz[count] = static_cast<uint16_t>(at / 4 + g);
                count += (mask >> g) & 1;
            }
        }
    }

    static_assert(L1_SIZE % 4 == 0, "forwardSse works four outputs at a time");
    __m128i acc4[L1_SIZE / 4] = {};
    for (int i = 0; i < count; ++i) {
        uint32_t group;
        std::memcpy(&group, h + 4 * nnz[i], sizeof(group));
        const __m128i in = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(static_cast<int>(group)));
        const __m128i first = _mm_shuffle_epi32(in, 0x00), second = _mm_shuffle_epi32(in, 0x55);
        const int8_t* w = net.l1wT[outputBucket][nnz[i]];
        for (int r = 0; r < L1_SIZE / 4; ++r) {
            const auto dot = [&](int at, __m128i pair) noexcept {
                const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + at + 8 * r));
                return _mm_madd_epi16(_mm_cvtepi8_epi16(x), pair);
            };
            acc4[r] = _mm_add_epi32(acc4[r], _mm_add_epi32(dot(0, first), dot(2 * L1_SIZE, second)));
        }
    }

    alignas(16) int32_t sums[L1_SIZE];
    for (int r = 0; r < L1_SIZE / 4; ++r)
        _mm_store_si128(reinterpret_cast<__m128i*>(sums + 4 * r), acc4[r]);
    float a1[L1_SIZE];
    for (int o = 0; o < L1_SIZE; ++o)
        a1[o] = screlu(static_cast<float>(sums[o]) / static_cast<float>(QA * QB)
                       + net.l1b[outputBucket][o]);
    return outputLayer(net, a1, outputBucket);
}

} // namespace
#endif // __SSE4_1__ && !__AVX2__

bool hasVnniPath() noexcept {
#if defined(__AVX2__) && defined(__AVXVNNI__)
    return true;
#else
    return false;
#endif
}

int32_t forwardSimd(const NetworkDeep& net,
                    const int16_t* accStm, const int16_t* accNtm,
                    int outputBucket) noexcept {
#if !defined(__AVX2__) && defined(__SSE4_1__)
    return forwardSse(net, accStm, accNtm, outputBucket);
#elif !defined(__AVX2__)
    return forwardScalar(net, accStm, accNtm, outputBucket);
#else
    alignas(32) int32_t sums[L1_SIZE];

#if defined(__AVXVNNI__)
    // Pairwise: clamp via packus, product on u16 lanes.
    //
    // packus_epi16 saturates UNSIGNED, which is exactly clamp(x, 0, 255) -- the
    // CReLU -- over 32 values in ONE instruction, where min+max needed four. It
    // costs four unpacks to widen back to u16 and multiply, and the balance is
    // still favourable.
    //
    // The byte order it produces is not the source order (packus works per
    // 128-bit lane) and is NOT straightened out: putting it back would cost one
    // vpermq per 32 outputs. The swap is absorbed once and for all into l1wT at
    // load time instead.
    //
    // The indices of the NON-zero groups are collected HERE, not in a second
    // pass: the 32-byte block is already in a register, whereas a separate pass
    // had to re-read the whole buffer and pay for its own loop.
    //
    // WARNING: the index store writes EIGHT at a time even when the block holds
    // fewer. It is in bounds because before the k-th emission count <= 8k, so
    // the last one ends exactly at HIDDEN/4; the padding below writes three
    // more. Changing the block size without redoing that arithmetic overruns
    // the array.
    // The pairwise bytes are kept as four-byte groups: the dot product
    // broadcasts one group at a time, and indexing a uint32_t array lets that
    // be a single scaled load. Slot HIDDEN / 4 is a zero group used as padding.
    alignas(32) uint32_t h32[HIDDEN / 4 + 1];
    alignas(32) NnzIdx nnz[HIDDEN / 4 + 8];
    int count = 0;
    {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones = _mm256_set1_epi8(1);

        // loadAcc uses loadu, not load: the accumulators come from outside and
        // the signature promises no 32-byte alignment. On x86 it costs nothing
        // when they are aligned anyway, and with `load` a single caller passing
        // a vector was enough to crash.
        const auto block = [&](const int16_t* acc, int j) noexcept {
            const __m256i a = _mm256_packus_epi16(loadAcc(acc, j), loadAcc(acc, j + 16));
            const __m256i b = _mm256_packus_epi16(loadAcc(acc, j + PAIRWISE_OUT),
                                                 loadAcc(acc, j + PAIRWISE_OUT + 16));
            // unpack per lane: lo covers outputs j..j+15, hi covers j+16..j+31.
            // With a, b in [0, 255], a*b/255 (truncating) equals
            // (257a * (256b + 1)) >> 24, checked for all 65,536 pairs. Both
            // factors are byte interleavings, so one mulhi replaces the
            // mullo + mulhi of the direct form.
            const auto half = [&](__m256i x, __m256i y, bool low) noexcept {
                const __m256i xa = low ? _mm256_unpacklo_epi8(x, x) : _mm256_unpackhi_epi8(x, x);
                const __m256i yb = low ? _mm256_unpacklo_epi8(ones, y) : _mm256_unpackhi_epi8(ones, y);
                return _mm256_srli_epi16(_mm256_mulhi_epu16(xa, yb), 8);
            };
            return _mm256_packus_epi16(half(a, b, true), half(a, b, false));
        };

        if constexpr (sizeof(NnzIdx) == 1) {
            constexpr uint64_t EIGHT = 0x0808080808080808ULL;
            uint64_t baseStm = 0ULL;
            uint64_t baseNtm = 0x0101010101010101ULL * static_cast<uint64_t>(PAIRWISE_OUT / 4);
            const auto emit = [&](__m256i v, uint32_t* dst, uint64_t base) noexcept {
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst), v);
                const unsigned mask =
                    static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(v, zero)))) ^ 0xFFu;
                // Each byte of NNZ.idx[mask] is <= 7 and base byte is <= HIDDEN/4 - 8 <= 247,
                // so the 8 byte additions never carry across lanes.
                uint64_t packed;
                std::memcpy(&packed, NNZ.idx[mask], sizeof(packed));
                packed += base;
                std::memcpy(nnz + count, &packed, sizeof(packed));
                count += __builtin_popcount(mask);
            };
            uint32_t* dstStm = h32;
            uint32_t* dstNtm = h32 + PAIRWISE_OUT / 4;
            for (int j = 0; j < PAIRWISE_OUT; j += 32) {
                emit(block(accStm, j), dstStm, baseStm);
                emit(block(accNtm, j), dstNtm, baseNtm);
                dstStm += 8;
                dstNtm += 8;
                baseStm += EIGHT;
                baseNtm += EIGHT;
            }
        } else {
            const __m128i eight = _mm_set1_epi16(8);
            const auto emit = [&](__m256i v, uint32_t* dst, __m128i base) noexcept {
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst), v);
                const unsigned mask =
                    static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(v, zero)))) ^ 0xFFu;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz + count),
                    _mm_add_epi16(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(NNZ.idx[mask])), base));
                count += __builtin_popcount(mask);
            };
            __m128i baseStm = _mm_setzero_si128();
            __m128i baseNtm = _mm_set1_epi16(static_cast<int16_t>(PAIRWISE_OUT / 4));
            uint32_t* dstStm = h32;
            uint32_t* dstNtm = h32 + PAIRWISE_OUT / 4;
            for (int j = 0; j < PAIRWISE_OUT; j += 32) {
                emit(block(accStm, j), dstStm, baseStm);
                emit(block(accNtm, j), dstNtm, baseNtm);
                dstStm += 8;
                dstNtm += 8;
                baseStm = _mm_add_epi16(baseStm, eight);
                baseNtm = _mm_add_epi16(baseNtm, eight);
            }
        }
    }

    // Input-driven dot product. By broadcasting the four bytes across every
    // lane, vpdpbusd's lane `o` already accumulates output `o`'s dot product:
    // no horizontal reductions at the end.
    // The list is padded to a multiple of four with the zero group, whose
    // weight row is zero too, so one loop shape covers every count. A separate
    // remainder loop made GCC shuffle six accumulators through copies on every
    // iteration of the main one.
    {
        h32[HIDDEN / 4] = 0;
        // Branchless: a data-dependent remainder costs a mispredict per call.
        nnz[count] = nnz[count + 1] = nnz[count + 2] = static_cast<NnzIdx>(HIDDEN / 4);
        count = (count + 3) & ~3;
        const int8_t* wT = &net.l1wT[outputBucket][0][0];
        // Explicit integer vpbroadcastd avoids clang emitting FP vbroadcastss
        // (which incurs an FP-to-INT domain-crossing penalty into vpdpbusd).
        const auto group = [&h32](uint32_t j) noexcept {
            __m256i v;
            asm("vpbroadcastd %1, %0" : "=x"(v) : "m"(h32[j]));
            return v;
        };
        // vpdpbusd accumulates in place. Through the intrinsic GCC 14 kept six
        // of the eight accumulators in other registers and copied them in and
        // out on every iteration (12 vmovdqa per 8 vpdpbusd); the asm operand
        // ties each accumulator to its register.
        const auto dp = [](__m256i& acc, __m256i v, const int8_t* w) noexcept {
            asm("%{vex%} vpdpbusd %2, %1, %0" : "+x"(acc) : "x"(v), "m"(*reinterpret_cast<const __m256i*>(w)));
        };
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int n = 0; n < count; n += 4) {
            const uint32_t j0 = nnz[n], j1 = nnz[n + 1], j2 = nnz[n + 2], j3 = nnz[n + 3];
            const int8_t* w0 = wT + static_cast<size_t>(j0) * (L1_SIZE * 4);
            const int8_t* w1 = wT + static_cast<size_t>(j1) * (L1_SIZE * 4);
            const int8_t* w2 = wT + static_cast<size_t>(j2) * (L1_SIZE * 4);
            const int8_t* w3 = wT + static_cast<size_t>(j3) * (L1_SIZE * 4);
            const __m256i v0 = group(j0), v1 = group(j1);
            const __m256i v2 = group(j2), v3 = group(j3);
            dp(a0, v0, w0); dp(a1, v0, w0 + 32);
            dp(a2, v1, w1); dp(a3, v1, w1 + 32);
            dp(a4, v2, w2); dp(a5, v2, w2 + 32);
            dp(a6, v3, w3); dp(a7, v3, w3 + 32);
        }
        const __m256i lo = _mm256_add_epi32(_mm256_add_epi32(a0, a2), _mm256_add_epi32(a4, a6));
        const __m256i hi = _mm256_add_epi32(_mm256_add_epi32(a1, a3), _mm256_add_epi32(a5, a7));
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums), lo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(sums + 8), hi);
    }
    static_assert(L1_SIZE == 16, "the sparse path keeps two accumulators of eight lanes");
#else
    // Without VNNI: i16 lanes, with the weights already widened at load time
    // (see l1w16 in loadFromMemory) to drop a cvtepi8_epi16 from the inner loop.
    // Here the loop stays output-driven: without vpdpbusd a four-byte group
    // cannot be broadcast across the lanes, and sparsity on i16 lanes would not
    // repay the cost of finding the non-zeros.
    //
    // Eight rows per group, each with its own accumulator: the dot product has
    // ~5 cycles of latency, and with few accumulators the iterations form
    // dependent chains that wait on latency instead of using throughput. Eight
    // is the useful maximum: at sixteen, the accumulators plus `h` no longer fit
    // in the sixteen ymm registers.
    constexpr int GROUP = 8;
    static_assert(L1_SIZE % GROUP == 0, "the loop handles GROUP outputs at a time");
    alignas(32) int16_t h16[HIDDEN];
    for (int j = 0; j < PAIRWISE_OUT; j += 16) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(h16 + j), pairwiseBlock(accStm, j));
        _mm256_store_si256(reinterpret_cast<__m256i*>(h16 + PAIRWISE_OUT + j), pairwiseBlock(accNtm, j));
    }

    for (int o = 0; o < L1_SIZE; o += GROUP) {
        __m256i a[GROUP];
        for (int g = 0; g < GROUP; ++g) a[g] = _mm256_setzero_si256();
        for (int i = 0; i < HIDDEN; i += 16) {
            const __m256i h = _mm256_load_si256(reinterpret_cast<const __m256i*>(h16 + i));
            for (int g = 0; g < GROUP; ++g) {
                const int16_t* row = net.l1w16[outputBucket][o + g];
                a[g] = _mm256_add_epi32(a[g], _mm256_madd_epi16(h,
                        _mm256_load_si256(reinterpret_cast<const __m256i*>(row + i))));
            }
        }
        for (int g = 0; g < GROUP; g += 4) reduce4(a[g], a[g + 1], a[g + 2], a[g + 3], sums + o + g);
    }
#endif

    return activateAndOutput(sums, net, outputBucket);
#endif
}

bool loadFromMemory(const unsigned char* data, size_t size, NetworkDeep& net) noexcept {
    const FileLayout layout = layoutForFileSize(size);
    const int buckets = layout.buckets;
    const bool threats = layout.threats;
    if (buckets == 0) return false;

    // The tail is "bullet" repeated: anything else means the layout has
    // drifted, and it is better to find out here than as a net that plays badly
    // for no apparent reason.
    const size_t payload = payloadBytes(buckets, threats);
    static const char kTag[] = "bullet";
    for (size_t i = payload; i < size; ++i) {
        if (data[i] != static_cast<unsigned char>(kTag[(i - payload) % 6])) return false;
    }

    // Fields are read in order: the struct matches the file's layout, but a
    // single bulk copy is NOT possible, because struct alignment can insert
    // padding between blocks that the file does not have.
    size_t off = 0;
    const auto rd = [&](void* dst, size_t bytes) noexcept {
        std::memcpy(dst, data + off, bytes);
        off += bytes;
    };
    rd(net.l0w, sizeof(net.l0w));
    rd(net.l0b, sizeof(net.l0b));
    // A legacy file's head b fills buckets [b*repeat, (b+1)*repeat).
    const int repeat = OUTPUT_BUCKETS / buckets;
    const auto heads = [&](auto& field) noexcept {
        for (int b = 0; b < buckets; ++b) {
            rd(&field[b * repeat], sizeof(field[0]));
            for (int r = 1; r < repeat; ++r)
                std::memcpy(&field[b * repeat + r], &field[b * repeat], sizeof(field[0]));
        }
    };
    heads(net.l1w);
    heads(net.l1b);
    heads(net.l2w);
    heads(net.l2b);
    net.fileBuckets = buckets;
    net.fileThreats = threats;
    net.l0t = allocateHugePages<int8_t>(THREAT_BYTES);
    if (net.l0t == nullptr) return false;
    if (threats) rd(net.l0t.get(), THREAT_BYTES);
    else std::memset(net.l0t.get(), 0, THREAT_BYTES);
#if defined(__AVX2__)
    // The layout Accumulator::applyThreatList reads: each 32-weight block as
    // 16-bit lanes holding weight i + 128 in the low byte, weight 16 + i in the high.
    for (size_t block = 0; block < THREAT_BYTES; block += 32) {
        int8_t* w = net.l0t.get() + block;
        int8_t lanes[32];
        for (int i = 0; i < 16; ++i) {
            lanes[2 * i] = static_cast<int8_t>(static_cast<uint8_t>(w[i]) ^ 0x80);
            lanes[2 * i + 1] = w[16 + i];
        }
        std::memcpy(w, lanes, sizeof(lanes));
    }
#endif

    // Derived, not read from the file.
    for (int b = 0; b < OUTPUT_BUCKETS; ++b)
        for (int o = 0; o < L1_SIZE; ++o)
            for (int i = 0; i < HIDDEN; ++i)
                net.l1w16[b][o][i] = net.l1w[b][o][i];

#if !defined(__AVX2__)
    // l1wT as forwardSse reads it: for each group of four inputs, two tables of
    // 16 outputs x 2 weights, one per pair of inputs.
    for (int b = 0; b < OUTPUT_BUCKETS; ++b)
        for (int g = 0; g < HIDDEN / 4; ++g)
            for (int o = 0; o < L1_SIZE; ++o)
                for (int k = 0; k < 4; ++k)
                    net.l1wT[b][g][(k / 2) * 2 * L1_SIZE + 2 * o + k % 2] = net.l1w[b][o][4 * g + k];
#else
    // l1wT: the same weights, indexed by GROUP OF FOUR INPUTS instead of by
    // output, so the sparse loop finds everything a group needs in 64
    // contiguous bytes. The two halves of those 64 bytes are the two vpdpbusd
    // operands: outputs 0-7 and outputs 8-15.
    //
    // PACKUS_MAP maps the position within the 32-wide block that the pairwise
    // pass writes to the originating neuron. Absorbing packus's lane swap here
    // is free and removes one vpermq per 32 outputs from the hot loop.
    for (int b = 0; b < OUTPUT_BUCKETS; ++b)
        std::memset(net.l1wT[b][HIDDEN / 4], 0, sizeof(net.l1wT[b][HIDDEN / 4]));
    for (int b = 0; b < OUTPUT_BUCKETS; ++b)
        for (int g = 0; g < HIDDEN / 4; ++g)
            for (int o = 0; o < L1_SIZE; ++o)
                for (int k = 0; k < 4; ++k) {
                    const int pos   = 4 * g + k;                       // position in the pairwise output
                    const int block = pos & ~31;                       // 32-wide block
                    const int src   = block + PACKUS_MAP[pos - block]; // source neuron
                    net.l1wT[b][g][(o & 7) * 4 + k + (o < 8 ? 0 : 32)] = net.l1w[b][o][src];
                }
#endif
    return true;
}

bool loadFromFile(const char* path, NetworkDeep& net) noexcept {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    const long size = std::ftell(f);
    std::rewind(f);
    if (size < 0 || layoutForFileSize(static_cast<size_t>(size)).buckets == 0) {
        std::fclose(f);
        return false;
    }
    std::vector<unsigned char> blob(static_cast<size_t>(size));
    const bool read = std::fread(blob.data(), 1, blob.size(), f) == blob.size();
    std::fclose(f);
    return read && loadFromMemory(blob.data(), blob.size(), net);
}

} // namespace NNUE::Deep
