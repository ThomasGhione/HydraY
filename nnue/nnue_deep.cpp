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
#include "simd.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>

namespace NNUE::Deep {

using namespace simd;

namespace {

// Exact half-away-from-zero round to int32 (bit-identical to std::lround for
// every finite float in int32 range, verified exhaustively over all 2.5B floats
// with |x| < 2^23; floats >= 2^23 are already exact integers and unchanged by +half).
[[nodiscard]] inline int32_t fastLround(float x) noexcept {
    return static_cast<int32_t>(x + std::copysign(0x1.fffffep-2f, x));
}

} // namespace

int32_t forwardScalar(const NetworkDeep& net,
                      const int16_t* accStm, const int16_t* accNtm,
                      int outputBucket) noexcept {
    int32_t hl1[HIDDEN];
    pairwise(accStm, hl1);
    pairwise(accNtm, hl1 + PAIRWISE_OUT);

    float y = net.l2b[outputBucket];
    for (int o = 0; o < L1_SIZE; ++o) {
        const int32_t sum = std::inner_product(hl1, hl1 + HIDDEN, net.l1w[outputBucket][o], int32_t{0});
        y += screlu(static_cast<float>(sum) / static_cast<float>(QA * QB) + net.l1b[outputBucket][o]) * net.l2w[outputBucket][o];
    }
    return fastLround(y * net.outputScale);
}

// ---------------------------------------------------------------------------
// Vectorised forward
//
// One source for SSE4.1 and AVX2, at the register width of simd.hpp; the l1
// product alone has a second form, for AVX-VNNI.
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
//   - AVX-VNNI `dpbusd`: accumulates in i32, four multiplications per lane;
//   - `madd_epi16`: accumulates in i32, two per lane.
// The first is twice as fast but needs a CPU that supports it, hence the
// fallback and the requirement that the two paths be checked against each
// other. Both visit only the non-zero groups of inputs.
// ---------------------------------------------------------------------------

#if defined(__SSE4_1__)

namespace {

// For every mask of a register's groups of four bytes, the positions of the
// set bits. Turns a movemask result into the list of non-zero groups in one
// step. All indices plus the zero-padding slot (HIDDEN / 4) fit in a byte, so
// emit adds bases as one 64-bit op.
using NnzIdx = uint8_t;
static_assert(HIDDEN / 4 <= 255, "group indices must fit in NnzIdx");
inline constexpr int GROUPS = BYTES / 4;
inline constexpr auto NNZ = pieces::table<1 << GROUPS>([](int m) {
    std::array<NnzIdx, 8> idx{};
    for (int b = 0, c = 0; b < 8; ++b)
        if ((m & (1 << b)) != 0) idx[c++] = static_cast<NnzIdx>(b);
    return idx;
});

// SCReLU + l2w elementwise products over all L1_SIZE outputs, then exact
// sequential summation in order 0..L1_SIZE-1 so the result stays bit-identical
// to forwardScalar's IEEE-754 accumulation.
inline int32_t activateAndOutput(const int32_t* sums, const NetworkDeep& net, int outputBucket) noexcept {
    alignas(32) float prod[L1_SIZE];
    for (int o = 0; o < L1_SIZE; o += GROUPS) {
        F32 z = __builtin_convertvector(loadBits<I32>(sums + o), F32) / static_cast<float>(QA * QB)
              + loadBits<F32>(net.l1b[outputBucket] + o);
        z = minps(maxps(z, F32{}), F32{} + 1.0f);
        store(prod + o, z * z * loadBits<F32>(net.l2w[outputBucket] + o));
    }
    float y = net.l2b[outputBucket];
    for (int o = 0; o < L1_SIZE; ++o) y += prod[o];
    return fastLround(y * net.outputScale);
}
static_assert(L1_SIZE % GROUPS == 0, "activateAndOutput works a register at a time");

} // namespace
#endif // __SSE4_1__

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
#if !defined(__SSE4_1__)
    return forwardScalar(net, accStm, accNtm, outputBucket);
#else
    alignas(32) int32_t sums[L1_SIZE];

    // Pairwise: clamp via packus, product on u16 lanes.
    //
    // packus_epi16 saturates UNSIGNED, which is exactly clamp(x, 0, 255) -- the
    // CReLU -- over two registers in ONE instruction, where min+max needed four. It
    // costs four unpacks to widen back to u16 and multiply, and the balance is
    // still favourable.
    //
    // The byte order it produces is not the source order (packus works per
    // 128-bit lane) and is NOT straightened out: putting it back would cost one
    // vpermq per 32 outputs. The swap is absorbed once and for all into l1wT at
    // load time instead.
    //
    // The indices of the NON-zero groups are collected HERE, not in a second
    // pass: the block is already in a register, whereas a separate pass
    // had to re-read the whole buffer and pay for its own loop.
    //
    // WARNING: the index store writes EIGHT at a time even when the block holds
    // fewer. It is in bounds because before the k-th emission count <= GROUPS * k,
    // so the last one ends at most eight past HIDDEN/4 - GROUPS; the padding
    // below writes three past the count. Changing the block size without redoing that arithmetic overruns
    // the array.
    // The pairwise bytes are kept as four-byte groups: the dot product
    // broadcasts one group at a time, and indexing a uint32_t array lets that
    // be a single scaled load. Slot HIDDEN / 4 is a zero group used as padding.
    alignas(32) uint32_t h32[HIDDEN / 4 + 1];
    alignas(32) NnzIdx nnz[HIDDEN / 4 + 8];
    int count = 0;
    {
        const Bits ones = as<Bits>(U16{} + 0x0101);
        const auto lanes = [](const int16_t* at) noexcept { return as<Bits>(load(at)); };
        const auto block = [&](const int16_t* acc, int j) noexcept {
            const Bits a = packus(lanes(acc + j), lanes(acc + j + LANES));
            const Bits b = packus(lanes(acc + j + PAIRWISE_OUT), lanes(acc + j + PAIRWISE_OUT + LANES));
            // With a, b in [0, 255], a*b/255 (truncating) equals
            // (257a * (256b + 1)) >> 24, checked for all 65,536 pairs. Both
            // factors are byte interleavings, so one mulhi replaces the
            // mullo + mulhi of the direct form.
            const auto half = [&](auto unpack) noexcept {
                return as<Bits>(as<U16>(mulhi(unpack(a, a), unpack(ones, b))) >> 8);
            };
            return packus(half(unpacklo), half(unpackhi));
        };

        constexpr uint64_t STEP = 0x0101010101010101ULL * GROUPS;
        uint64_t baseStm = 0ULL;
        uint64_t baseNtm = 0x0101010101010101ULL * static_cast<uint64_t>(PAIRWISE_OUT / 4);
        const auto emit = [&](Bits v, uint32_t* dst, uint64_t base) noexcept {
            store(dst, v);
            const auto mask = static_cast<unsigned>(movemask(as<F32>(as<I32>(v) == 0))) ^ ((1U << GROUPS) - 1);
            // Each byte of NNZ[mask] is <= 7 and base byte is <= HIDDEN/4 - 8 <= 247,
            // so the 8 byte additions never carry across lanes.
            uint64_t packed;
            std::memcpy(&packed, NNZ[mask].data(), sizeof(packed));
            packed += base;
            std::memcpy(nnz + count, &packed, sizeof(packed));
            count += __builtin_popcount(mask);
        };
        uint32_t* dstStm = h32;
        uint32_t* dstNtm = h32 + PAIRWISE_OUT / 4;
        for (int j = 0; j < PAIRWISE_OUT; j += BYTES) {
            emit(block(accStm, j), dstStm, baseStm);
            emit(block(accNtm, j), dstNtm, baseNtm);
            dstStm += GROUPS;
            dstNtm += GROUPS;
            baseStm += STEP;
            baseNtm += STEP;
        }
    }

#if defined(__AVXVNNI__)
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
#else
    // Without VNNI the same groups go through pmaddwd, which is exact where
    // maddubs would saturate: the four inputs as i16 in every 64-bit lane, the
    // weights of four outputs widened beside them. A lane then holds half of an
    // output's sum, and hadd joins the halves at the end.
    {
        constexpr int REGS = 4 * L1_SIZE / LANES;
        I32 q[REGS] = {};
        #pragma GCC unroll 2
        for (int n = 0; n < count; ++n) {
            const uint32_t j = nnz[n];
            const Bits in = broadcast8(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(static_cast<int>(h32[j]))));
            const int8_t* w = net.l1wT[outputBucket][j];
            for (int k = 0; k < REGS; ++k) q[k] += as<I32>(madd(in, as<Bits>(load(w + LANES * k))));
        }
        for (int k = 0; k < REGS; k += 2)
            store(sums + GROUPS * k / 2, inOrder(hadd(as<Bits>(q[k]), as<Bits>(q[k + 1]))));
    }
#endif
    static_assert(L1_SIZE == 16, "the sparse path works on two halves of eight outputs");

    return activateAndOutput(sums, net, outputBucket);
#endif
}

bool loadFromMemory(const unsigned char* data, size_t size, NetworkDeep& net) noexcept {
    const auto [buckets, threats] = layoutForFileSize(size);
    if (buckets == 0) return false;

    // The tail is "bullet" repeated: anything else means the layout has
    // drifted, and it is better to find out here than as a net that plays badly
    // for no apparent reason.
    const size_t payload = payloadBytes(buckets, threats);
    for (size_t i = payload; i < size; ++i) {
        if (data[i] != static_cast<unsigned char>(PAD_TAG[(i - payload) % 6])) return false;
    }

    // Fields are read in order: the struct matches the file's layout, but a
    // single bulk copy is NOT possible, because struct alignment can insert
    // padding between blocks that the file does not have.
    size_t off = 0;
    const auto rd = [&](void* dst, size_t bytes, int copies = 1) noexcept {
        for (int c = 0; c < copies; ++c) std::memcpy(static_cast<char*>(dst) + c * bytes, data + off, bytes);
        off += bytes;
    };
    forEachFileBlock(net, buckets, rd);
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

    // Derived, not read from the file: l1wT holds l1w by GROUP OF FOUR INPUTS
    // instead of by output, so the sparse loop finds everything a group needs
    // in contiguous bytes. neuron(pos) is the source of pairwise position pos,
    // which 32-byte packs do not leave in order.
    const auto neuron = [](int pos) { return BYTES == 32 ? (pos & ~31) + PACKUS_MAP[pos & 31] : pos; };
    for (int b = 0; b < OUTPUT_BUCKETS; ++b)
        std::memset(net.l1wT[b][HIDDEN / 4], 0, sizeof(net.l1wT[b][HIDDEN / 4]));
    for (int b = 0; b < OUTPUT_BUCKETS; ++b)
        for (int g = 0; g < HIDDEN / 4; ++g)
            for (int o = 0; o < L1_SIZE; ++o)
                for (int k = 0; k < 4; ++k) net.l1wT[b][g][4 * o + k] = net.l1w[b][o][neuron(4 * g + k)];
    return true;
}

bool loadFromFile(const char* path, NetworkDeep& net) noexcept {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = in ? static_cast<std::streamoff>(in.tellg()) : -1;
    if (size < 0 || layoutForFileSize(static_cast<size_t>(size)).buckets == 0) return false;
    std::vector<unsigned char> blob(static_cast<size_t>(size));
    in.seekg(0);
    return in.read(reinterpret_cast<char*>(blob.data()), size) && loadFromMemory(blob.data(), blob.size(), net);
}

} // namespace NNUE::Deep
