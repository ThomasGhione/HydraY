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

// A position for the offline tools, from a FEN or a bulletformat record, and
// its two accumulators, piece and threat features, without a Board: a literal
// translation of sanity_deep.rs and threats.rs. In the engine, Board does this
// work through accumulator.hpp. If it is wrong, the comparisons with the
// oracle fail at once.

#include "../bulletformat.hpp"
#include "../network_deep.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE::Deep::tools {

using Record = BulletRecord;

// The engine's slider tables, filled before main as Board does.
inline const bool sliderTablesReady = (pieces::Rook::init(), pieces::Bishop::init(), true);

// The squares piece (0-11) on LERF square sq attacks with occ as the blockers.
inline uint64_t pieceAttacksLerf(int piece, int sq, uint64_t occ) noexcept {
    const auto e = static_cast<uint8_t>(sq ^ 56);
    const uint64_t o = std::byteswap(occ);
    switch (piece % 6) {
        case threats::BISHOP: return std::byteswap(pieces::Bishop::attacks(e, o));
        case threats::ROOK:   return std::byteswap(pieces::Rook::attacks(e, o));
        case threats::QUEEN:  return std::byteswap(pieces::Bishop::attacks(e, o) | pieces::Rook::attacks(e, o));
        default:              return threats::EMPTY_BOARD_ATTACKS[piece][sq];
    }
}

struct PieceEntry {
    uint8_t type;
    bool    isOpp;
    uint8_t sq; // LERF in stm view
};

// The pieces in the side to move's view, and the king basis of the two
// perspectives: the side to move's and the opponent's.
struct NormPos {
    int        flip[2] = {}, base[2] = {};
    int        outBucket = 0;
    int        count = 0;
    PieceEntry pieces[64]{};

    // Call last: the kings, each in its own view, and the piece count's bucket.
    void finish(int ownUs, int ownThem) noexcept {
        for (int p = 0; p < 2; ++p) {
            flip[p] = kingFlip(p ? ownThem : ownUs);
            base[p] = kingFeatureBase(p ? ownThem : ownUs);
        }
        outBucket = (count - 2) / BUCKET_DIVISOR;
    }
    // Piece i as perspective p sees it: its index (0-11, own pieces first) and square.
    struct View { uint8_t piece, sq; };
    View view(int p, int i) const noexcept {
        const PieceEntry& e = pieces[i];
        return {static_cast<uint8_t>((e.isOpp != (p == 1) ? 6 : 0) + e.type), static_cast<uint8_t>(e.sq ^ (p ? 56 : 0) ^ flip[p])};
    }
    // The l0 row of piece i in perspective p.
    int feature(int p, int i) const noexcept { return base[p] + view(p, i).piece * 64 + view(p, i).sq; }
};

// False on a malformed FEN (a missing king).
inline bool parseFenNormPos(const std::string& fen, NormPos& out) noexcept {
    const size_t sp = fen.find(' ');
    const bool blackToMove = sp != std::string::npos && sp + 1 < fen.size() && fen[sp + 1] == 'b';
    out = {};
    int wk = -1, bk = -1;
    int rank = 7, file = 0;
    for (const char c : fen.substr(0, sp)) {
        if (c == '/') { --rank; file = 0; continue; }
        if (c >= '1' && c <= '8') { file += c - '0'; continue; }
        const size_t letter = std::string_view("pnbrqk").find(ascii::toLower(c));
        if (letter == std::string_view::npos || rank < 0 || file < 0 || file >= 8) return false;
        const int type = static_cast<int>(letter);
        const bool isBlack = c >= 'a';
        const int sq = rank * 8 + file++;
        if (type == 5) (isBlack ? bk : wk) = sq;
        out.pieces[out.count++] = {static_cast<uint8_t>(type), isBlack != blackToMove,
                                   static_cast<uint8_t>(blackToMove ? sq ^ 56 : sq)};
    }
    if (wk < 0 || bk < 0) return false;
    out.finish(blackToMove ? bk ^ 56 : wk, blackToMove ? wk : bk ^ 56);
    return true;
}

// Records are stored in the stm frame: the stm's king is ksq, and oppKsq is
// already the opponent king in its own view.
inline NormPos recordToNormPos(const Record& r) noexcept {
    NormPos out;
    for (const int sq : pieces::bits(r.occ)) {
        if (out.count >= 32) break;
        const uint8_t nibble = (r.pcs[out.count / 2] >> (4 * (out.count & 1))) & 0xF;
        out.pieces[out.count++] = {static_cast<uint8_t>(nibble & 7), (nibble & 8) != 0, static_cast<uint8_t>(sq)};
    }
    out.finish(r.ksq, r.oppKsq);
    return out;
}

// Calls f(us, them) with the l0 row of each perspective for every piece.
template<class F>
void forEachFeature(const NormPos& pos, F&& f) {
    for (int i = 0; i < pos.count; ++i) f(pos.feature(0, i), pos.feature(1, i));
}

// Up to `count` records from record `offset` of a file, fewer at its end.
inline std::vector<Record> readRecords(const char* path, uint64_t offset, uint64_t count) {
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(offset * sizeof(Record)));
    std::vector<Record> recs(count);
    in.read(reinterpret_cast<char*>(recs.data()), static_cast<std::streamsize>(count * sizeof(Record)));
    recs.resize(static_cast<size_t>(in.gcount()) / sizeof(Record));
    return recs;
}

inline bool isBinaryPositionsFile(const char* path) {
    const std::string s(path);
    if (s.ends_with(".bin")) return true;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const auto sz = in.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) % sizeof(Record) != 0) return false;
    in.seekg(0);
    char buf[512];
    in.read(buf, std::min<std::streamsize>(sizeof(buf), sz));
    return std::any_of(buf, buf + in.gcount(), [](unsigned char ch) {
        return ch == 0 || (ch < 0x20 && ch != '\n' && ch != '\r' && ch != '\t');
    });
}

// One FEN per line, or bulletformat records (default cap 20,000).
inline std::vector<NormPos> loadPositions(const char* path, uint64_t limit, bool& isBinaryOut) {
    std::vector<NormPos> positions;
    isBinaryOut = isBinaryPositionsFile(path);
    if (isBinaryOut) {
        for (const Record& r : readRecords(path, 0, limit > 0 ? limit : 20000ULL)) positions.push_back(recordToNormPos(r));
        return positions;
    }
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line) && (limit == 0 || positions.size() < limit)) {
        NormPos pos;
        if (!line.empty() && line[0] != '#' && parseFenNormPos(line, pos)) positions.push_back(pos);
    }
    return positions;
}

// dst += w over HIDDEN lanes: i16 piece rows and i8 threat rows.
template<typename W>
inline void addRow(int16_t* __restrict dst, const W* __restrict w) noexcept {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 16) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + i));
        const __m256i b = sizeof(W) == 1 ? _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)))
                                         : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(a, b));
    }
#else
    for (int i = 0; i < HIDDEN; ++i) dst[i] = static_cast<int16_t>(dst[i] + w[i]);
#endif
}

// The threats of the piece on sqView, in one perspective's view (board and occ).
inline void addThreatPerspective(const uint8_t* board, uint64_t occ, uint8_t sqView, uint8_t pieceView,
                                 const int8_t* rawL0t, int16_t* __restrict acc) noexcept {
    const auto& rowPairs = threats::TABLE.pairBase[pieceView];
    for (const int to : pieces::bits(pieceAttacksLerf(pieceView, sqView, occ) & occ)) {
        uint32_t feat = 0;
        const uint16_t base = rowPairs[board[to]];
        if (base != threats::INVALID_PAIR_BASE && threats::tryIndexBase(base + sqView, to, feat))
            addRow(acc, rawL0t + static_cast<size_t>(feat) * HIDDEN);
    }
}

// Both accumulators of pos: modular i16 piece rows, plus the threat rows when
// rawL0t (the on-disk i8 weights) is given.
inline void accumulatePos(const NetworkDeep& net, const int8_t* rawL0t, const NormPos& pos,
                          int16_t* __restrict us, int16_t* __restrict them) noexcept {
    int16_t* const accs[2] = {us, them};
    for (int p = 0; p < 2; ++p) {
        std::memcpy(accs[p], net.l0b, sizeof(net.l0b));
        uint8_t board[64];
        uint64_t occ = 0;
        for (int i = 0; i < pos.count; ++i) {
            addRow(accs[p], net.l0w[pos.feature(p, i)]);
            const auto [piece, sq] = pos.view(p, i);
            board[sq] = piece;
            occ |= 1ULL << sq;
        }
        if (rawL0t == nullptr) continue;
        for (int i = 0; i < pos.count; ++i) {
            const auto [piece, sq] = pos.view(p, i);
            addThreatPerspective(board, occ, sq, piece, rawL0t, accs[p]);
        }
    }
}

// Loads a net via the official loader and also keeps the on-disk i8 threat
// weights, which loadFromMemory rearranges into the AVX2 lane order.
inline bool loadNetAndRawThreats(const char* path, NetworkDeep& net, std::vector<int8_t>& rawL0t) {
    std::ifstream nf(path, std::ios::binary | std::ios::ate);
    const auto sz = nf.tellg();
    if (!nf || sz <= 0) return false;
    std::vector<unsigned char> blob(static_cast<size_t>(sz));
    nf.seekg(0);
    if (!nf.read(reinterpret_cast<char*>(blob.data()), sz) || !loadFromMemory(blob.data(), blob.size(), net)) return false;
    const size_t off = payloadBytes(net.fileBuckets, false);
    rawL0t.assign(net.fileThreats ? blob.begin() + static_cast<std::ptrdiff_t>(off) : blob.end(),
                  net.fileThreats ? blob.begin() + static_cast<std::ptrdiff_t>(off + THREAT_BYTES) : blob.end());
    return true;
}

// Prints the printf-style message to stderr and returns code.
template<class R>
[[gnu::format(printf, 2, 3)]] R fail(R code, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    return code;
}

inline double sigmoid(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

// A command-line value as the type of out; false on a malformed uint64_t.
template<typename T>
bool parseValue(const char* s, T& out) {
    if constexpr (std::is_same_v<T, uint64_t>) return std::from_chars(s, s + std::strlen(s), out).ec == std::errc{};
    else if constexpr (std::is_same_v<T, std::string>) out = s;
    else if constexpr (std::is_floating_point_v<T>) out = std::atof(s);
    else out = std::atoi(s);
    return true;
}

// "--name value" on the command line and the field it sets.
template<typename T> struct Option { std::string_view name; T& field; };

// argv from `first` on as options, in any order. False if one is unknown or malformed.
template<typename... T>
bool parseOptions(int argc, char** argv, int first, Option<T>... options) {
    for (int i = first; i < argc; i += 2) {
        bool ok = true;
        if (i + 1 == argc || !((argv[i] == options.name && (ok = parseValue(argv[i + 1], options.field), true)) || ...))
            return fail(false, "unknown option: %s\n", argv[i]);
        if (!ok) return false;
    }
    return true;
}

} // namespace NNUE::Deep::tools
