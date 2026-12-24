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

#include <atomic>
#include <cstdint>
#include <cstring>

#include "../../board/board.hpp"
#include "../../tt/tt.hpp"
#include "../movelist.hpp"
#include "../syzygy/syzygy.hpp"
#include "corrhist.hpp"
#include "search_constants.hpp"

namespace engine {

namespace time { class TimeManager; }

struct SearchRuntime {
    // --- Search state ---
    // Bumped once per node by the owning thread only; the UCI info line sums
    // it across threads, so concurrent access goes through relaxed atomic_ref.
    uint64_t nodesSearched = 0;
    int      depth         = DEFAULT_DEPTH;
    int32_t  eval          = 0;
    int      maxThreads    = 1;
    bool     emitUciInfo   = false;
    // Lazy SMP helper thread: skips the Syzygy root probe (tb_probe_root is
    // main-thread-only in Fathom) and never writes to stdout.
    bool     isHelper      = false;
    // Lazy SMP depth diversification: a helper skips depth d when
    // ((d + phase) / size) is odd, so the threads spread over depths instead of
    // moving in lockstep. Size 0 (the main thread) never skips.
    int      depthSkipSize  = 0;
    int      depthSkipPhase = 0;
    // UCI `go nodes N` (0 = unlimited), checked at every node; each Lazy SMP
    // helper bounds itself by it too.
    uint64_t maxNodes      = 0;
    // Each ancestor writes evalStack[ply] before its grandchild two plies down
    // reads it. Slot 0 is the root, which never runs through searchPosition, so
    // getBestMove seeds it. Members rather than thread_local: mingw emulates TLS
    // with a function call per access.
    int32_t  evalStack[MAX_PLY] {};

    // --- Heuristics ---
    // [ply][slot]: both killers of a ply share a cache line.
    chess::Move killerMoves[MAX_PLY][2] {};
    // Butterfly history, [side][from attacked][to attacked][from][to] by the opponent.
    int16_t  history[2][2][2][64][64] {};
    uint16_t counterMoves[64][64] {};
    int16_t  captureHistory[2][64][7][CAPTURE_HISTORY_SLOTS] {};
    // Continuation histories (layout at contHistIndex): 576 KiB each per thread.
    int16_t  contHist[CONT_N][2 * CONT_HIST_PIECE_TYPES * 64 * CONT_HIST_ROW_SIZE] {};
    // contHistRow of the move made at each ply of the line, -1 for a null move.
    int16_t  contRowStack[MAX_PLY + 1] {};
    // Static-eval correction; never decayed between searches, only cleared.
    CorrectionHistory corrHist {};

    // --- External coordination ---
    TT*       transpositionTable     = nullptr;
    std::atomic<bool>*        stopSearchRequested    = nullptr;
    std::atomic<bool>*        searchInterrupted      = nullptr;
    // Null for the helpers, datagen and the tests.
    time::TimeManager*        timeManager            = nullptr;
    syzygy::SyzygyProber*     syzygyProber           = nullptr;
    // A tables-off search of a tablebase-drawn root has stored eval scores in the TT.
    bool                      tbOffScoresInTT        = false;
    // Not empty at a tablebase-drawn root: the drawing moves, the only ones the
    // root searches (searchBestMove fills it, the tables are off meanwhile).
    MoveList                  tbDrawMoves {};
    // UCI `go searchmoves`: the only root moves allowed, all when empty.
    MoveList                  searchMoves {};

    // --- UCI reports and options, last: the tables above keep their place ---
    // Positions scored by the tables; counted and read like nodesSearched.
    uint64_t tbHits        = 0;
    int      selDepth      = 0;     // the deepest PV node of the current iteration
    int      multiPv       = 1;     // UCI `MultiPV`: root lines searched per depth
    int      mateLimit     = 0;     // UCI `go mate N`, 0 = none

    [[nodiscard]] inline bool shouldAbort() const noexcept {
        return stopSearchRequested != nullptr
            && stopSearchRequested->load(std::memory_order_acquire);
    }

    inline void markInterrupted() noexcept {
        if (searchInterrupted != nullptr)
            searchInterrupted->store(true, std::memory_order_relaxed);
    }

    [[nodiscard]] inline bool isInterrupted() const noexcept {
        return searchInterrupted != nullptr
            && searchInterrupted->load(std::memory_order_relaxed);
    }

    inline void clearInterrupted() noexcept {
        if (searchInterrupted != nullptr)
            searchInterrupted->store(false, std::memory_order_relaxed);
    }

    // Full wipe. softResetHistory only halves, so a benchmark game would still
    // inherit the previous one; see --seed in datagen.cpp.
    inline void clearHistory() noexcept {
        for (auto& ply : killerMoves) ply[0] = ply[1] = chess::Move{};
        [](auto&... tables) { (std::memset(&tables, 0, sizeof(tables)), ...); }(
            history, counterMoves, captureHistory, contHist);
        corrHist.clear();
    }

    // Halves every history cell before a search: old knowledge fades.
    inline void softResetHistory() noexcept {
        const auto halve = [](auto& table) {
            int16_t* cells = reinterpret_cast<int16_t*>(&table);
            #pragma omp simd
            for (size_t i = 0; i < sizeof(table) / sizeof(int16_t); ++i) cells[i] >>= 1;
        };
        [&](auto&... tables) { (halve(tables), ...); }(history, contHist, captureHistory);
    }
};

} // namespace engine
