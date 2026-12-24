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

#include "../board/board.hpp"
#include "../tt/tt.hpp"

#include "search/searcher.hpp"
#include "time/time_manager.hpp"
#include "syzygy/syzygy.hpp"

namespace engine {

// The network must be active before construction: the board fills its
// accumulator when it is built.
class Engine final {
public:
    void reset() noexcept;
    // Clears the stop flags and any stale ponderhit. The UCI reader thread calls
    // it before starting the search thread, so a `stop` right after `go` is kept.
    void prepareSearch() noexcept;
    // `searchMoves`, when not empty, restricts the root to those moves.
    chess::Move search(const time::Limits& limits, const MoveList& searchMoves = {}) noexcept;
    void stop() noexcept { stopSearchRequested.store(true, std::memory_order_release); }

    chess::Board board;
    SearchRuntime searchRuntime = boundRuntime(1);
    // UCI `Threads` and `MultiPV`; they survive reset().
    int requestedThreads = 1;
    int multiPv = 1;
    syzygy::SyzygyProber syzygyProber;
    TT tt;
    time::TimeManager timeManager;

private:
    std::atomic<bool> stopSearchRequested {false};
    std::atomic<bool> searchInterrupted {false};

    // A fresh runtime on this engine's TT, stop flags and tables.
    SearchRuntime boundRuntime(int threads) noexcept {
        return {.maxThreads = threads, .transpositionTable = &tt, .stopSearchRequested = &stopSearchRequested,
                .searchInterrupted = &searchInterrupted, .syzygyProber = &syzygyProber};
    }
};

} // namespace engine
