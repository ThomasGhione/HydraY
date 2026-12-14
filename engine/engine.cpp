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

#include "engine.hpp"

#include <algorithm>

namespace engine {

void Engine::bindSearchRuntime() noexcept {
    searchRuntime.transpositionTable = &tt;
    searchRuntime.stopSearchRequested = &stopSearchRequested;
    searchRuntime.searchInterrupted = &searchInterrupted;
    searchRuntime.syzygyProber = &syzygyProber;
}

// The network must be active before construction: the board fills its
// accumulator when it is built.
Engine::Engine() {
    bindSearchRuntime();
}

void Engine::reset() noexcept {
    // A watchdog still running from an aborted search would stop the next one.
    timeManager.stop();
    board = chess::Board();
    searchRuntime = SearchRuntime{};
    searchRuntime.maxThreads = requestedThreads;
    bindSearchRuntime();
    Searcher::clearHelperHistories();
    tt.clear();
}

void Engine::prepareSearch() noexcept {
    stopSearchRequested.store(false, std::memory_order_relaxed);
    searchInterrupted.store(false, std::memory_order_relaxed);
    timeManager.clearPonderhit();
}

chess::Move Engine::search(const time::Limits& limits) noexcept {
    timeManager.init(limits, board.getActiveColor() == chess::Board::WHITE,
                     std::max(0, board.getFullMoveClock() - 1), &stopSearchRequested);

    // A depth limit keeps its cap, up to the deepest iteration the TT can
    // tell apart; a time-managed, infinite or node-bounded search deepens
    // until stopped. A bare `go` (or `go ponder` without a clock) has nothing
    // that would stop it, so it gets DEFAULT_DEPTH.
    const int targetDepth = (limits.maxDepth > 0)
        ? static_cast<int>(std::min<int64_t>(limits.maxDepth, MAX_ITERATION_DEPTH))
        : (timeManager.useTimeManagement() || limits.infinite || limits.maxNodes > 0) ? MAX_ITERATION_DEPTH
        : DEFAULT_DEPTH;

    searchRuntime.timeManager = &timeManager;
    searchRuntime.maxNodes    = limits.maxNodes;
    timeManager.start();

    chess::Board searchBoard = board;
    const chess::Move best = Searcher::searchBestMove(searchBoard, searchRuntime, targetDepth);

    timeManager.stop();
    searchRuntime.timeManager = nullptr;
    searchRuntime.maxNodes    = 0;
    return best;
}

} // namespace engine
