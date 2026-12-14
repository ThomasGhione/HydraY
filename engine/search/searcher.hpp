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

#include "../../board/board.hpp"
#include "../../tt/tt.hpp"
#include "../movelist.hpp"
#include "search_constants.hpp"
#include "searchruntime.hpp"
#include "../sort/sorter.hpp"

namespace engine {

// Drops every cached NNUE static eval. Must be called whenever the active
// network changes: the cached values belong to the previous net.
void clearEvalCache() noexcept;

namespace Searcher {

struct IterativeSearchResult {
    bool    completedAnyDepth {};
    bool    terminalRoot      {};
    // The root move came from the Syzygy DTZ ranking, not from a search:
    // completedDepth stays 0, so the Lazy SMP vote must not compare it.
    bool    tablebaseRoot     {};
    int     completedDepth    {};
    chess::Move bestMove      {};
    int32_t bestScore         {};
};

chess::Move searchBestMove(chess::Board& board, SearchRuntime& runtime,
                           int requestedDepth = DEFAULT_DEPTH) noexcept;

// Wipes the Lazy SMP helpers' histories, killers, countermoves and correction
// history. `ucinewgame` rebuilds the main runtime; the helpers' tables live in
// their slots and would carry the previous game into the next one.
void clearHelperHistories() noexcept;

IterativeSearchResult runIterativeDeepening(chess::Board& rootBoard, SearchRuntime& runtime,
                                            int startDepth, int targetDepth) noexcept;

// alreadyEntered: the caller (a depth-0 searchPosition) has counted the node
// and checked its draw rules.
int32_t quiescenceSearch(chess::Board& b, SearchRuntime& runtime, int32_t alpha, int32_t beta,
                         int ply, bool alreadyEntered = false) noexcept;

} // namespace Searcher

} // namespace engine
