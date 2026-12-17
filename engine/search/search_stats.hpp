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

// Search counters for a measurement build: compile with -DSEARCH_STATS.
// Without it kSearchStats is false and every counting site compiles away.
#ifdef SEARCH_STATS
inline constexpr bool kSearchStats = true;
#else
inline constexpr bool kSearchStats = false;
#endif

// Sanity reports of a debug build (bare `make`, `make debug`, the tests).
#ifdef DEBUG
inline constexpr bool kDebugChecks = true;
#else
inline constexpr bool kDebugChecks = false;
#endif

struct SearchStats {
    uint64_t mainNodes, qNodes;
    uint64_t ttProbes, ttHits, ttCuts;
    uint64_t cutNodes, cutFirst, cutIndexSum, noCutNodes;
    uint64_t lmrSearches, lmrResearches, lmrReductionSum;
    uint64_t prunedLmp, prunedFutility, prunedHistory, prunedSee;
    uint64_t nmpTries, nmpCuts, rfpCuts, probcutCuts;
};

// One set per search thread; the report covers the main thread only.
inline thread_local SearchStats gSearchStats{};

// Adds each n (1 unless given) to its counter, so that one statement counts
// several: if constexpr (kSearchStats) tally(&SearchStats::a, 1, &SearchStats::b, x).
template<typename... More>
inline void tally(uint64_t SearchStats::* counter, uint64_t n = 1, More... more) noexcept {
    gSearchStats.*counter += n;
    if constexpr (sizeof...(more) > 0) tally(more...);
}
