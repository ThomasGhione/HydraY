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

#include <iostream>
#include <mutex>
#include <string_view>

namespace uci {

// stdout has two writers in UCI mode: the command reader (readyok, option
// replies, bestmove on stop) and the search thread (info, bestmove). main()
// turns stdio sync off, so std::cout has no lock of its own: a `readyok`
// written while the search thread is still inside its `bestmove` flush gets
// the old buffer re-sent ahead of it, or is dropped when that flush resets
// the buffer. Every write goes through here as one complete, flushed block.
inline void emit(std::string_view text) noexcept {
    static std::mutex outputMutex;
    const std::lock_guard<std::mutex> lock(outputMutex);
    std::cout << text;
    std::cout.flush();
}

} // namespace uci
