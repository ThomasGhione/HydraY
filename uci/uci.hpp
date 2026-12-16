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

#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

namespace engine { class Engine; }

namespace uci {

class UCI {
public:
    explicit UCI(engine::Engine& e) : engine(e) {}
    ~UCI() noexcept { stopSearch(false); }

    [[noreturn]] void mainLoop() noexcept;
    void parseCommand(const std::string& command) noexcept;

private:
    engine::Engine& engine;
    std::thread searchThread;
    std::mutex searchMutex;
    std::string searchBestMove = "0000";
    bool searchHold = false; // go ponder, go infinite: bestmove waits for ponderhit or stop
    bool searchDone = false;
    bool searchPrinted = true;

    void uci() noexcept;
    void setOption(std::istringstream& is) noexcept;
    void position(std::istringstream& is) noexcept;
    void go(std::istringstream& is) noexcept;
    void ponderhit() noexcept;
    void stopSearch(bool printBestMove) noexcept;
    void emitBestMove(std::string_view move) noexcept; // caller must hold searchMutex
};

}
