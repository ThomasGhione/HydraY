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

#include "uci.hpp"

#include "../ascii_utils.hpp"
#include "../engine/engine.hpp"
#include "../engine/sort/move_generator.hpp"
#include "../nnue/nnue.hpp"
#include "output.hpp"

#include <omp.h>

#include <format>
#include <iostream>

namespace {
    using engine::MoveGenerator::playIfLegal;

    // "RfpMarginPerDepth", "RFP_MARGIN_PER_DEPTH" and "rfp margin per depth"
    // all name the same option.
    std::string normalizedOptionName(std::string_view optionName) {
        std::string normalized;
        for (const char c : optionName) {
            if (c != ' ' && c != '_' && c != '-') normalized += ascii::toLower(c);
        }
        return normalized;
    }

    // RFP_MARGIN_PER_DEPTH -> RfpMarginPerDepth (every spin name is upper case)
    std::string optionDisplayName(std::string_view key) {
        std::string display;
        bool upperNext = true;
        for (const char c : key) {
            if (c != '_') display += upperNext ? c : ascii::toLower(c);
            upperNext = c == '_';
        }
        return display;
    }

    // The CPUs in the affinity mask, up to what the search can start.
    int maxThreads() noexcept {
        return std::min(omp_get_max_threads(), engine::MAX_HELPER_THREADS + 1);
    }

    // Coordinate notation; Move{} when the token is no move.
    chess::Move parseMove(const std::string& token) {
        if (token.size() < 4) return {};
        const chess::Square from = chess::parseSquare(token.substr(0, 2)), to = chess::parseSquare(token.substr(2, 2));
        if (!chess::isValidSquare(from) || !chess::isValidSquare(to)) return {};
        return {from, to, token.size() > 4 ? chess::Move::promotionTypeFromChar(token[4]) : uint8_t{0}};
    }

    std::string ponderSuffix(const engine::Engine& engine, const chess::Move& bestMove) noexcept {
        chess::Board board = engine.board;
        if (!playIfLegal(board, bestMove)) return {};

        const chess::Move ponderMove = engine.tt.probeDecodedMove(board.getHash());
        return chess::isValidSquare(ponderMove.from) && playIfLegal(board, ponderMove)
            ? " ponder " + ponderMove.toUCIString() : std::string{};
    }

}

namespace uci {
    void UCI::emitBestMove(std::string_view move) noexcept {
        emit("bestmove " + std::string(move) + '\n');
        searchPrinted = true;
    }

    void UCI::stopSearch(bool printBestMove) noexcept {
        engine.stop();
        if (searchThread.joinable()) searchThread.join();

        std::lock_guard<std::mutex> lock(searchMutex);
        if (printBestMove && !searchPrinted) emitBestMove(searchBestMove);
    }

    [[noreturn]] void UCI::mainLoop() noexcept {
        std::string command;
        while (std::getline(std::cin, command)) parseCommand(command);
        // EOF is an implicit quit, as in Stockfish: exit() destroys the network
        // a running search still reads, so stop and join the search first.
        stopSearch(true);
        std::exit(EXIT_SUCCESS);
    }

    void UCI::parseCommand(const std::string& command) noexcept {
        std::istringstream is(command);
        std::string token;
        is >> token;
        if (token == "quit") {
            stopSearch(true);
            std::exit(EXIT_SUCCESS);
        }
        if (token == "uci") uci();
        else if (token == "isready") emit("readyok\n");
        else if (token == "stop") stopSearch(true);
        else if (token == "ponderhit") ponderhit();
        else if (token == "ucinewgame") {
            stopSearch(false);
            engine.reset();
        }
        else if (token == "setoption") setOption(is);
        else if (token == "position") position(is);
        else if (token == "go") go(is);
    }

    void UCI::uci() noexcept {
        std::string out = std::format(
            "id name HydraY 5.0.2\n"
            "id author Thomas Ghione, Andrea Vaccari, Daniele Ferretti, Simone Tomasella, Alex Bonello\n"
            "option name SyzygyPath type string default <empty>\n"
            "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n"
            "option name EvalFile type string default <empty>\n"
            "option name Threads type spin default 1 min 1 max {}\n"
            "option name Hash type spin default {} min {} max {}\n"
            "option name Move Overhead type spin default {} min 0 max {}\n"
            "option name MultiPV type spin default 1 min 1 max {}\n"
            "option name Clear Hash type button\n"
            "option name Ponder type check default false\n",
            maxThreads(), TT::DEFAULT_HASH_MB, TT::MIN_HASH_MB, TT::MAX_HASH_MB,
            engine::time::TimeManager::DEFAULT_MOVE_OVERHEAD_MS, engine::time::TimeManager::MAX_MOVE_OVERHEAD_MS, MAX_MOVES);
        for (const auto& option : engine::spinOptions()) {
            out += std::format("option name {} type spin default {} min {} max {}\n",
                               optionDisplayName(option.name), *option.value, option.min, option.max);
        }
        emit(out + "uciok\n");
    }

    void UCI::setOption(std::istringstream& is) noexcept {
        // The options are plain globals the search reads: stop it first.
        stopSearch(false);
        std::string token, name, value;
        if (!(is >> token) || token != "name") return;
        while (is >> token && token != "value") name += (name.empty() ? "" : " ") + token;
        while (is >> token) value += (value.empty() ? "" : " ") + token;
        if (name.empty()) return;

        const std::string key = normalizedOptionName(name);
        int v = 0;
        const bool isInt = static_cast<bool>(std::istringstream(value) >> v);
        const auto invalid = [](const std::string& option) { emit("info string invalid value for " + option + "\n"); };

        for (const auto& option : engine::spinOptions()) {
            if (key != normalizedOptionName(option.name)) continue;
            if (!isInt) return invalid(name);
            if (v < option.min || v > option.max) {
                return emit(std::format("info string value out of range for {} ({}..{})\n", name, option.min, option.max));
            }
            *option.value = v;
            engine::rebuildSearchDerivedTables();
            return emit("info string " + optionDisplayName(option.name) + " set to " + std::to_string(v) + "\n");
        }

        if (key == "evalfile") {
            if (NNUE::loadNetwork(value)) {
                // Everything computed with the old net goes: the eval cache, the
                // TT (scores and static evals) and the histories, the correction
                // history among them. The position stays.
                engine::clearEvalCache();
                engine.tt.clear();
                engine.searchRuntime.clearHistory();
                engine::Searcher::clearHelperHistories();
                // The board may already hold a position: bring the accumulator
                // in sync now; later `position` commands refresh via FEN load.
                engine.board.refreshNnueAccumulator();
                emit("info string EvalFile loaded: " + value + "\n");
            }
        } else if (key == "syzygypath") {
            const bool loaded = engine.syzygyProber.load(value);
            if (value.empty() || value == "<empty>") emit("info string SyzygyPath cleared\n");
            else if (!loaded || engine.syzygyProber.maxPieces() == 0) emit("info string SyzygyPath error: no tablebases in '" + value + "'\n");
            else emit("info string SyzygyPath loaded: " + value + " (max pieces: " + std::to_string(engine.syzygyProber.maxPieces()) + ")\n");
        } else if (key == "syzygyprobedepth") {
            if (!isInt || v < 1 || v > 100) return invalid("SyzygyProbeDepth");
            engine.syzygyProber.probeDepth = v;
            emit("info string SyzygyProbeDepth set to " + std::to_string(v) + "\n");
        } else if (key == "threads") {
            if (!isInt || v < 1) return invalid("Threads");
            engine.requestedThreads = engine.searchRuntime.maxThreads = std::min(v, maxThreads());
            emit("info string Threads set to " + std::to_string(engine.requestedThreads) + "\n");
        } else if (key == "hash") {
            if (!isInt || v < 1) return invalid("Hash");
            const int mb = std::min(v, static_cast<int>(TT::MAX_HASH_MB));
            emit(engine.tt.resize(static_cast<size_t>(mb))
                 ? "info string Hash set to " + std::to_string(engine.tt.sizeMB()) + " MB\n"
                 : "info string Hash resize to " + std::to_string(mb) + " MB failed (out of memory)\n");
        } else if (key == "moveoverhead") {
            if (!isInt || v < 0 || v > engine::time::TimeManager::MAX_MOVE_OVERHEAD_MS) return invalid("Move Overhead");
            engine.timeManager.moveOverheadMs = v;
            emit("info string Move Overhead set to " + std::to_string(v) + "\n");
        } else if (key == "multipv") {
            if (!isInt || v < 1 || std::cmp_greater(v, MAX_MOVES)) return invalid("MultiPV");
            engine.multiPv = v;
            emit("info string MultiPV set to " + std::to_string(v) + "\n");
        } else if (key == "clearhash") {
            engine.tt.clear();
            emit("info string Hash cleared\n");
        } else if (key != "ponder") { // Ponder only tells us the GUI may send `go ponder`.
            emit("info string unknown option " + name + "\n");
        }
    }

    void UCI::position(std::istringstream& is) noexcept {
        stopSearch(false);
        std::string token, fen;
        is >> token;
        if (token == "startpos") {
            fen = chess::Board::STARTING_FEN;
            is >> token; // "moves"
        } else if (token == "fen") {
            while (is >> token && token != "moves") fen += token + ' ';
        } else {
            return;
        }
        engine.board = chess::Board(fen);
        const uint8_t waiting = chess::Board::oppositeColor(engine.board.getActiveColor());
        if (!engine.board.hasOneKingEach() || engine.board.inCheck(waiting)) {
            // Not a chess position: refuse it whole. The empty board answers `go` with bestmove 0000.
            engine.board = chess::Board(std::string(chess::Board::EMPTY_FEN));
            emit("info string invalid position (malformed FEN, not one king per side, or the side not to move in check): " + fen + "\n");
        }
        // The list stops at the first move that does not
        // parse or is not legal: the moves after it belong to another position.
        while (is >> token) {
            const chess::Move move = parseMove(token);
            if (!chess::isValidSquare(move.from) || !playIfLegal(engine.board, move)) {
                emit("info string illegal move " + token + ": it and the moves after it are ignored\n");
                break;
            }
        }
    }

    void UCI::go(std::istringstream& is) noexcept {
        stopSearch(false);
        engine::time::Limits limits;
        // `searchmoves`: the legal moves named anywhere in the line, no other token is one.
        const MoveList legal = engine::MoveGenerator::generateLegalMoves(engine.board);
        MoveList searchMoves;
        std::string token;
        // A flag is set by its name, a number is read after it.
        const auto read = [&]<typename T>(std::string_view name, T& field) {
            if (token != name) return false;
            if constexpr (std::is_same_v<T, bool>) field = true;
            else is >> field;
            return true;
        };
        while (is >> token) {
            if (read("wtime", limits.wtime) || read("btime", limits.btime)) limits.hasClock = !is.fail();
            else if (const chess::Move move = parseMove(token); std::ranges::contains(legal, move)) {
                if (!std::ranges::contains(searchMoves, move)) searchMoves.emplace_back(move);
            }
            else (void)(read("ponder", limits.ponder) || read("infinite", limits.infinite) || read("depth", limits.maxDepth)
                        || read("nodes", limits.maxNodes) || read("movestogo", limits.movestogo) || read("winc", limits.winc)
                        || read("binc", limits.binc) || read("movetime", limits.movetime) || read("mate", limits.mate));
        }

        // The bestmove of these two waits for ponderhit or stop, however soon the
        // search ends (a mated root, a depth reached).
        const bool hold = limits.ponder || limits.infinite;
        {
            std::lock_guard<std::mutex> lock(searchMutex);
            searchBestMove = "0000";
            searchHold = hold;
            searchDone = false;
            searchPrinted = false;
        }
        try {
            engine.searchRuntime.emitUciInfo = true; // UCI mode streams "info" lines
            // Clear the stop flags here, on the reader thread: any `stop` is
            // parsed after this point, so its flag survives. Cleared inside the
            // search thread, a stop landing during startup was lost.
            engine.prepareSearch();
            searchThread = std::thread([this, limits, searchMoves] {
                const chess::Move move = engine.search(limits, searchMoves);
                // No legal move (mated or stalemated root): UCI's null move. A ponder
                // search ends in a real move after ponderhit, so it offers a ponder move too.
                const bool hasMove = chess::isValidSquare(move.from) && chess::isValidSquare(move.to);
                const std::string bestMove = hasMove ? move.toUCIString() + ponderSuffix(engine, move) : std::string("0000");
                std::lock_guard<std::mutex> lock(searchMutex);
                searchBestMove = bestMove;
                searchDone = true;
                if (!searchHold && !searchPrinted) emitBestMove(searchBestMove);
            });
        } catch (...) {
            std::lock_guard<std::mutex> lock(searchMutex);
            searchDone = true;
            if (!hold) emitBestMove("0000");
        }
    }
    
    void UCI::ponderhit() noexcept {
        std::lock_guard<std::mutex> lock(searchMutex);
        searchHold = false;
        if (searchDone) {
            if (!searchPrinted) emitBestMove(searchBestMove);
            return;
        }
        // Still searching: from now on the clock is ours.
        engine.timeManager.ponderhit();
    }
}
