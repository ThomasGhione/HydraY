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

#include "board.hpp"
#include "../ascii_utils.hpp"
#include <algorithm>
#include <charconv>
#include <sstream>

namespace chess {

uint8_t Board::safeParseInt(const std::string& section, int min, int max, int defaultValue) {
    if (section.empty()) return defaultValue;
    int v = 0;
    auto res = std::from_chars(section.data(), section.data() + section.size(), v);
    return (res.ec == std::errc{} && res.ptr == section.data() + section.size()) ? std::clamp(v, min, max) : defaultValue;
}

bool Board::fenToBoard(const std::string& fen) {
    std::istringstream fenStream(fen);
    std::string board, active, castling, ep, half, full;
    if (!(fenStream >> board >> active)) return false;
    // Trailing fields are optional, as in Stockfish: an EPD line stops after the
    // en passant square, and missing fields read as "- - 0 1".
    fenStream >> castling >> ep >> half >> full;

    std::array<uint8_t, 64> parsedBoard{};
    {
        int rank = 7, file = 0;
        for (char c : board) {
            if (c == '/') { if (file != 8) return false; --rank; file = 0; }
            else if (ascii::isDigit(c)) file += c - '0';
            else {
                const size_t piece = PIECE_LETTERS.find(c);   // '.' finds 0: not a piece
                if (rank < 0 || file > 7 || piece == 0 || piece == std::string_view::npos) return false;
                parsedBoard[(7 - rank) * 8 + file++] = static_cast<uint8_t>(piece);
            }
        }
        if (rank != 0 || file != 8) return false;
        // The net's output bucket is indexed by the piece count.
        if (std::ranges::count_if(parsedBoard, [](uint8_t p) { return p != 0; }) > 32) return false;
    }

    chessboard = parsedBoard;
    activeColor = (!active.empty() && (active[0] == 'b' || active[0] == 'B')) ? BLACK : WHITE;

    state.castle = 0;
    for (char c : castling)
        if (const auto i = std::string_view("KQkq").find(c); i != std::string_view::npos)
            state.castle |= uint8_t(1 << i);

    state.enPassant = parseSquare(ep);
    state.halfMoveClock = safeParseInt(half, 0, 255, 0);
    state.fullMoveClock = safeParseInt(full, 1, 255, 1);

    rebuildBitboardsFromSquares();
    rebuildRepetitionHistory();
    return true;
}

std::string Board::boardToFen() const {
    std::array<char, 64> squares;
    for (int sq = 0; sq < 64; ++sq) squares[sq] = PIECE_LETTERS[chessboard[sq]];
    std::string fen = placementFen(squares);
    fen += activeColor == WHITE ? " w " : " b ";
    const size_t castleStart = fen.size();
    for (int i = 0; i < 4; ++i)
        if (state.castle & (1 << i)) fen += "KQkq"[i];
    if (fen.size() == castleStart) fen += '-';
    if (!isValidSquare(state.enPassant)) fen += " -";
    else { fen += ' '; fen += squareToString(state.enPassant); }
    fen += ' ';
    fen += std::to_string(state.halfMoveClock);
    fen += ' ';
    fen += std::to_string(state.fullMoveClock);
    return fen;
}

}
