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

namespace NNUE {

// ./chess nnue-selftest <net.bin> [games]
// Verifies on random self-play walks that the incrementally-maintained
// accumulator stays byte-identical to a from-scratch rebuild (doMove and
// doMove+undoMove), and prints the reference FEN evals to cross-check
// against nnue/trainer's sanity reader. Exit code 0 = all good.
int runSelfTest(int argc, char* argv[]);

} // namespace NNUE
