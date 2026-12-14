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

// Self-play training-data generation.
// Both entry points are dispatched from main() before Engine is constructed.

namespace NNUE {

// ./chess datagen [--out PREFIX] [--threads N] [--nodes N] [--net FILE]
//                 [--tb DIR] [--shard N] [--seal-on-exit] [--start MODE]
//                 [--eg-every N] [--games N] [--target N] [--seed N]
//                 [--first-shard N] [--machine NAME] [--build ID]
// (./chess datagen --help lists the defaults.) Positions are labeled by an
// NNUE search with the given or embedded net; with tablebases a game is
// adjudicated on entering their range. All threads append bulletformat
// records to <PREFIX>.sNNNN.bin.part, sealed to .bin every --shard positions,
// each with a <PREFIX>.sNNNN.json manifest of its settings, so a run can stop
// (Ctrl+C, SIGTERM) and resume.
int runDatagen(int argc, char* argv[]);

// ./chess datagen-dump <file.bin> [count]
// Prints the record count and the first `count` records as FEN|score|result.
int runDatagenDump(int argc, char* argv[]);

} // namespace NNUE
