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

namespace engine {

// `./chess bench [depth]`: the bench6 positions searched to a fixed depth
// (default 14) on one thread, each after a ucinewgame, so the node count is a
// deterministic fingerprint of the search. The last line is
// "<nodes> nodes <nps> nps", the format OpenBench reads. `bench 12` gives the
// same per-position counts as `script/engine_driver.sh bench6`.
int runBenchCommand(int argc, char* argv[]);

} // namespace engine
