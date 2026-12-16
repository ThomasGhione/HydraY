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

// NNUE evaluation. A network must be active before any evaluate(): main()
// activates the embedded one, EvalFile replaces it, datagen and the selftest
// load their own.

#include <cstdint>
#include <span>
#include <string>

namespace chess { class Board; }

namespace NNUE {

// Loads a bullet quantised.bin (validates size and padding signature). Not for
// use mid-search.
[[nodiscard]] bool loadNetwork(const std::string& path);

// Makes the network compiled into the binary active (nnue/net/hydray.nnue via
// nnue/embedded.cpp); false if the blob fails validation. embeddedNet: its bytes.
[[nodiscard]] bool activateEmbedded() noexcept;
[[nodiscard]] std::span<const unsigned char> embeddedNet() noexcept;

// Factor that brings the active net to the reference eval unit (nnue.cpp).
[[nodiscard]] double evalScale() noexcept;

// stm-relative centipawns from the board's incrementally-maintained
// accumulator. Requires an active network.
[[nodiscard]] int32_t evaluate(const chess::Board& board) noexcept;

} // namespace NNUE
