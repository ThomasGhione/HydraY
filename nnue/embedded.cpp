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

// Embeds nnue/net/hydray.nnue and the eval-scale reference nnue/scale_ref.txt
// into the binary with the assembler's .incbin, for the Linux and mingw builds alike. The path is relative to the compiler's
// working directory, the repo root; the makefile declares the dependency,
// which -MMD cannot track. `make EVALFILE=<file>` defines HYDRAY_NET_FILE.

#ifndef HYDRAY_NET_FILE
#define HYDRAY_NET_FILE "nnue/net/hydray.nnue"
#endif

__asm__(
    ".section .rodata\n"
    ".balign 64\n"
    ".global g_hydrayEmbeddedNetStart\n"
    "g_hydrayEmbeddedNetStart:\n"
    ".incbin \"" HYDRAY_NET_FILE "\"\n"
    ".global g_hydrayEmbeddedNetEnd\n"
    "g_hydrayEmbeddedNetEnd:\n"
    ".global g_hydrayScaleRefStart\n"
    "g_hydrayScaleRefStart:\n"
    ".incbin \"nnue/scale_ref.txt\"\n"
    ".global g_hydrayScaleRefEnd\n"
    "g_hydrayScaleRefEnd:\n"
    ".text\n"
);
