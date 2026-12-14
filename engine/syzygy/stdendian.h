/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * HydraY - UCI chess engine
 * Copyright (C) 2022-2026 Thomas Ghione, Andrea Vaccari, Daniele Ferretti,
 *                         Simone Tomasella, Alex Bonello
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

/*
 * stdendian.h shim - provides _BYTE_ORDER, bswap16/32/64 for systems
 * that don't yet have glibc 2.41's <stdendian.h>.
 */
#pragma once

#include <stdint.h>

#if defined(__linux__)
#  include <endian.h>
#  ifndef _BYTE_ORDER
#    define _BYTE_ORDER    __BYTE_ORDER
#  endif
#  ifndef _BIG_ENDIAN
#    define _BIG_ENDIAN    __BIG_ENDIAN
#  endif
#  ifndef _LITTLE_ENDIAN
#    define _LITTLE_ENDIAN __LITTLE_ENDIAN
#  endif
#elif defined(_WIN32)
#  define _BYTE_ORDER    _LITTLE_ENDIAN
#  define _BIG_ENDIAN    4321
#  define _LITTLE_ENDIAN 1234
#endif

#ifndef bswap16
#  define bswap16(x) __builtin_bswap16(x)
#endif
#ifndef bswap32
#  define bswap32(x) __builtin_bswap32(x)
#endif
#ifndef bswap64
#  define bswap64(x) __builtin_bswap64(x)
#endif
