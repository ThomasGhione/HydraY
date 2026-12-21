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

#include <cstddef>
#include <cstring>
#include <utility>

#include "../board/board.hpp"

inline constexpr size_t MAX_MOVES = 218;

// Fixed-capacity list over raw storage: a fresh list initialises no element,
// and a copy moves only the live prefix. For trivially copyable elements.
template<typename T, size_t Capacity>
struct FixedList {
    struct alignas(T) Storage { std::byte bytes[sizeof(T)]; };
    Storage data[Capacity];
    int size = 0;

    FixedList() noexcept = default;
    FixedList(const FixedList& other) noexcept { *this = other; }
    inline FixedList& operator=(const FixedList& other) noexcept {
        if (this != &other) {
            size = other.size;
            std::memcpy(data, other.data, static_cast<size_t>(size) * sizeof(T));
        }
        return *this;
    }

    template<typename... Args>
    inline void emplace_back(Args&&... args) noexcept {
        new (&data[size]) T(std::forward<Args>(args)...);
        ++size;
    }

    inline T& operator[](size_t i) noexcept { return begin()[i]; }
    inline const T& operator[](size_t i) const noexcept { return begin()[i]; }
    inline T* begin() noexcept { return reinterpret_cast<T*>(data); }
    inline T* end() noexcept { return begin() + size; }
    inline const T* begin() const noexcept { return reinterpret_cast<const T*>(data); }
    inline const T* end() const noexcept { return begin() + size; }
    [[nodiscard]] inline bool is_empty() const noexcept { return size == 0; }
    [[nodiscard]] inline bool is_full() const noexcept { return size == static_cast<int>(Capacity); }
};
using MoveList = FixedList<chess::Move, MAX_MOVES>;
