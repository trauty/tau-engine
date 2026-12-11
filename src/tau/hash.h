#pragma once

#include "tau/defines.h"

#include <cstddef>
#include <string_view>

namespace tau
{
    // http://www.isthe.com/chongo/tech/comp/fnv/index.html
    constexpr u32 hash_string(std::string_view str)
    {
        u32 hash = 2166136261u;
        for (char c : str)
        {
            hash ^= static_cast<u8>(c);
            hash *= 16777619u;
        }
        return hash;
    }

    constexpr u64 hash_string64(std::string_view str)
    {
        u64 hash = 14695981039346656037ull;
        for (char c : str)
        {
            hash ^= static_cast<u8>(c);
            hash *= 1099511628211ull;
        }
        return hash;
    }

    // FNV-1a over bytes, continuing h (a start: hash_string64 of a tag)
    inline u64 hash_bytes64(u64 h, const void* data, size_t size)
    {
        const u8* b = static_cast<const u8*>(data);
        for (size_t i = 0; i < size; i++) { h = (h ^ b[i]) * 1099511628211ull; }
        return h;
    }

    // the hash of the key T declares, never of a compiler-generated name: ids are cooked into scenes and
    // compared between the engine and game libraries, which need not come from the same compiler
    template <typename T>
    constexpr u64 get_type_id()
    { return hash_string64(T::type_key); }

    constexpr u32 operator""_h(const char* str, size_t len) { return hash_string(std::string_view(str, len)); }
    constexpr u64 operator""_h64(const char* str, size_t len) { return hash_string64(std::string_view(str, len)); }
} // namespace tau