#pragma once

#include "tau/defines.h"

#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace tau
{
    // reads a cooked file: each read checked against what is left; a failed one zeroes its output and fails the rest
    struct byte_reader_t
    {
        std::span<const u8> data;
        u64 at = 0;
        bool ok = true;

        u64 remaining() const { return ok ? data.size() - at : 0; }

        bool fail()
        {
            ok = false;
            return false;
        }

        bool take(void* out, u64 size)
        {
            if (!ok || size > data.size() - at)
            {
                std::memset(out, 0, size);
                return fail();
            }
            if (size > 0) { std::memcpy(out, data.data() + at, size); }
            at += size;
            return true;
        }

        template <typename T>
        T read()
        {
            static_assert(std::is_trivially_copyable_v<T>);
            T value{};
            take(&value, sizeof(T));
            return value;
        }

        template <typename T>
        bool read(T& out)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            return take(&out, sizeof(T));
        }

        bool skip(u64 size)
        {
            if (!ok || size > data.size() - at) { return fail(); }
            at += size;
            return true;
        }

        // the next size bytes, not copied
        std::span<const u8> view(u64 size)
        {
            if (!skip(size)) { return {}; }
            return data.subspan(at - size, size);
        }

        // a count from the file, its records min_size bytes or more: fails when they cannot fit, so it can size a
        // container
        bool fits(u64 count, u64 min_size)
        {
            if (!ok || (min_size > 0 && count > (data.size() - at) / min_size)) { return fail(); }
            return true;
        }

        std::string string(u64 length)
        {
            const std::span<const u8> text = view(length);
            return text.empty() ? std::string{} : std::string(reinterpret_cast<const char*>(text.data()), text.size());
        }

        // a u32 length, then the text
        bool str(std::string& out)
        {
            u32 length = 0;
            if (!read(length)) { return false; }
            const std::span<const u8> text = view(length);
            if (text.empty()) { out.clear(); }
            else
            {
                out.assign(reinterpret_cast<const char*>(text.data()), text.size());
            }
            return ok;
        }

        template <typename T>
        std::vector<T> array(u64 count)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            if (!fits(count, sizeof(T))) { return {}; }
            std::vector<T> values(count);
            take(values.data(), count * sizeof(T));
            return values;
        }
    };

    // a cooked file's bytes: structs go out whole, padding included, so zero them first for identical cooks
    struct byte_writer_t
    {
        std::vector<u8> data;

        void put(const void* bytes, u64 size)
        {
            if (size == 0) { return; }
            const u8* begin = static_cast<const u8*>(bytes);
            data.insert(data.end(), begin, begin + size);
        }

        void put(std::span<const u8> bytes) { put(bytes.data(), bytes.size()); }

        template <typename T>
        void write(const T& value)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            put(&value, sizeof(T));
        }

        void string(std::string_view text) { put(text.data(), text.size()); }

        // a u32 length, then the text
        void str(std::string_view text)
        {
            write(static_cast<u32>(text.size()));
            string(text);
        }

        template <typename T>
        void array(std::span<const T> values)
        {
            static_assert(std::is_trivially_copyable_v<T>);
            put(values.data(), values.size_bytes());
        }

        template <typename T>
        void array(const std::vector<T>& values)
        { array(std::span<const T>(values)); }
    };
} // namespace tau
