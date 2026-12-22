#include "font_kerning.h"

#include <algorithm>
#include <bit>
#include <unordered_map>

namespace tau::cooker::font
{
    namespace
    {
        constexpr u32 KERN = 0x6b65726e; // "kern"
        constexpr u32 PAIR_ADJUSTMENT = 2;
        constexpr u32 EXTENSION = 9;
        constexpr u32 X_ADVANCE = 0x4;

        // ValueRecord: a 16 bit field per format bit
        u32 value_size(u32 format) { return static_cast<u32>(std::popcount(format & 0xffu)) * 2; }
        u32 advance_offset(u32 format) { return static_cast<u32>(std::popcount(format & (X_ADVANCE - 1))) * 2; }
    } // namespace

    pair_kerning_t::pair_kerning_t(std::span<const u8> bytes, u32 offset) : file(bytes)
    {
        const size_t gpos = offset;
        const size_t features = gpos + read16(gpos + 6);
        const size_t lookup_list = gpos + read16(gpos + 8);

        // every script's
        std::vector<u32> indices;
        const u32 feature_count = read16(features);
        for (u32 i = 0; i < feature_count; i++)
        {
            const size_t record = features + 2 + size_t(i) * 6;
            if (read32(record) != KERN) { continue; }
            const size_t feature = features + read16(record + 4);
            const u32 count = read16(feature + 2);
            for (u32 k = 0; k < count; k++) { indices.push_back(read16(feature + 4 + size_t(k) * 2)); }
        }
        std::ranges::sort(indices);
        const auto repeated = std::ranges::unique(indices);
        indices.erase(repeated.begin(), repeated.end());

        for (const u32 index : indices)
        {
            if (index >= read16(lookup_list)) { continue; }
            const size_t lookup = lookup_list + read16(lookup_list + 2 + size_t(index) * 2);
            const u32 type = read16(lookup);
            const u32 count = read16(lookup + 4);
            std::vector<size_t> subtables;
            for (u32 i = 0; i < count; i++)
            {
                size_t table = lookup + read16(lookup + 6 + size_t(i) * 2);
                u32 table_type = type;
                if (type == EXTENSION)
                {
                    table_type = read16(table + 2);
                    table += read32(table + 4);
                }
                if (table_type == PAIR_ADJUSTMENT) { subtables.push_back(table); }
            }
            if (!subtables.empty()) { lookups.push_back(std::move(subtables)); }
        }
    }

    i32 pair_kerning_t::coverage(size_t table, u32 glyph) const
    {
        const u32 format = read16(table);
        const u32 count = read16(table + 2);
        for (u32 i = 0; i < count; i++)
        {
            if (format == 1)
            {
                if (read16(table + 4 + size_t(i) * 2) == glyph) { return static_cast<i32>(i); }
                continue;
            }
            const size_t range = table + 4 + size_t(i) * 6;
            const u32 first = read16(range);
            if (glyph >= first && glyph <= read16(range + 2))
            {
                return static_cast<i32>(read16(range + 4) + glyph - first);
            }
        }
        return -1;
    }

    u32 pair_kerning_t::glyph_class(size_t table, u32 glyph) const
    {
        if (read16(table) == 1)
        {
            const u32 first = read16(table + 2);
            return glyph >= first && glyph - first < read16(table + 4) ? read16(table + 6 + size_t(glyph - first) * 2)
                                                                       : 0;
        }
        const u32 count = read16(table + 2);
        for (u32 i = 0; i < count; i++)
        {
            const size_t range = table + 4 + size_t(i) * 6;
            if (glyph >= read16(range) && glyph <= read16(range + 2)) { return read16(range + 4); }
        }
        return 0;
    }

    std::vector<i16> pair_kerning_t::row(u16 left, std::span<const u16> rights) const
    {
        std::vector<i16> out(rights.size());
        std::unordered_map<u32, size_t> index_of;
        for (size_t i = 0; i < rights.size(); i++) { index_of.emplace(rights[i], i); }

        // lookups add up; in one the first subtable that knows the pair settles it
        std::vector<bool> settled(rights.size());
        for (const std::vector<size_t>& subtables : lookups)
        {
            std::fill(settled.begin(), settled.end(), false);
            for (const size_t table : subtables)
            {
                const i32 covered = coverage(table + read16(table + 2), left);
                if (covered < 0) { continue; }
                const u32 format1 = read16(table + 4);
                const u32 format2 = read16(table + 6);
                const u32 pair_size = value_size(format1) + value_size(format2);
                const auto settle = [&](size_t i, size_t value)
                {
                    if (settled[i]) { return; }
                    settled[i] = true;
                    if (format1 & X_ADVANCE)
                    {
                        out[i] = static_cast<i16>(out[i] + static_cast<i16>(read16(value + advance_offset(format1))));
                    }
                };

                if (read16(table) == 1)
                {
                    const size_t pairs = table + read16(table + 10 + size_t(covered) * 2);
                    const u32 count = read16(pairs);
                    for (u32 k = 0; k < count; k++)
                    {
                        const size_t pair = pairs + 2 + size_t(k) * (2 + pair_size);
                        const auto it = index_of.find(read16(pair));
                        if (it != index_of.end()) { settle(it->second, pair + 2); }
                    }
                    continue;
                }
                const u32 classes1 = read16(table + 12);
                const u32 classes2 = read16(table + 14);
                const u32 class1 = glyph_class(table + read16(table + 8), left);
                if (class1 >= classes1) { continue; }
                for (size_t i = 0; i < rights.size(); i++)
                {
                    const u32 class2 = settled[i] ? classes2 : glyph_class(table + read16(table + 10), rights[i]);
                    if (class2 >= classes2) { continue; }
                    settle(i, table + 16 + (size_t(class1) * classes2 + class2) * pair_size);
                }
            }
        }
        return out;
    }
} // namespace tau::cooker::font
