#pragma once

#include "tau/defines.h"

#include <span>
#include <vector>

namespace tau::cooker::font
{
    // the pairs of a font's GPOS `kern` feature
    class pair_kerning_t
    {
      public:
        // the whole font file, kept while this is; offset: its GPOS table
        pair_kerning_t(std::span<const u8> file, u32 offset);

        bool empty() const { return lookups.empty(); }
        // font units added to left's advance, for each of rights (glyph indices, each once)
        std::vector<i16> row(u16 left, std::span<const u16> rights) const;

      private:
        // 0 past the file's end
        u32 read16(size_t at) const { return at + 2 <= file.size() ? u32(file[at]) << 8 | file[at + 1] : 0; }
        u32 read32(size_t at) const { return read16(at) << 16 | read16(at + 2); }
        // -1: not covered
        i32 coverage(size_t table, u32 glyph) const;
        u32 glyph_class(size_t table, u32 glyph) const;

        std::span<const u8> file;
        // per lookup its pair adjustment subtables
        std::vector<std::vector<size_t>> lookups;
    };
} // namespace tau::cooker::font
