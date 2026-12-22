#pragma once

#include "tau/defines.h"

#include <string_view>

namespace tau::ui
{
    constexpr u32 REPLACEMENT_CHARACTER = 0xfffd;

    // the first character of a text that is not empty, cut off its front; a broken sequence: U+FFFD, one byte
    constexpr u32 next_codepoint(std::string_view& text)
    {
        const u8 first = static_cast<u8>(text[0]);
        const size_t length = first < 0x80         ? 1
                              : first >> 5 == 0x6  ? 2
                              : first >> 4 == 0xe  ? 3
                              : first >> 3 == 0x1e ? 4
                                                   : 0;
        u32 codepoint = length <= 1 ? first : first & (0x7fu >> length);
        bool ok = length > 0 && length <= text.size();
        for (size_t i = 1; ok && i < length; i++)
        {
            const u8 next = static_cast<u8>(text[i]);
            ok = next >> 6 == 0x2;
            codepoint = codepoint << 6 | (next & 0x3fu);
        }
        // overlong, a surrogate, past the last one
        constexpr u32 SMALLEST[] = {0, 0, 0x80, 0x800, 0x10000};
        ok = ok && codepoint >= SMALLEST[length] && codepoint <= 0x10ffff && codepoint >> 11 != 0x1b;
        text.remove_prefix(ok ? length : 1);
        return ok ? codepoint : REPLACEMENT_CHARACTER;
    }
} // namespace tau::ui
