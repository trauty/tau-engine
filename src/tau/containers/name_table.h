#pragma once

#include "tau/containers/flat_map.h"
#include "tau/defines.h"
#include "tau/hash.h"

#include <deque>
#include <string>
#include <string_view>

namespace tau
{
    // each distinct string once, by a dense id, kept for the table's life: an id's text stays readable after the
    // string it came from is gone (a game library's names across its unload). Not thread-safe
    class name_table_t
    {
      public:
        u32 intern(std::string_view text)
        {
            // a hash taken by another text: the next key
            for (u32 key = hash_string(text);; key++)
            {
                const u32* id = ids.find(key);
                if (!id)
                {
                    const u32 added = static_cast<u32>(names.size());
                    names.emplace_back(text);
                    ids[key] = added;
                    return added;
                }
                if (names[*id] == text) { return *id; }
            }
        }

        // "" for an unknown id
        const char* get(u32 id) const { return id < names.size() ? names[id].c_str() : ""; }
        u32 size() const { return static_cast<u32>(names.size()); }

      private:
        flat_map_t<u32> ids;
        // a deque: an element never moves, its c_str() stays valid
        std::deque<std::string> names;
    };
} // namespace tau
