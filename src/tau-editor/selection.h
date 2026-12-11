#pragma once

#include "tau/defines.h"

#include <algorithm>
#include <vector>

namespace tau::editor
{
    // guids: survive reload and Play/Stop
    struct selection_t
    {
        std::vector<u64> guids;

        bool empty() const { return guids.empty(); }
        u64 primary() const { return guids.empty() ? 0 : guids.back(); }
        bool contains(u64 guid) const { return std::find(guids.begin(), guids.end(), guid) != guids.end(); }

        void clear() { guids.clear(); }

        void set(u64 guid)
        {
            guids.clear();
            if (guid != 0) { guids.push_back(guid); }
        }

        void toggle(u64 guid)
        {
            if (guid == 0) { return; }

            const auto it = std::find(guids.begin(), guids.end(), guid);
            if (it != guids.end()) { guids.erase(it); }
            else
            {
                guids.push_back(guid);
            }
        }

        void remove(u64 guid) { std::erase(guids, guid); }
    };
} // namespace tau::editor
