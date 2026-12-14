#pragma once

#include "tau/defines.h"

#include <span>
#include <unordered_set>
#include <vector>

namespace tau::editor
{
    // guids: survive reload and Play/Stop. In selection order, the primary last; contains() by hash
    struct selection_t
    {
        bool empty() const { return m_guids.empty(); }
        size_t size() const { return m_guids.size(); }
        u64 primary() const { return m_guids.empty() ? 0 : m_guids.back(); }
        bool contains(u64 guid) const { return m_set.contains(guid); }
        std::span<const u64> guids() const { return m_guids; }

        void clear()
        {
            m_guids.clear();
            m_set.clear();
        }

        void set(u64 guid)
        {
            clear();
            add(guid);
        }

        // already selected: it becomes the primary
        void add(u64 guid)
        {
            if (guid == 0) { return; }
            if (!m_set.insert(guid).second) { std::erase(m_guids, guid); }
            m_guids.push_back(guid);
        }

        void toggle(u64 guid)
        {
            if (contains(guid)) { remove(guid); }
            else
            {
                add(guid);
            }
        }

        void remove(u64 guid)
        {
            if (m_set.erase(guid) != 0) { std::erase(m_guids, guid); }
        }

        // the last one the primary; repeats and 0 skipped
        void assign(std::span<const u64> guids)
        {
            clear();
            m_guids.reserve(guids.size());
            for (const u64 guid : guids)
            {
                if (guid != 0 && m_set.insert(guid).second) { m_guids.push_back(guid); }
            }
        }

        template <typename F>
        void remove_if(F&& pred)
        {
            std::erase_if(m_guids, [&](u64 guid) { return pred(guid) && m_set.erase(guid) != 0; });
        }

      private:
        std::vector<u64> m_guids;
        std::unordered_set<u64> m_set;
    };
} // namespace tau::editor
