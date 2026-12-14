#pragma once

#include "tau/defines.h"

#include <span>
#include <unordered_set>
#include <vector>

namespace tau::editor
{
    // keys (entity guids, asset paths): in selection order, the primary last; contains() by hash; K{} is no key
    template <typename K>
    struct selection_t
    {
        bool empty() const { return m_keys.empty(); }
        size_t size() const { return m_keys.size(); }
        const K& primary() const
        {
            static const K NONE{};
            return m_keys.empty() ? NONE : m_keys.back();
        }
        bool contains(const K& key) const { return m_set.contains(key); }
        std::span<const K> keys() const { return m_keys; }
        // changes with every edit, also across copies: a panel tells others' edits from its own
        u64 version() const { return m_version; }

        void clear()
        {
            m_keys.clear();
            m_set.clear();
            touch();
        }

        void set(const K& key)
        {
            clear();
            add(key);
        }

        // already selected: it becomes the primary
        void add(const K& key)
        {
            if (key == K{}) { return; }
            if (!m_set.insert(key).second) { std::erase(m_keys, key); }
            m_keys.push_back(key);
            touch();
        }

        // already selected: stays where it is
        void insert(const K& key)
        {
            if (key != K{} && m_set.insert(key).second)
            {
                m_keys.push_back(key);
                touch();
            }
        }

        void toggle(const K& key)
        {
            if (contains(key)) { remove(key); }
            else
            {
                add(key);
            }
        }

        void remove(const K& key)
        {
            if (m_set.erase(key) != 0)
            {
                std::erase(m_keys, key);
                touch();
            }
        }

        // the last one the primary; repeats and K{} skipped
        void assign(std::span<const K> keys)
        {
            clear();
            m_keys.reserve(keys.size());
            for (const K& key : keys)
            {
                if (key != K{} && m_set.insert(key).second) { m_keys.push_back(key); }
            }
        }

        template <typename F>
        void remove_if(F&& pred)
        {
            if (std::erase_if(m_keys, [&](const K& key) { return pred(key) && m_set.erase(key) != 0; }) != 0)
            {
                touch();
            }
        }

      private:
        void touch()
        {
            static u64 s_versions = 0;
            m_version = ++s_versions;
        }

        std::vector<K> m_keys;
        std::unordered_set<K> m_set;
        u64 m_version = 0;
    };
} // namespace tau::editor
