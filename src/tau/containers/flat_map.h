#pragma once

#include "tau/defines.h"

#include <utility>
#include <vector>

namespace tau
{
    // open addressing by u32 key (any value), linear probing; erased slots stay tombstones until a rehash
    template <typename T>
    class flat_map_t
    {
      public:
        flat_map_t() { rehash(16); }

        void reserve(u32 min_slots)
        {
            u32 cap = 16;
            while (cap < min_slots) { cap *= 2; }
            if (cap > capacity) { rehash(cap); }
        }

        T& operator[](u32 key) { return slots[find_or_insert_slot(key)].value; }

        T* find(u32 key)
        {
            const u32 idx = locate(key);
            return idx == NONE ? nullptr : &slots[idx].value;
        }

        const T* find(u32 key) const
        {
            const u32 idx = locate(key);
            return idx == NONE ? nullptr : &slots[idx].value;
        }

        bool contains(u32 key) const { return locate(key) != NONE; }

        bool erase(u32 key)
        {
            const u32 idx = locate(key);
            if (idx == NONE) { return false; }
            slots[idx].state = state_e::TOMBSTONE;
            slots[idx].value = T{};
            live_count--;
            tombstone_count++;
            return true;
        }

        void clear()
        {
            for (slot_t& s : slots)
            {
                s.state = state_e::EMPTY;
                s.value = T{};
            }
            live_count = 0;
            tombstone_count = 0;
        }

        u32 size() const { return live_count; }
        bool empty() const { return live_count == 0; }
        u32 slot_count() const { return capacity; }

      private:
        enum class state_e : u8
        {
            EMPTY,
            LIVE,
            TOMBSTONE,
        };

        struct slot_t
        {
            u32 key = 0;
            state_e state = state_e::EMPTY;
            T value{};
        };

        template <typename Slot, typename Value>
        struct iterator_base_t
        {
            Slot* cur;
            Slot* end;
            void skip_free()
            {
                while (cur != end && cur->state != state_e::LIVE) { cur++; }
            }
            iterator_base_t& operator++()
            {
                cur++;
                skip_free();
                return *this;
            }
            bool operator!=(const iterator_base_t& o) const { return cur != o.cur; }
            std::pair<u32, Value&> operator*() const { return {cur->key, cur->value}; }
        };

        using iterator_t = iterator_base_t<slot_t, T>;
        using const_iterator_t = iterator_base_t<const slot_t, const T>;

      public:
        iterator_t begin()
        {
            iterator_t it{slots.data(), slots.data() + slots.size()};
            it.skip_free();
            return it;
        }
        iterator_t end() { return {slots.data() + slots.size(), slots.data() + slots.size()}; }

        const_iterator_t begin() const
        {
            const_iterator_t it{slots.data(), slots.data() + slots.size()};
            it.skip_free();
            return it;
        }
        const_iterator_t end() const { return {slots.data() + slots.size(), slots.data() + slots.size()}; }

      private:
        static constexpr u32 NONE = ~0u;

        std::vector<slot_t> slots;
        u32 capacity = 0;
        u32 mask = 0;
        u32 live_count = 0;
        u32 tombstone_count = 0;

        static u32 hash_mix(u32 k)
        {
            k ^= k >> 16;
            k *= 0x7feb352d;
            k ^= k >> 15;
            k *= 0x846ca68b;
            k ^= k >> 16;
            return k;
        }

        u32 locate(u32 key) const
        {
            u32 idx = hash_mix(key) & mask;
            for (u32 probes = 0; probes < capacity; probes++)
            {
                const slot_t& s = slots[idx];
                if (s.state == state_e::EMPTY) { return NONE; }
                if (s.state == state_e::LIVE && s.key == key) { return idx; }
                idx = (idx + 1) & mask;
            }
            return NONE;
        }

        u32 find_or_insert_slot(u32 key)
        {
            // past 70 % used: twice the slots while live ones fill half of that, else the same count without the
            // tombstones (erase churn does not grow it)
            if ((live_count + tombstone_count + 1) * 10 >= capacity * 7)
            {
                rehash((live_count + 1) * 20 >= capacity * 7 ? capacity * 2 : capacity);
            }

            u32 idx = hash_mix(key) & mask;
            u32 first_tombstone = NONE;
            for (;;)
            {
                slot_t& s = slots[idx];
                if (s.state == state_e::LIVE && s.key == key) { return idx; }
                if (s.state == state_e::EMPTY)
                {
                    const u32 target = first_tombstone != NONE ? first_tombstone : idx;
                    if (target != idx) { tombstone_count--; }
                    slots[target].key = key;
                    slots[target].state = state_e::LIVE;
                    slots[target].value = T{};
                    live_count++;
                    return target;
                }
                if (s.state == state_e::TOMBSTONE && first_tombstone == NONE) { first_tombstone = idx; }
                idx = (idx + 1) & mask;
            }
        }

        void rehash(u32 new_capacity)
        {
            std::vector<slot_t> old = std::move(slots);

            // resize, not assign: assign copies into every slot, which rules out move only values
            slots.clear();
            slots.resize(new_capacity);
            capacity = new_capacity;
            mask = capacity - 1;
            live_count = 0;
            tombstone_count = 0;

            for (slot_t& s : old)
            {
                if (s.state == state_e::LIVE) { slots[find_or_insert_slot(s.key)].value = std::move(s.value); }
            }
        }
    };
} // namespace tau
