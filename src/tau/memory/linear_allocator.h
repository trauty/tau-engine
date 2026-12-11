#pragma once

#include "tau/defines.h"

#include <cstddef>
#include <vector>

namespace tau
{
    struct TAU_ENGINE_API linear_allocator_t
    {
        std::vector<u8> buffer;
        size_t cur_offset = 0;

        void init(size_t capacity);
        void* allocate(size_t size, size_t alignment = 16);
        void reset();

        size_t get_capacity() const { return buffer.size(); }
    };

    extern thread_local linear_allocator_t* active_arena;

    TAU_ENGINE_API linear_allocator_t* get_active_arena();
} // namespace tau