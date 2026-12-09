#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

#include <mutex>
#include <string>
#include <vector>

// a frame-owned GPU table: fixed-size rows in one or more columns sharing slot numbers, a CPU mirror written from any
// thread, changed rows copied and growth done in the frame's command buffer (graphics queue, no ownership transfers)
namespace tau::renderer::table
{
    constexpr u32_t NO_SLOT = ~0u;

    struct column_t
    {
        std::string name;
        std::string old_name;
        u32_t stride = 0;
        VkBufferUsageFlags usage = 0;
        std::vector<u8_t> rows;

        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress address = 0;
        graph::buffer_h handle;
    };

    struct range_t
    {
        u32_t first = 0;
        u32_t count = 0;
    };

    struct copy_t
    {
        u32_t column = 0;
        VkBuffer src = VK_NULL_HANDLE;
        VkBufferCopy region{};
    };

    struct table_t
    {
        std::mutex mutex;
        std::string name;
        u32_t id = 0;
        std::vector<column_t> columns;

        // CPU slots; the GPU follows at the next build
        u32_t slots = 0;
        u32_t used = 0;
        std::vector<range_t> free;
        std::vector<u32_t> dirty;
        // a dirty row changed what it describes (not only state derived from it): counts in changes()
        bool changed = false;

        u32_t gpu_slots = 0;
        u32_t growths = 0;

        // given back after the frames in flight, before the slots are reused (outside the table's lock)
        void (*on_free)(u32_t first, u32_t count) = nullptr;

        // this frame's work, read by the pass recording
        std::vector<copy_t> copies;
        bool grew = false;

        // staged by build, settled by commit: the rows uploading, the columns a growth replaced (retired once the
        // copy ran, else back in place)
        struct old_column_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
        };
        std::vector<u32_t> uploading;
        std::vector<old_column_t> old_columns;
        u32_t old_gpu_slots = 0;
        bool uploading_changed = false;
        bool staged = false;
        graph::pass_h pass;
    };

    struct column_desc_t
    {
        const char* name;
        u32_t stride;
        // beyond storage, address and copies
        VkBufferUsageFlags usage = 0;
    };

    // after the frame layer's init
    void create(table_t& t, const char* name, std::initializer_list<column_desc_t> columns, u32_t initial_slots);
    void destroy(table_t& t);

    // any thread: a contiguous slot range
    TAU_ENGINE_API u32_t alloc(table_t& t, u32_t count);
    // freed after the frames in flight, `extra_frames` more for readers a frame behind
    TAU_ENGINE_API void release(table_t& t, u32_t first, u32_t count, u32_t extra_frames = 0);
    // any thread: the row reaches the GPU with the next build
    // at once: for a load, which starts every history over (nothing names the slots a frame later)
    TAU_ENGINE_API void release_immediately(table_t& t, u32_t first, u32_t count);
    TAU_ENGINE_API void write(table_t& t, u32_t column, u32_t slot, const void* row);
    TAU_ENGINE_API void read(table_t& t, u32_t column, u32_t slot, void* row);
    // many rows under one lock: row() in place while the lock is held, mark_dirty() for the next build
    TAU_ENGINE_API std::unique_lock<std::mutex> lock(table_t& t);
    TAU_ENGINE_API void* row(table_t& t, u32_t column, u32_t slot);
    // derived_only: only state another system derives into the row changed, not in changes()
    TAU_ENGINE_API void mark_dirty(table_t& t, u32_t slot, bool derived_only = false);

    // once a frame in the world graph: grows, copies the changed rows, imports the columns
    void build(table_t& t, graph::graph_t& g);
    // after the world graph executed: a copy that did not run is done again next frame (the rows still dirty, a
    // growth undone)
    void commit(table_t& t, const graph::graph_t& world);
    // the columns into a later graph of the frame (their handles then name its resources)
    void import(table_t& t, graph::graph_t& g);
    // builds of any table whose rows changed what they describe, since start: whatever was derived from table contents
    // compares it
    TAU_ENGINE_API u64_t changes();
    // this frame's buffer of a column
    TAU_ENGINE_API graph::buffer_h buffer(const table_t& t, u32_t column);
    TAU_ENGINE_API VkDeviceAddress address(const table_t& t, u32_t column);
} // namespace tau::renderer::table
