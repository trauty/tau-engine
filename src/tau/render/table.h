#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

// a frame-owned GPU table: fixed-size rows in one or more columns sharing slot numbers, a CPU mirror written from any
// thread, changed rows copied and growth done in the frame's command buffer (graphics queue, no ownership transfers)
namespace tau::renderer::table
{
    constexpr u32 NO_SLOT = ~0u;

    struct column_t
    {
        std::string name;
        std::string old_name;
        u32 stride = 0;
        VkBufferUsageFlags usage = 0;
        std::vector<u8> rows;

        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress address = 0;
        graph::buffer_h handle;
    };

    struct range_t
    {
        u32 first = 0;
        u32 count = 0;
    };

    struct copy_t
    {
        u32 column = 0;
        VkBuffer src = VK_NULL_HANDLE;
        VkBufferCopy region{};
    };

    struct table_t
    {
        mutable std::mutex mutex;
        std::string name;
        u32 id = 0;
        std::vector<column_t> columns;

        // CPU slots; the GPU follows at the next build
        u32 slots = 0;
        u32 used = 0;
        std::vector<range_t> free;
        std::vector<u32> dirty;
        // a dirty row changed what it describes (not only state derived from it): counts in changes()
        bool changed = false;

        u32 gpu_slots = 0;
        u32 growths = 0;

        // given back after the frames in flight, before the slots are reused (outside the table's lock)
        void (*on_free)(u32 first, u32 count) = nullptr;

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
        std::vector<u32> uploading;
        std::vector<old_column_t> old_columns;
        u32 old_gpu_slots = 0;
        bool uploading_changed = false;
        bool staged = false;
        graph::pass_h pass;
    };

    struct column_desc_t
    {
        const char* name;
        u32 stride;
        // beyond storage, address and copies
        VkBufferUsageFlags usage = 0;
    };

    // after the frame layer's init
    void create(table_t& t, const char* name, std::initializer_list<column_desc_t> columns, u32 initial_slots);
    void destroy(table_t& t);

    // any thread: a contiguous slot range
    TAU_ENGINE_API u32 alloc(table_t& t, u32 count);
    // freed after the frames in flight, `extra_frames` more for readers a frame behind
    TAU_ENGINE_API void release(table_t& t, u32 first, u32 count, u32 extra_frames = 0);
    // any thread: the row reaches the GPU with the next build
    // at once: for a load, which starts every history over (nothing names the slots a frame later)
    TAU_ENGINE_API void release_immediately(table_t& t, u32 first, u32 count);
    TAU_ENGINE_API void write(table_t& t, u32 column, u32 slot, const void* row);
    TAU_ENGINE_API void read(const table_t& t, u32 column, u32 slot, void* row);

    [[noreturn]] TAU_ENGINE_API void stride_mismatch(const table_t& t, u32 column, size_t size);

    // many rows under one lock (lock()): row<T>() in place, mark_dirty() for the next build; a const table gives
    // const rows and no mark_dirty
    template <class table_ref_t>
    struct locked_t
    {
        static constexpr bool WRITABLE = !std::is_const_v<table_ref_t>;
        template <class row_t>
        using row_ptr_t = std::conditional_t<WRITABLE, row_t, const row_t>*;

        table_ref_t& table;
        std::unique_lock<std::mutex> lock;

        // row_t: the column's row type (its stride, checked)
        template <class row_t>
        row_ptr_t<row_t> row(u32 column, u32 slot) const
        {
            auto& c = table.columns[column];
            if (sizeof(row_t) != c.stride) [[unlikely]] { stride_mismatch(table, column, sizeof(row_t)); }
            return reinterpret_cast<row_ptr_t<row_t>>(c.rows.data() + size_t(slot) * c.stride);
        }

        // derived_only: only state another system derives into the row changed, not in changes()
        void mark_dirty(u32 slot, bool derived_only = false) const
            requires WRITABLE
        {
            table.dirty.push_back(slot);
            table.changed |= !derived_only;
        }

        u32 slots() const { return table.slots; }
    };

    inline locked_t<table_t> lock(table_t& t) { return {t, std::unique_lock<std::mutex>(t.mutex)}; }
    inline locked_t<const table_t> lock(const table_t& t) { return {t, std::unique_lock<std::mutex>(t.mutex)}; }

    // once a frame in the world graph: grows, copies the changed rows, imports the columns
    void build(table_t& t, graph::graph_t& g);
    // after the world graph executed: a copy that did not run is done again next frame (the rows still dirty, a
    // growth undone)
    void commit(table_t& t, const graph::graph_t& world);
    // the columns into a later graph of the frame (their handles then name its resources)
    void import(table_t& t, graph::graph_t& g);
    // builds of any table whose rows changed what they describe, since start: whatever was derived from table contents
    // compares it
    TAU_ENGINE_API u64 changes();
    // this frame's buffer of a column
    TAU_ENGINE_API graph::buffer_h buffer(const table_t& t, u32 column);
    TAU_ENGINE_API VkDeviceAddress address(const table_t& t, u32 column);
} // namespace tau::renderer::table
