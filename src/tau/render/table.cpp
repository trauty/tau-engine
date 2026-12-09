#include "table.h"

#include "tau/log.h"
#include "tau/profiling.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>

namespace tau::renderer::table
{
    namespace
    {
        // the deletion callback carries the table in the slot's top bits
        constexpr u32_t SLOT_BITS = 24;
        constexpr u32_t SLOT_MASK = (1u << SLOT_BITS) - 1;
        std::array<table_t*, 256> g_tables = {};
        // a destroyed table's id, until the releases queued before the destroy ran: not reused
        std::array<bool, 256> g_retired = {};
        std::atomic<u64_t> g_changes{0};

        // locked
        void free_range(table_t& t, u32_t first, u32_t count)
        {
            const auto at = std::lower_bound(t.free.begin(), t.free.end(), first,
                                             [](const range_t& r, u32_t f) { return r.first < f; });
            const auto it = t.free.insert(at, {first, count});
            const std::size_t i = static_cast<std::size_t>(it - t.free.begin());
            if (i + 1 < t.free.size() && t.free[i].first + t.free[i].count == t.free[i + 1].first)
            {
                t.free[i].count += t.free[i + 1].count;
                t.free.erase(t.free.begin() + static_cast<std::ptrdiff_t>(i) + 1);
            }
            if (i > 0 && t.free[i - 1].first + t.free[i - 1].count == t.free[i].first)
            {
                t.free[i - 1].count += t.free[i].count;
                t.free.erase(t.free.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }

        void release_now(u32_t packed, u32_t count)
        {
            table_t* t = g_tables[packed >> SLOT_BITS];
            if (!t) { return; }
            const u32_t first = packed & SLOT_MASK;
            // outside the table's lock: the hook takes its module's own
            if (t->on_free) { t->on_free(first, count); }
            std::scoped_lock lock(t->mutex);
            free_range(*t, first, count);
            t->used -= count;
        }

        // queued behind every release of the destroyed table (the queue is FIFO)
        void free_id(u32_t id, u32_t) { g_retired[id] = false; }

        void create_buffer(table_t& t, column_t& c, u32_t slots)
        {
            const VkBufferCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = VkDeviceSize(std::max(slots, 1u)) * c.stride,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | c.usage,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            VK_CHECK(vmaCreateBuffer(ctx.allocator, &info, &alloc, &c.buffer, &c.allocation, nullptr));
            device::name(c.buffer, VK_OBJECT_TYPE_BUFFER, c.name.c_str());
            device::name_allocation(c.allocation, ("table: " + c.name).c_str());
            c.address = get_buffer_address(c.buffer);
            (void)t;
        }

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const table_t& t = **static_cast<table_t* const*>(data);
            const u32_t growth_copies = t.grew ? static_cast<u32_t>(t.columns.size()) : 0;
            for (std::size_t i = 0; i < t.copies.size(); i++)
            {
                const copy_t& c = t.copies[i];
                vkCmdCopyBuffer(rc.cmd, c.src, t.columns[c.column].buffer, 1, &c.region);
                // changed rows overwrite what the growth copied
                if (i + 1 == growth_copies && t.copies.size() > growth_copies)
                {
                    const VkMemoryBarrier2 barrier = {
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                        .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    };
                    const VkDependencyInfo dependency = {
                        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        .memoryBarrierCount = 1,
                        .pMemoryBarriers = &barrier,
                    };
                    vkCmdPipelineBarrier2(rc.cmd, &dependency);
                }
            }
        }
    } // namespace

    void create(table_t& t, const char* name, std::initializer_list<column_desc_t> columns, u32_t initial_slots)
    {
        std::scoped_lock lock(t.mutex);
        t.name = name;
        t.id = 0;
        while (t.id < g_tables.size() && (g_tables[t.id] != nullptr || g_retired[t.id])) { t.id++; }
        if (t.id == g_tables.size())
        {
            TAU_LOG_FATAL("TABLE", "More than {} frame tables", g_tables.size());
            abort();
        }
        g_tables[t.id] = &t;

        t.columns.clear();
        for (const column_desc_t& d : columns)
        {
            column_t& c = t.columns.emplace_back();
            c.name = d.name;
            c.old_name = std::string(d.name) + " (old)";
            c.stride = d.stride;
            c.usage = d.usage;
            create_buffer(t, c, initial_slots);
        }
        t.gpu_slots = initial_slots;
    }

    void destroy(table_t& t)
    {
        std::scoped_lock lock(t.mutex);
        // frames in flight may still read them
        for (column_t& c : t.columns)
        {
            if (c.buffer != VK_NULL_HANDLE) { deletion::retire(deletion::buffer(c.buffer, c.allocation)); }
        }
        // a growth not committed yet
        for (const table_t::old_column_t& old : t.old_columns)
        {
            deletion::retire(deletion::buffer(old.buffer, old.allocation));
        }
        t.old_columns.clear();
        t.uploading.clear();
        t.staged = false;
        t.columns.clear();
        if (t.id < g_tables.size() && g_tables[t.id] == &t)
        {
            g_tables[t.id] = nullptr;
            g_retired[t.id] = true;
            deletion::retire(deletion::callback(&free_id, t.id, 0));
        }
        t.free.clear();
        t.dirty.clear();
        t.copies.clear();
        t.slots = 0;
        t.used = 0;
        t.gpu_slots = 0;
    }

    u32_t alloc(table_t& t, u32_t count)
    {
        if (count == 0) { return NO_SLOT; }

        std::scoped_lock lock(t.mutex);
        t.used += count;
        for (std::size_t i = 0; i < t.free.size(); i++)
        {
            range_t& r = t.free[i];
            if (r.count < count) { continue; }
            const u32_t first = r.first;
            if (first + count > t.slots)
            {
                TAU_LOG_FATAL("TABLE", "{}: free range {}+{} past its {} slots", t.name, first, count, t.slots);
                abort();
            }
            r.first += count;
            r.count -= count;
            if (r.count == 0) { t.free.erase(t.free.begin() + static_cast<std::ptrdiff_t>(i)); }
            return first;
        }

        // none fits: the mirror grows at its end, taking a free tail along
        u32_t first = t.slots;
        if (!t.free.empty() && t.free.back().first + t.free.back().count == first)
        {
            first = t.free.back().first;
            t.free.pop_back();
        }
        t.slots = first + count;
        if (t.slots > SLOT_MASK)
        {
            TAU_LOG_FATAL("TABLE", "{}: more than {} slots", t.name, SLOT_MASK);
            abort();
        }
        for (column_t& c : t.columns) { c.rows.resize(VkDeviceSize(t.slots) * c.stride); }
        return first;
    }

    void release(table_t& t, u32_t first, u32_t count, u32_t extra_frames)
    {
        if (first == NO_SLOT || count == 0) { return; }
        deletion::retire(deletion::callback(&release_now, (t.id << SLOT_BITS) | first, count),
                         deletion::render_value() + extra_frames);
    }

    void release_immediately(table_t& t, u32_t first, u32_t count)
    {
        if (first == NO_SLOT || count == 0) { return; }
        if (t.on_free) { t.on_free(first, count); }
        std::scoped_lock lock(t.mutex);
        free_range(t, first, count);
        t.used -= count;
    }

    void write(table_t& t, u32_t column, u32_t slot, const void* row)
    {
        std::scoped_lock lock(t.mutex);
        column_t& c = t.columns[column];
        std::memcpy(c.rows.data() + VkDeviceSize(slot) * c.stride, row, c.stride);
        t.dirty.push_back(slot);
        t.changed = true;
    }

    void build(table_t& t, graph::graph_t& g)
    {
        ZoneScoped;
        std::scoped_lock lock(t.mutex);
        t.copies.clear();
        t.old_columns.clear();
        t.grew = false;
        t.pass = {};

        if (t.slots > t.gpu_slots)
        {
            // bigger buffers, the old rows copied on this queue
            const u32_t slots = std::max(t.slots, t.gpu_slots + t.gpu_slots / 2);
            for (u32_t i = 0; i < t.columns.size(); i++)
            {
                column_t& c = t.columns[i];
                t.old_columns.push_back({c.buffer, c.allocation, c.address});
                create_buffer(t, c, slots);
                t.copies.push_back({
                    i, t.old_columns.back().buffer, {0, 0, VkDeviceSize(t.gpu_slots) * c.stride}
                });
            }
            t.old_gpu_slots = t.gpu_slots;
            t.gpu_slots = slots;
            t.grew = true;
        }

        // changed rows in runs, one copy per run and column from this frame's upload memory
        t.uploading.clear();
        std::swap(t.uploading, t.dirty);
        std::sort(t.uploading.begin(), t.uploading.end());
        t.uploading.erase(std::unique(t.uploading.begin(), t.uploading.end()), t.uploading.end());
        for (std::size_t i = 0; i < t.uploading.size();)
        {
            std::size_t end = i + 1;
            while (end < t.uploading.size() && t.uploading[end] == t.uploading[end - 1] + 1) { end++; }
            const u32_t first = t.uploading[i];
            const u32_t count = static_cast<u32_t>(end - i);
            for (u32_t ci = 0; ci < t.columns.size(); ci++)
            {
                const column_t& c = t.columns[ci];
                const VkDeviceSize bytes = VkDeviceSize(count) * c.stride;
                const frame_upload_t src = upload_frame_buffer(c.rows.data() + VkDeviceSize(first) * c.stride, bytes);
                t.copies.push_back({
                    ci, src.buffer, {src.offset, VkDeviceSize(first) * c.stride, bytes}
                });
            }
            i = end;
        }
        t.uploading_changed = t.changed;
        t.changed = false;
        t.staged = true;

        for (column_t& c : t.columns)
        {
            c.handle =
                graph::import_buffer(g, c.name.c_str(), c.buffer, VkDeviceSize(t.gpu_slots) * c.stride, c.address);
        }
        if (t.copies.empty()) { return; }

        table_t* const self = &t;
        t.pass = graph::add_pass(g, t.name.c_str(), &record, self, graph::PASS_SIDE_EFFECT);
        for (u32_t ci = 0; ci < t.columns.size(); ci++)
        {
            graph::use(g, t.pass, t.columns[ci].handle, graph::access_e::TRANSFER_DST);
            if (t.grew)
            {
                const column_t& c = t.columns[ci];
                graph::use(g, t.pass,
                           graph::import_buffer(g, c.old_name.c_str(), t.old_columns[ci].buffer,
                                                VkDeviceSize(t.copies[ci].region.size)),
                           graph::access_e::TRANSFER_SRC);
            }
        }
    }

    void commit(table_t& t, const graph::graph_t& world)
    {
        std::scoped_lock lock(t.mutex);
        if (!t.staged) { return; }
        t.staged = false;
        if (!t.pass.valid() || !graph::failed(world, t.pass))
        {
            for (const table_t::old_column_t& old : t.old_columns)
            {
                deletion::retire(deletion::buffer(old.buffer, old.allocation));
            }
            if (t.grew)
            {
                TAU_LOG_INFO("TABLE", "{} grew from {} to {} slots", t.name, t.old_gpu_slots, t.gpu_slots);
                t.growths++;
            }
            if (t.uploading_changed) { g_changes.fetch_add(1, std::memory_order_relaxed); }
        }
        else
        {
            // nothing read the new columns
            for (u32_t ci = 0; ci < t.old_columns.size(); ci++)
            {
                column_t& c = t.columns[ci];
                deletion::retire(deletion::buffer(c.buffer, c.allocation));
                c.buffer = t.old_columns[ci].buffer;
                c.allocation = t.old_columns[ci].allocation;
                c.address = t.old_columns[ci].address;
            }
            if (t.grew) { t.gpu_slots = t.old_gpu_slots; }
            t.dirty.insert(t.dirty.end(), t.uploading.begin(), t.uploading.end());
            t.changed |= t.uploading_changed;
        }
        t.old_columns.clear();
        t.uploading.clear();
        t.grew = false;
    }

    void import(table_t& t, graph::graph_t& g)
    {
        std::scoped_lock lock(t.mutex);
        for (column_t& c : t.columns)
        {
            c.handle =
                graph::import_buffer(g, c.name.c_str(), c.buffer, VkDeviceSize(t.gpu_slots) * c.stride, c.address);
        }
    }

    void read(table_t& t, u32_t column, u32_t slot, void* row)
    {
        std::scoped_lock lock(t.mutex);
        const column_t& c = t.columns[column];
        std::memcpy(row, c.rows.data() + VkDeviceSize(slot) * c.stride, c.stride);
    }

    std::unique_lock<std::mutex> lock(table_t& t) { return std::unique_lock<std::mutex>(t.mutex); }

    void* row(table_t& t, u32_t column, u32_t slot)
    {
        column_t& c = t.columns[column];
        return c.rows.data() + VkDeviceSize(slot) * c.stride;
    }

    void mark_dirty(table_t& t, u32_t slot, bool derived_only)
    {
        t.dirty.push_back(slot);
        t.changed |= !derived_only;
    }

    u64_t changes() { return g_changes.load(std::memory_order_relaxed); }

    graph::buffer_h buffer(const table_t& t, u32_t column) { return t.columns[column].handle; }

    VkDeviceAddress address(const table_t& t, u32_t column) { return t.columns[column].address; }
} // namespace tau::renderer::table
