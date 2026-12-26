#include "gpu_timers.h"

#include "tau/containers/flat_map.h"
#include "tau/containers/name_table.h"
#include "tau/cpu_timers.h"
#include "tau/log.h"
#include "tau/rhi/context.h"
#include "tau/rhi/renderer_constants.h"

#include <array>

namespace tau::renderer::gpu_timers
{
    namespace
    {
        // two queries per pass plus the frame's pair; a frame with more passes grows every slot's pool
        constexpr u32 INITIAL_QUERIES = 1024;

        struct entry_t
        {
            u32 name = 0;
            u32 scope = NO_SCOPE;
        };

        struct slot_t
        {
            VkQueryPool pool = VK_NULL_HANDLE;
            u32 capacity = 0;
            // each begin / end pair's pass, pair 0 is the frame
            std::vector<entry_t> entries;
            u32 used = 0;
            bool recorded = false;
            u64 frame = 0;
        };

        struct total_t
        {
            u32 name = 0;
            f64 sum_ms = 0.0;
            u32 frames = 0;
            // this frame's share, a name can run more than once per frame
            f64 frame_ms = 0.0;
            bool seen = false;
        };

        struct history_t
        {
            u64 frame = 0;
            f32 ms = 0.0f;
            std::vector<pass_time_t> passes;
        };

        slot_t slots[MAX_FRAMES_IN_FLIGHT];
        slot_t* cur = nullptr;
        u32 wanted_queries = INITIAL_QUERIES;
        bool grow_logged = false;

        name_table_t names;
        u32 frame_name = 0;
        std::vector<scope_node_t> nodes;
        // (parent, name) -> node; a key another pair holds: the next one
        flat_map_t<u32> node_lookup;

        std::vector<total_t> totals;
        // name -> totals index
        flat_map_t<u32> total_lookup;
        std::vector<u64> stamps;

        std::array<history_t, HISTORY> ring;
        u32 ring_next = 0;
        u32 ring_size = 0;

        bool is_enabled = false;
        bool is_accumulating = false;
        bool supported = false;

        bool create_pool(slot_t& slot, u32 queries)
        {
            const VkQueryPoolCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = queries,
            };
            if (vkCreateQueryPool(ctx.device, &info, nullptr, &slot.pool) != VK_SUCCESS)
            {
                slot.pool = VK_NULL_HANDLE;
                slot.capacity = 0;
                return false;
            }
            slot.capacity = queries;
            slot.entries.reserve(queries / 2);
            if (stamps.size() < queries) { stamps.resize(queries); }
            return true;
        }

        total_t& total_of(u32 name)
        {
            if (const u32* index = total_lookup.find(name)) { return totals[*index]; }
            total_lookup[name] = static_cast<u32>(totals.size());
            return totals.emplace_back(total_t{.name = name});
        }

        void write(VkCommandBuffer cmd, VkPipelineStageFlags2 stage)
        { vkCmdWriteTimestamp2(cmd, stage, cur->pool, cur->used++); }
    } // namespace

    void enable(bool on)
    {
        const bool was = is_enabled;
        is_enabled = on && supported;
        if (is_enabled && !was) { ring_size = 0; }
        // the history's memory goes with it (a few MB with many views)
        if (!is_enabled && was)
        {
            for (history_t& h : ring) { std::vector<pass_time_t>().swap(h.passes); }
            ring_size = 0;
        }
    }

    bool enabled() { return is_enabled; }

    void accumulate(bool on)
    {
        if (on && !is_accumulating)
        {
            for (total_t& t : totals)
            {
                t.sum_ms = 0.0;
                t.frames = 0;
            }
        }
        is_accumulating = on;
    }

    std::vector<result_t> results()
    {
        std::vector<result_t> out;
        for (const total_t& t : totals)
        {
            if (t.frames > 0) { out.push_back({names.get(t.name), t.sum_ms / t.frames, t.frames}); }
        }
        return out;
    }

    const char* name(u32 id) { return names.get(id); }

    scope_node_t scope_node(u32 scope) { return scope < nodes.size() ? nodes[scope] : scope_node_t{}; }

    u32 history_size() { return ring_size; }

    frame_t history(u32 back)
    {
        if (back >= ring_size) { return {}; }
        const history_t& h = ring[(ring_next + HISTORY - 1 - back) % HISTORY];
        return {.frame = h.frame, .ms = h.ms, .passes = h.passes};
    }

    void init()
    {
        u32 family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &family_count, families.data());

        const u32 graphics = ctx.queue_fam_indices.graphics_family.value();
        supported = families[graphics].timestampValidBits > 0 && ctx.properties.limits.timestampPeriod > 0.0f;
        if (!supported)
        {
            TAU_LOG_WARN("RENDERER", "The graphics queue has no timestamps, GPU pass timers are off");
            return;
        }

        for (slot_t& slot : slots) { create_pool(slot, wanted_queries); }
        frame_name = names.intern("frame");
        totals.reserve(64);
    }

    void shutdown()
    {
        for (slot_t& slot : slots)
        {
            if (slot.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, slot.pool, nullptr); }
            slot = {};
        }
        totals.clear();
        total_lookup.clear();
        ring_size = 0;
        cur = nullptr;
    }

    void begin_frame(VkCommandBuffer cmd, u32 frame_slot)
    {
        cur = nullptr;
        if (!is_enabled) { return; }

        slot_t& slot = slots[frame_slot];
        // the slot's last frame is done: its pool can go
        if (slot.capacity < wanted_queries)
        {
            if (slot.pool != VK_NULL_HANDLE) { vkDestroyQueryPool(ctx.device, slot.pool, nullptr); }
            slot.pool = VK_NULL_HANDLE;
            if (!create_pool(slot, wanted_queries)) { return; }
        }

        cur = &slot;
        cur->entries.clear();
        cur->used = 0;
        cur->recorded = true;
        cur->frame = cpu_timers::frame_index();
        vkCmdResetQueryPool(cmd, cur->pool, 0, cur->capacity);

        // the frame is pair 0, its end goes into query 1 at end_frame
        cur->entries.push_back({.name = frame_name});
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, cur->pool, 0);
        cur->used = 2;
    }

    void end_frame(VkCommandBuffer cmd)
    {
        if (!cur) { return; }
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cur->pool, 1);
        cur = nullptr;
    }

    bool recording() { return cur != nullptr; }

    u32 scope(u32 parent, const char* scope_name)
    {
        const u32 id = names.intern(scope_name ? scope_name : "");
        for (u32 key = (parent * 0x9E3779B1u) ^ id;; key++)
        {
            const u32* node = node_lookup.find(key);
            if (!node)
            {
                const u32 added = static_cast<u32>(nodes.size());
                nodes.push_back({.name = id, .parent = parent});
                node_lookup[key] = added;
                return added;
            }
            if (nodes[*node].name == id && nodes[*node].parent == parent) { return *node; }
        }
    }

    void begin_pass(VkCommandBuffer cmd, const char* pass_name, u32 pass_scope)
    {
        if (!cur) { return; }
        if (cur->used + 2 > cur->capacity)
        {
            // the passes past the pool go untimed this frame; every slot grows at its next frame
            if (wanted_queries <= cur->capacity)
            {
                wanted_queries = cur->capacity * 2;
                if (!grow_logged)
                {
                    TAU_LOG_INFO("RENDERER", "More than {} timed passes in a frame: the GPU timers' pools grow to {}",
                                 cur->capacity / 2 - 1, wanted_queries / 2 - 1);
                    grow_logged = true;
                }
            }
            return;
        }

        cur->entries.push_back({.name = names.intern(pass_name ? pass_name : "rg_pass"), .scope = pass_scope});
        write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    }

    void end_pass(VkCommandBuffer cmd)
    {
        // odd: its begin was written
        if (!cur || cur->used % 2 == 0) { return; }
        write(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    }

    void collect(u32 frame_slot)
    {
        slot_t& slot = slots[frame_slot];
        if (!slot.recorded) { return; }
        slot.recorded = false;

        const u32 count = slot.used;
        if (vkGetQueryPoolResults(ctx.device, slot.pool, 0, count, count * sizeof(u64), stamps.data(), sizeof(u64),
                                  VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        {
            return;
        }

        const f64 period_ms = static_cast<f64>(ctx.properties.limits.timestampPeriod) * 1e-6;
        // a pass without work on the GPU (an inline buffer update) may end before it began
        const auto pair_ms = [&](size_t pair)
        {
            const u64 begin = stamps[pair * 2], end = stamps[pair * 2 + 1];
            return end > begin ? static_cast<f64>(end - begin) * period_ms : 0.0;
        };
        const size_t pairs = std::min(slot.entries.size(), static_cast<size_t>(count / 2));

        history_t& h = ring[ring_next];
        ring_next = (ring_next + 1) % HISTORY;
        ring_size = std::min(ring_size + 1, HISTORY);
        h.frame = slot.frame;
        h.ms = pairs > 0 ? static_cast<f32>(pair_ms(0)) : 0.0f;
        h.passes.clear();
        for (size_t pair = 1; pair < pairs; pair++)
        {
            const entry_t& e = slot.entries[pair];
            h.passes.push_back({.name = e.name, .scope = e.scope, .ms = static_cast<f32>(pair_ms(pair))});
        }

        if (!is_accumulating) { return; }
        for (size_t pair = 0; pair < pairs; pair++)
        {
            total_t& t = total_of(slot.entries[pair].name);
            t.frame_ms += pair_ms(pair);
            t.seen = true;
        }
        for (total_t& t : totals)
        {
            if (!t.seen) { continue; }
            t.sum_ms += t.frame_ms;
            t.frames++;
            t.frame_ms = 0.0;
            t.seen = false;
        }
    }
} // namespace tau::renderer::gpu_timers
