#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

#include <span>
#include <string>
#include <vector>

// GPU time per render graph pass from timestamp queries, read back when the frame slot comes round again: means over
// an accumulation (reports) and the last frames pass by pass (a profiler)
namespace tau::renderer::gpu_timers
{
    constexpr u32 NO_SCOPE = 0xffffffff;

    struct result_t
    {
        std::string name;
        f64 mean_ms = 0.0;
        // frames that ran the pass
        u32 frames = 0;
    };

    // queries are written from the next frame on; turning it on starts the history empty
    TAU_ENGINE_API void enable(bool on);
    TAU_ENGINE_API bool enabled();

    // sums only while on (a warm-up runs before), turning it on clears them
    TAU_ENGINE_API void accumulate(bool on);

    // "frame" first, then the passes in first-seen order; a name used twice in a frame (two views) is summed
    TAU_ENGINE_API std::vector<result_t> results();

    // a pass's or scope's name by id, kept for the process (a game library's after its unload)
    TAU_ENGINE_API const char* name(u32 id);

    // a node of the scopes' tree (graph::scope_t): the same name under the same parent is one node across frames
    // and graphs; parent NO_SCOPE: a root (a view, the frame's world-wide work, a frame producer)
    struct scope_node_t
    {
        u32 name = 0;
        u32 parent = NO_SCOPE;
    };
    TAU_ENGINE_API scope_node_t scope_node(u32 scope);

    struct pass_time_t
    {
        u32 name = 0;
        u32 scope = NO_SCOPE;
        f32 ms = 0.0f;
    };

    struct frame_t
    {
        // cpu_timers::frame_index() of the frame that recorded it
        u64 frame = 0;
        // the command buffer, start to end
        f32 ms = 0.0f;
        // in recording order
        std::span<const pass_time_t> passes;
    };

    constexpr u32 HISTORY = 1024;
    // the frames read back since enabled, at most HISTORY; back 0 is the newest. A frame's passes stay valid until
    // the next frame is read back
    TAU_ENGINE_API u32 history_size();
    TAU_ENGINE_API frame_t history(u32 back);

    void init();
    void shutdown();

    void begin_frame(VkCommandBuffer cmd, u32 frame_slot);
    void end_frame(VkCommandBuffer cmd);
    // this frame writes timestamps (enabled at its begin)
    bool recording();
    // the node of name under parent, made on first use
    u32 scope(u32 parent, const char* name);
    void begin_pass(VkCommandBuffer cmd, const char* name, u32 scope);
    void end_pass(VkCommandBuffer cmd);

    // after the slot's frame finished
    void collect(u32 frame_slot);
} // namespace tau::renderer::gpu_timers
