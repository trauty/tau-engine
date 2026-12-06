#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/graph.h"

#include <vector>

// what a view's last frame left: whether its persistent targets still describe the same view, and the parity of the
// pair a target is written to this frame (the other holds last frame's)
namespace tau::renderer::history
{
    struct history_t
    {
        u32_t view_hash = 0;
        // the frame this history was begun for
        u64_t frame = 0;
        // last frame's targets may be read
        bool valid = false;
        // a camera cut this frame (explicit or detected); valid is false then
        bool cut = false;
        u32_t parity = 0;
        // the view starts over: its first frame, another scene or a load, an explicit cut, another camera, a jump (not
        // a turn or a resize); for state that outlives screen histories (exposure)
        bool restart = false;
    };

    struct view_input_t
    {
        u32_t view_hash = 0;
        VkExtent2D extent{};
        vec3 position;
        // the view's forward direction
        vec3 forward;
        // what the view looks through: a scene camera entity + 1, 0 for a submitted view
        u64_t camera_key = 0;
        // the scene the view shows and its load count
        const void* scene = nullptr;
        u32_t loads = 0;
    };

    // once per view and frame, before any pass reads its history
    history_t begin(const view_input_t& in, u64_t frame_number);

    // the view's next frame starts over
    TAU_ENGINE_API void cut(u32_t view_hash);

    // a target pair: this frame's (parity) and last frame's, persistent per view
    struct pair_t
    {
        graph::image_h current;
        graph::image_h previous;
        // previous holds last frame's: the view's history is valid and the pair was declared last frame alike
        bool valid = false;
    };
    // names must outlive the graph's frame (string literals); declared again in the same frame: the same pair
    pair_t persistent_pair(graph::graph_t& g, const history_t& h, const char* current_name, const char* previous_name,
                           const graph::image_desc_t& desc);
    // the pair freed now in every view that declared it (persistent_pair's current name); not in a frame that
    // declares it
    void release_pair(graph::graph_t& g, const char* current_name);

    // views that were never rendered lately are forgotten after this many frames
    void collect(u64_t frame_number);
} // namespace tau::renderer::history
