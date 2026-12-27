#pragma once

#include "tau/components/sway.h"
#include "tau/defines.h"
#include "tau/ecs.h"
#include "tau/math.h"
#include "tau/render/table.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

#include <span>
#include <vector>

namespace tau { struct world_t; }

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

namespace tau::renderer { struct render_scene_t; }

// a scene's sway_t: a row each (gpu::SwayPlant) the instances under it name, how it leans kept on the GPU by sway.slang
// (gpu::Sway), read by every raster fetch of a vertex (tau_sway.slang). Rays cannot bend a mesh: each instance has a
// second row for them, sheared as a whole along with the bend (cs_sway_rays; not on devices without ray queries, there
// rays see it at rest), and rays that leave a plant start where they have it (tau_sway_rays.slang)
namespace tau::renderer::sway
{
    struct plant_t
    {
        ecs::entity_t entity = ecs::NULL_ENTITY;
        u32 row = table::NO_SLOT;
        // as linked
        sway_t as;
        u32 tree = 0;
        bool seen = false;
        bool relink = true;
        // the instance slots that name its row
        std::vector<u32> slots;
        // beside each: its row for rays, NO_SLOT for none
        std::vector<u32> twins;
        // in the first instance's space, as its row has them (gpu::SwayPlant): where it stands, its stem from there
        vec3 root;
        vec3 top;
        // its furthest point from the root, in stems
        f32 reach = 1.0f;
        // scaled to nothing when it was linked: no stem yet
        bool flat = false;
        // seconds it swings on once nothing moves it any more, those left of them
        f32 settles = 0.0f;
        f32 stirred = 0.0f;
        // and the main view is near: its shadows follow
        bool swings = false;
    };

    struct plants_t
    {
        table::table_t table; // gpu::SwayPlant
        bool created = false;
        std::vector<plant_t> plants;
        // by entity index: the position in plants, NO_SLOT for none
        std::vector<u32> index;
        // per row: how far the wind may take a point of it, in its height, and metres of trembling beside that
        struct margin_t
        {
            f32 heights = 0.0f;
            f32 metres = 0.0f;
        };
        std::vector<margin_t> margins;
        // by instance slot: its row for rays, NO_SLOT for none
        std::vector<u32> twin_of;
        std::vector<gpu::SwayTwin> twins;
        bool twins_changed = false;
        // some plant is not at rest: the rays' rows change
        bool stirred = false;
        // frames since the world stood still
        u32 held = 0;
        // renderers whose instances were written anew since the last sync
        std::vector<ecs::entity_t> resolved;
        u32 links_version = 0;
        // seconds the world moved on since the GPU's last step
        f32 owed = 0.0f;

        VkBuffer buffer = VK_NULL_HANDLE; // gpu::Sway per row
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress address = 0;
        u32 capacity = 0;
        // what the next step goes on from: its own rows, or those of the buffer it grew from (kept until then)
        VkDeviceAddress before = 0;
        u32 kept = 0;
        VkBuffer old = VK_NULL_HANDLE;
        VmaAllocation old_allocation = VK_NULL_HANDLE;
        bool out_of_memory = false;
        graph::pass_h pass;

        // this frame's: the slots of the plants that swing, a box around each that casts shadows
        std::vector<u32> swinging;
        struct box_t
        {
            vec3 lo;
            vec3 hi;
        };
        std::vector<box_t> boxes;
    };

    void init();
    void shutdown();

    // after the renderers: the rows, and the instances under each sway_t name them
    void sync(render_scene_t& s, world_t& world);
    // a load: the instance slots are given out anew
    void clear(render_scene_t& s);
    void destroy(render_scene_t& s);
    // another registry: every plant looked up again
    void detach(render_scene_t& s);

    // metres an instance's box grows by to hold it however the wind bends it; row: its deform, instances: every slot's
    f32 margin(const render_scene_t& s, std::span<const gpu::Instance> instances, u32 row);
    // an instance slot's row for rays, NO_SLOT for none
    u32 ray_twin(const render_scene_t& s, u32 slot);
    // before the light shadows and build: which plants are not at rest, and which of those are near the main view
    // (null: none)
    void stir(render_scene_t& s, const world_t& world, const vec3* eye, f32 distance);
    // the world graph, after the scene's tables, before its TLAS: a step of every plant, their rows for rays
    void build(render_scene_t& s, const world_t& world, graph::graph_t& g);
    void commit(render_scene_t& s, const graph::graph_t& world);
    // gpu::Sway per row, 0 without plants
    VkDeviceAddress address(const render_scene_t& s);

    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::sway
