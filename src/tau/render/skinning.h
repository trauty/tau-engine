#pragma once

#include "tau/defines.h"
#include "tau/math.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

#include <span>
#include <vector>

namespace tau { struct mesh_t; }

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

// deformed copies: a skinned or morphed mesh renderer draws its own vertices, written by the skin pass from the mesh's
// rest pose, its own part slots point at them (uvs and indices stay from the mesh), so every reader sees the pose
namespace tau::renderer::skinning
{
    struct copy_t
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        // positions, previous positions, normals, then tangents at tangents_at
        VkDeviceAddress address = 0;
        VkDeviceSize tangents_at = 0;
        u32 vertex_count = 0;
        u32 first_slot = ~0u;
        u32 part_count = 0;
        // the mesh it copies and that mesh's buffer (a reload brings another): either changing needs another copy
        u64 mesh = 0;
        VkBuffer source = VK_NULL_HANDLE;
        // the pose it was last deformed to; settle: deform once more so the previous positions catch up
        u64 version = ~0ull;
        // the component's weights it was deformed with: written directly (inspector, game code) they differ
        std::vector<f32> weights;
        // its pose's mesh-space bounds (the joints' boxes through the palette; empty before the first): the software
        // top level's box
        vec3 bounds_min = {1e30f, 1e30f, 1e30f};
        vec3 bounds_max = {-1e30f, -1e30f, -1e30f};
        bool settle = false;
        bool written = false;
    };

    void init();
    void shutdown();

    bool create(const mesh_t& mesh, u64 mesh_guid, copy_t& out);
    // after the frames in flight
    void destroy(copy_t& copy);

    // this frame's pose: mesh space joint matrices (empty: morph targets only), the morph weights
    void deform(copy_t& copy, const mesh_t& mesh, std::span<const mat4> palette, std::span<const f32> weights);

    // first in the world graph: the skin pass, then the refit requests for the BLAS work after it
    void build(graph::graph_t& g);
    // after the world graph executed: a skin pass that did not run queues its jobs again
    void commit(const graph::graph_t& world);

    struct stats_t
    {
        u32 copies = 0;
        u64 bytes = 0;
        // last frame
        u32 deformed = 0;
        u64 vertices = 0;
    };
    stats_t stats();
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::skinning
