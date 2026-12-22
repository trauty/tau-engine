#pragma once

#include "tau/defines.h"
#include "tau/render/bvh.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

#include <mutex>
#include <span>
#include <vector>

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

// the mesh part table: records with their mesh buffer's addresses, owned by the frame (graphics queue);
// mesh buffers themselves never move, see mesh.cpp
namespace tau::renderer::geometry
{
    constexpr u32 NO_SLOT = ~0u;

    // after the frame layer's init
    void init();
    void shutdown();

    struct parts_desc_t
    {
        std::span<const gpu::MeshPart> parts;
        // deformed vertices: the ray structures follow them through refit_parts() (an updatable BLAS, or a software
        // BVH refit on the GPU)
        bool dynamic = false;
        // each part's level-0 meshlet bounding spheres (part space, w the radius) in part order, kept on the CPU
        // (parts_lock_t::spheres)
        std::span<const vec4> spheres;
        // the same meshlets' normal cones (gpu::Meshlet::cone)
        std::span<const u32> cones;
        // software rays, static parts: each part's BVH (none: rays miss it)
        std::span<const bvh::part_ref_t> bvhs;
        // software rays, dynamic parts: part i starts from slot source + i's BVH (a deformed copy's mesh)
        u32 source = NO_SLOT;
    };
    // any thread: a contiguous slot range, the records reach the GPU with the next frame
    TAU_ENGINE_API u32 add_parts(const parts_desc_t& desc);
    // freed after the frames in flight
    TAU_ENGINE_API void remove_parts(u32 first, u32 count);

    // dynamic slots whose vertices this frame's skin pass rewrites: their ray structures are refit after it
    TAU_ENGINE_API void refit_parts(u32 first, u32 count);
    // refits recorded by this frame's build: the TLAS must update
    TAU_ENGINE_API u32 refits_this_frame();

    // mesh buffers, for the memory report
    TAU_ENGINE_API void track_mesh(i64 bytes, i32 meshes);

    // in the world graph, after the skin pass: the part table, then the ray structure work (BLAS builds, refits and
    // compactions; software BVH copies and refits)
    void build(graph::graph_t& g);
    // after the world graph executed: work whose pass did not run is undone and queued again
    void commit(const graph::graph_t& world);
    // the part table into the view graph
    void import(graph::graph_t& view);
    // this frame's ray structure work, invalid without any: the TLAS build waits for it
    graph::pass_h trace_pass();
    // this frame's table (MeshPart per slot)
    TAU_ENGINE_API graph::buffer_h parts(const graph::graph_t& g);
    TAU_ENGINE_API VkDeviceAddress parts_address();

    // parts whose ray structure is not ready yet (a BLAS built but not compacted is)
    TAU_ENGINE_API u32 trace_queued();
    // the part slots whose ray structure came, moved or went since `cursor` into `out`, returns the new cursor;
    // complete false: the log no longer reaches back that far
    u64 trace_changed_since(u64 cursor, std::vector<u32>& out, bool& complete);
    // what culling needs of a part, as added; zero meshlets: nothing to draw
    struct part_cull_t
    {
        vec3 aabb_min;
        vec3 aabb_max;
        u32 meshlets = 0;
        u32 level0_meshlets = 0;
    };
    // the parts under the module's lock (lock_parts(), any thread); taken after an instance table's lock, before the
    // material rows'
    struct TAU_ENGINE_API parts_lock_t
    {
        std::unique_lock<std::mutex> lock;

        // what a TLAS row names: the part's BLAS as this frame's work leaves it, or its software BVH's blob; 0: none
        VkDeviceAddress trace_root(u32 part_slot) const;
        // nothing pending: its ray structure is ready, or it has none to wait for
        bool traceable(u32 part_slot) const;
        part_cull_t cull(u32 part_slot) const;
        // the level-0 meshlet spheres as add_parts got them (empty: none), valid while locked
        std::span<const vec4> spheres(u32 part_slot) const;
        std::span<const u32> cones(u32 part_slot) const;
    };
    TAU_ENGINE_API parts_lock_t lock_parts();

    struct stats_t
    {
        u32 meshes = 0;
        u64 mesh_bytes = 0;
        u32 parts = 0;
        u32 part_capacity = 0;
        u64 table_bytes = 0;
        u32 table_growths = 0;
        // ray-query devices: one per part with triangles
        u32 blas_queued = 0;
        u32 blas_built = 0;
        u32 blas_compacted = 0;
        u64 blas_built_bytes = 0;
        u64 blas_compacted_bytes = 0;
        // software rays: the meshes' BVHs, the deformed copies' own
        u32 bvh_parts = 0;
        u64 bvh_bytes = 0;
        u32 bvh_deformed = 0;
        u64 bvh_deformed_bytes = 0;
    };
    stats_t stats();
    // stats provider
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::geometry
