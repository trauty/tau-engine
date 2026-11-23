#pragma once

#include "tau/defines.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/graph.h"

#include <mutex>
#include <span>
#include <vector>

// the mesh part table: records with their mesh buffer's addresses, owned by the frame (graphics queue);
// mesh buffers themselves never move, see mesh.cpp
namespace tau::renderer::geometry
{
    constexpr u32_t NO_SLOT = ~0u;

    // after the frame layer's init
    void init();
    void shutdown();

    // any thread: a contiguous slot range, the records reach the GPU with the next frame
    TAU_ENGINE_API u32_t add_parts(std::span<const gpu::MeshPart> parts);
    // freed after the frames in flight
    TAU_ENGINE_API void remove_parts(u32_t first, u32_t count);

    // mesh buffers, for the memory report
    TAU_ENGINE_API void track_mesh(i64 bytes, i32 meshes);

    // first in the frame: the part table, then the BLAS work
    void build(graph::graph_t& g);
    // this frame's table (MeshPart per slot)
    TAU_ENGINE_API graph::buffer_h parts(const graph::graph_t& g);
    TAU_ENGINE_API VkDeviceAddress parts_address();

    // parts whose BLAS is not built yet (built but not compacted is usable)
    TAU_ENGINE_API u32_t blas_queued();
    // the part slots whose BLAS was built, compacted or destroyed since `cursor` into `out`, returns the new cursor;
    // complete false: the log no longer reaches back that far
    u64_t blas_changed_since(u64_t cursor, std::vector<u32_t>& out, bool& complete);
    // blas_address_locked() while the lock is held: a part's BLAS as this frame's work leaves it, 0: none
    std::unique_lock<std::mutex> lock_blas();
    VkDeviceAddress blas_address_locked(u32_t part_slot);

    struct stats_t
    {
        u32_t meshes = 0;
        u64_t mesh_bytes = 0;
        u32_t parts = 0;
        u32_t part_capacity = 0;
        u64_t table_bytes = 0;
        u32_t table_growths = 0;
        // ray-query devices: one per part with triangles
        u32_t blas_queued = 0;
        u32_t blas_built = 0;
        u32_t blas_compacted = 0;
        u64_t blas_built_bytes = 0;
        u64_t blas_compacted_bytes = 0;
    };
    TAU_ENGINE_API stats_t stats();
    TAU_ENGINE_API void log_stats();
} // namespace tau::renderer::geometry
