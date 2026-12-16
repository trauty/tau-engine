#pragma once

#include "tau/defines.h"
#include "tau/render/bvh.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

#include <span>
#include <vector>

namespace tau::renderer::stats { struct sink_t; } // namespace tau::renderer::stats

// a render scene's top level structure over its instance table's TLAS column (slot order, dead slots inactive): the
// hardware TLAS, or on devices without ray queries a software top level (bvh.h) over the same rows
namespace tau::renderer::tlas
{
    enum class update_e : u8
    {
        SKIP,
        REFIT,
        REBUILD,
    };

    struct tlas_t
    {
        VkAccelerationStructureKHR as = VK_NULL_HANDLE;
        VkBuffer buffer = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceAddress address = 0;
        VkBuffer scratch = VK_NULL_HANDLE;
        VmaAllocation scratch_allocation = VK_NULL_HANDLE;
        VkDeviceAddress scratch_address = 0;
        // instances the structure is sized for, and those of its last build
        u32 capacity = 0;
        u32 count = 0;
        u32 refits_since_build = 0;
        bool built = false;

        // set by the scene between builds
        bool structure_changed = true;
        bool moved = false;

        // this frame's work, read by the pass; skipped when the BLAS pass before it did not run
        update_e update = update_e::SKIP;
        VkDeviceAddress instances = 0;
        graph::pass_h blas_pass;
        graph::pass_h pass;
        // before this frame's build: a build that did not run leaves it so
        bool was_built = false;

        u64 rebuilds = 0;
        u64 refits = 0;

        // software rays: the blob, built on the CPU and copied from the frame's upload into a buffer of its own; the
        // tree between refits
        struct software_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            VkDeviceSize capacity = 0;
            bvh::top_t top;
            std::vector<bvh::instance_t> instances;
            std::vector<u8> blob;
            frame_upload_t upload;
            f64 build_ms = 0.0;
        } software;
    };

    // after the instance table's build: rebuild, refit or nothing; `count` instances at `instances`. blas_pass: this
    // frame's BLAS work, if any
    void build(tlas_t& t, graph::graph_t& g, VkDeviceAddress instances, u32 count, graph::pass_h blas_pass);
    // software rays: the same, from the rows' CPU mirror and each slot's world box
    void build_software(tlas_t& t, graph::graph_t& g, std::span<const VkAccelerationStructureInstanceKHR> rows,
                        std::span<const bvh::box_t> boxes);
    // after the world graph executed: a build that did not run is redone next frame
    void commit(tlas_t& t, const graph::graph_t& world);
    void destroy(tlas_t& t);
    // stats provider: the last software top level built
    void write_stats(u32 view_hash, stats::sink_t& out);
} // namespace tau::renderer::tlas
