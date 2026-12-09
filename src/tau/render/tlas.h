#pragma once

#include "tau/defines.h"
#include "tau/rhi/graph.h"
#include "tau/rhi/vulkan.h"

// a render scene's top level structure over its instance table's TLAS column (slot order, dead slots inactive)
namespace tau::renderer::tlas
{
    enum class update_e : u8_t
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
        u32_t capacity = 0;
        u32_t count = 0;
        u32_t refits_since_build = 0;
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

        u64_t rebuilds = 0;
        u64_t refits = 0;
    };

    // after the instance table's build: rebuild, refit or nothing; `count` instances at `instances`. blas_pass: this
    // frame's BLAS work, if any
    void build(tlas_t& t, graph::graph_t& g, VkDeviceAddress instances, u32_t count, graph::pass_h blas_pass);
    // after the world graph executed: a build that did not run is redone next frame
    void commit(tlas_t& t, const graph::graph_t& world);
    void destroy(tlas_t& t);
} // namespace tau::renderer::tlas
