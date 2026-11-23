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

        // this frame's work, read by the pass
        update_e update = update_e::SKIP;
        VkDeviceAddress instances = 0;

        u64_t rebuilds = 0;
        u64_t refits = 0;
    };

    // after the instance table's build: rebuild, refit or nothing; `count` instances at `instances`
    void build(tlas_t& t, graph::graph_t& g, VkDeviceAddress instances, u32_t count);
    void destroy(tlas_t& t);
} // namespace tau::renderer::tlas
