#pragma once

#include "tau/defines.h"
#include "tau/rhi/vulkan.h"

#include <string>
#include <vector>

struct SDL_Window;

namespace tau::renderer::device
{
    struct device_config_t
    {
        std::string app_name = "tau";
        // + sync validation
        bool validation = false;
        // no surface / swapchain
        bool headless = false;
        // pipelines capture their compiler statistics (VK_KHR_pipeline_executable_properties)
        bool shader_stats = false;
        // off: the fallback on any GPU
        bool ray_query = true;
        bool mesh_shader = true;
        std::vector<const char*> instance_exts;
    };

    struct device_caps_t
    {
        // asked for and supported: pipelines are created with CAPTURE_STATISTICS
        bool shader_stats = false;
        bool headless = false;
        bool validation = false;
        // object names, command labels
        bool debug_utils = false;
        // VK_EXT_memory_budget: the driver's per-process budget in memory_totals()
        bool memory_budget = false;
        // VK_KHR_swapchain_mutable_format: swapchain images also viewed as UNORM (the UI blends in sRGB space)
        bool swapchain_mutable_format = false;
        // hardware rays (BLAS / TLAS), else software rays
        bool ray_query = false;
        // the mesh raster path, else the vertex path
        bool mesh_shader = false;
        // vkCmdDrawMeshTasksEXT's x; 0 without mesh shaders
        u32 max_mesh_groups = 0;

        // either fallback
        bool compat() const { return !ray_query || !mesh_shader; }
    };

    // window null when headless
    bool create(const device_config_t& config, SDL_Window* window);
    void destroy();

    TAU_ENGINE_API u32 validation_errors();

    // a SPIR-V capability the device was created without: what it lacks; nullptr: supported (or not feature-gated)
    TAU_ENGINE_API const char* unsupported_capability(u32 capability);
    // a buffer acceleration structure builds read; 0 without ray queries
    TAU_ENGINE_API VkBufferUsageFlags as_input_usage();

    // what an allocation counts as: its category (a budget row: Textures, GI, Graph transients) and a group inside it
    // (a resource's name, not one object's: VMA keeps it as the allocation's name)
    struct memory_tag_t
    {
        const char* category = "";
        const char* group = "";
    };

    // the categories of allocations made outside the render graph (a graph resource's is its feature scope)
    namespace memory_category
    {
        inline constexpr const char* TEXTURES = "Textures";
        inline constexpr const char* MESHES = "Meshes";
        inline constexpr const char* MATERIALS = "Materials";
        inline constexpr const char* RAY_TRACING = "Ray tracing";
        inline constexpr const char* SCENE_TABLES = "Scene tables";
        inline constexpr const char* SKINNING = "Skinning";
        inline constexpr const char* PARTICLES = "Particles";
        // lookup tables and noise the engine ships
        inline constexpr const char* ENGINE_TABLES = "Engine tables";
        inline constexpr const char* UPLOAD = "Upload";
        inline constexpr const char* READBACK = "Readback";
        inline constexpr const char* GRAPH_TRANSIENTS = "Graph transients";
        inline constexpr const char* OVERLAYS = "Overlays";
    } // namespace memory_category

    // VMA's create / destroy, counted by tag: every allocation goes through these, so memory_rows() and the totals
    // are exact at any time (a check against VMA's statistics logs one that did not). Any thread
    TAU_ENGINE_API VkResult create_buffer(const VkBufferCreateInfo& info, const VmaAllocationCreateInfo& alloc,
                                          const memory_tag_t& tag, VkBuffer& buffer, VmaAllocation& allocation,
                                          VmaAllocationInfo* out = nullptr);
    TAU_ENGINE_API VkResult create_image(const VkImageCreateInfo& info, const VmaAllocationCreateInfo& alloc,
                                         const memory_tag_t& tag, VkImage& image, VmaAllocation& allocation,
                                         VmaAllocationInfo* out = nullptr);
    // raw memory (the graph's transient heaps)
    TAU_ENGINE_API VkResult allocate_memory(const VkMemoryRequirements& requirements,
                                            const VmaAllocationCreateInfo& alloc, const memory_tag_t& tag,
                                            VmaAllocation& allocation);
    // a null allocation: the object alone
    TAU_ENGINE_API void destroy_buffer(VkBuffer buffer, VmaAllocation allocation);
    TAU_ENGINE_API void destroy_image(VkImage image, VmaAllocation allocation);
    TAU_ENGINE_API void free_memory(VmaAllocation allocation);

    struct memory_row_t
    {
        // valid for the process
        const char* category = "";
        const char* group = "";
        // buffer, image or memory (raw, a graph heap)
        const char* kind = "memory";
        // in a DEVICE_LOCAL memory type (VRAM, a mapped BAR buffer too); else system memory (staging, readback)
        bool device_local = true;
        u32 count = 0;
        u64 bytes = 0;
    };
    // live allocations by category, group, kind and heap, largest first (ties by name); out's capacity is reused
    TAU_ENGINE_API void memory_rows(std::vector<memory_row_t>& out);

    struct memory_totals_t
    {
        // the live allocations' sizes (memory_rows summed), and those in device-local memory types (what the level's
        // target counts)
        u64 bytes = 0;
        u32 count = 0;
        u64 device_local_bytes = 0;
        // VMA's memory blocks: the allocations and the free space between them, what the process holds; and the
        // device-local heaps' blocks
        u64 held = 0;
        u64 device_local_held = 0;
        // the device-local heaps: this process's use and what the system lets it use; the driver's numbers with
        // VK_EXT_memory_budget, else VMA's estimate (held, 80 % of the heaps)
        u64 device_usage = 0;
        u64 device_budget = 0;
        bool driver_budget = false;
    };
    TAU_ENGINE_API memory_totals_t memory_totals();
    // bytes in live allocations, every heap
    TAU_ENGINE_API u64 memory_usage();
    // the counters against VMA's statistics, logged once when they differ (an allocation not made through the calls
    // above); once a frame at most
    void check_memory_counters();

    // no-ops without VK_EXT_debug_utils
    TAU_ENGINE_API void set_name(VkObjectType type, u64 handle, const char* name);
    TAU_ENGINE_API void begin_label(VkCommandBuffer cmd, const char* name);
    TAU_ENGINE_API void end_label(VkCommandBuffer cmd);

    template <typename T>
    void name(T handle, VkObjectType type, const char* n)
    { set_name(type, (u64)handle, n); }
} // namespace tau::renderer::device
