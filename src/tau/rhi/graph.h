#pragma once

#include "tau/defines.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/vulkan.h"

#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

// render graph: resources and passes as data, compiled per frame
// passes run in declaration order; the compile step culls unused ones, derives barriers and layouts, aliases transients
namespace tau::renderer::graph
{
    constexpr u32 NONE = 0xffffffff;

    struct image_h
    {
        u32 index = NONE;
        bool valid() const { return index != NONE; }
        bool operator==(const image_h&) const = default;
    };

    struct buffer_h
    {
        u32 index = NONE;
        bool valid() const { return index != NONE; }
        bool operator==(const buffer_h&) const = default;
    };

    struct pass_h
    {
        u32 index = NONE;
        bool valid() const { return index != NONE; }
    };

    struct image_desc_t
    {
        VkFormat format = VK_FORMAT_UNDEFINED;
        // fixed size, or relative to a named extent (set_extent) when extent_hash != 0
        u32 width = 0;
        u32 height = 0;
        u32 extent_hash = 0;
        f32 scale = 1.0f;
        u32 depth = 1;
        u32 mips = 1;
        u32 layers = 1;
        // 6 layers sampled as a cube; storage per level as 2D arrays
        bool cube = false;
        VkClearValue clear = {};
        // a transient image adds its accesses' usage; a persistent one's whole usage, every frame (a use beyond it
        // fails compile: a new usage would recreate it empty)
        VkImageUsageFlags usage = 0;
        // the sampled id reads the image through its format's alias view, storage and attachments see the stored
        // format: an 8-bit UNORM format written as sRGB-encoded bytes (sRGB view), R32_UINT written as packed RGB9E5
        // (E5B9G9R9 view, filterable)
        bool sampled_alias = false;
        // an 8-bit sRGB format: PASS_ALIAS_VIEWS passes attach its UNORM view, everything else sees the sRGB one
        bool attach_alias = false;
    };

    struct buffer_desc_t
    { VkDeviceSize size = 0; };

    enum class access_e : u8
    {
        COLOR_WRITE,
        // blending onto what is there
        COLOR_READ_WRITE,
        DEPTH_WRITE,
        DEPTH_READ,
        SAMPLED,
        STORAGE_READ,
        STORAGE_WRITE,
        STORAGE_READ_WRITE,
        TRANSFER_SRC,
        TRANSFER_DST,
        // buffers only
        UNIFORM,
        INDIRECT,
        INDEX,
        CONDITIONAL,
    };

    enum class load_e : u8
    {
        LOAD,
        CLEAR,
        DONT_CARE,
    };

    enum pass_flags_e : u8
    {
        PASS_NONE = 0,
        // never culled (readbacks, captures)
        PASS_SIDE_EFFECT = 1 << 0,
        // its attachments through their images' alias views (import_image's, attach_alias): the output's UNORM view,
        // the UI blending in sRGB space
        PASS_ALIAS_VIEWS = 1 << 1,
    };

    struct graph_t;

    enum class scope_e : u8
    {
        // a feature's passes and persistent resources: a GPU timer row, the memory category of what it keeps
        FEATURE,
        // features grouped (a view, the frame's world-wide work): a GPU timer row only
        GROUP,
    };

    // the passes and persistent resources declared until it ends belong to it; scopes nest, a tree per graph (the GPU
    // timers' rows). A persistent resource's memory category is its outermost feature scope, "Other" outside every
    // one. The name is read until the graph executed
    class scope_t
    {
      public:
        TAU_ENGINE_API scope_t(graph_t& g, const char* name, scope_e kind = scope_e::FEATURE);
        TAU_ENGINE_API ~scope_t();
        scope_t(const scope_t&) = delete;
        scope_t& operator=(const scope_t&) = delete;

      private:
        graph_t& graph;
        u16 prev;
    };

    struct record_ctx_t
    {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        const graph_t* graph = nullptr;
        // attachment size for raster passes
        VkRect2D area = {};
        // set by the callback (or pipelines::bind) when the pass's work was not recorded: graph::failed
        mutable bool failed = false;
    };

    using record_fn_t = void (*)(const record_ctx_t& ctx, const void* data);

    // per graph instance across frames: heaps, cached images, persistent resources
    struct graph_cache_t;

    struct graph_t
    {
        graph_cache_t* cache = nullptr;
        u32 frame_slot = 0;
        // its transient heaps in the cache, found by the graph's address at begin
        u32 heaps = NONE;

        struct extent_t
        {
            u32 hash;
            VkExtent2D extent;
        };

        static constexpr u16 NO_SCOPE = 0xffff;
        struct scope_node_t
        {
            const char* name = nullptr;
            u16 parent = NO_SCOPE;
            scope_e kind = scope_e::FEATURE;
        };

        struct image_t
        {
            const char* name = nullptr;
            image_desc_t desc;
            u32 kind = 0;
            u16 scope = NO_SCOPE;
            u32 persistent_hash = 0;
            // persistent: the cache holds no matching image, its contents start empty this frame
            bool restarted = false;
            // a failed pass wrote it this frame
            bool failed = false;
            VkImage image = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            // another format's view for PASS_ALIAS_VIEWS passes (imported, attach_alias)
            VkImageView alias_view = VK_NULL_HANDLE;
            u32 sampled_id = BINDLESS_NONE;
            // mip 0's storage slot; with several levels every level's at first_mip_storage in mip_storage_ids
            u32 storage_id = BINDLESS_NONE;
            u32 first_mip_storage = NONE;
            VkImageLayout initial_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkImageUsageFlags usage = 0;
            VkImageAspectFlags aspect = 0;
            u32 first = NONE, last = NONE;
            // the earlier occupants of its memory this frame, in alias_prevs
            u32 first_alias_prev = 0, alias_prev_count = 0;
            VkDeviceSize offset = 0;
        };

        struct buffer_t
        {
            const char* name = nullptr;
            buffer_desc_t desc;
            u32 kind = 0;
            u16 scope = NO_SCOPE;
            u32 persistent_hash = 0;
            bool restarted = false;
            bool failed = false;
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            VkBufferUsageFlags usage = 0;
            u32 first = NONE, last = NONE;
            // the earlier occupants of its memory this frame, in alias_prevs
            u32 first_alias_prev = 0, alias_prev_count = 0;
            VkDeviceSize offset = 0;
        };

        struct use_t
        {
            u32 pass;
            u32 resource;
            bool is_image;
            access_e access;
            load_e load;
            VkPipelineStageFlags2 stages;
        };

        struct pass_t
        {
            const char* name = nullptr;
            u8 flags = PASS_NONE;
            u16 scope = NO_SCOPE;
            record_fn_t record = nullptr;
            u32 data_offset = NONE;
            VkRect2D area = {};
            bool needed = false;
            bool failed = false;
            u32 first_barrier = 0, barrier_count = 0;
            u32 first_image_barrier = 0, image_barrier_count = 0;
        };

        std::vector<extent_t> extents;
        // this frame's scopes, parents first; the open one
        std::vector<scope_node_t> scopes;
        u16 scope = NO_SCOPE;
        // the GPU timers' scope per scopes entry, while they record
        std::vector<u32> timer_scopes;
        std::vector<image_t> images;
        std::vector<buffer_t> buffers;
        std::vector<pass_t> passes;
        std::vector<use_t> uses;
        std::vector<u8> data;
        std::vector<u32> mip_storage_ids;
        // indices into images or buffers, by the resource kind that points here
        std::vector<u32> alias_prevs;

        std::vector<VkMemoryBarrier2> memory_barriers;
        std::vector<VkImageMemoryBarrier2> image_barriers;
        std::vector<VkImageMemoryBarrier2> final_barriers;
        // persistent resources this compile created: retired again when it fails, so they still start empty
        std::vector<u32> created;
        // the failures logged since this graph last compiled
        std::vector<u32> logged_failures;

        bool compiled = false;
        bool failed = false;
        bool executed = false;
    };

    TAU_ENGINE_API graph_cache_t* create_cache();
    TAU_ENGINE_API void destroy_cache(graph_cache_t* cache);
    // Tracy GPU zone per pass (TracyVkCtx), null without profiling
    TAU_ENGINE_API void set_profiler(graph_cache_t* cache, void* tracy_vk_ctx);

    // once a frame, before its graphs' begin: ages and frees unused persistent resources, resets the stats
    TAU_ENGINE_API void begin_frame(graph_cache_t* cache);
    // after a change of what frames need (a settings switch): each slot's transient heaps fit its next frame (and grow
    // again as at a start), persistent resources no frame used for unused_frames are retired now
    TAU_ENGINE_API void trim(graph_cache_t* cache, u64 unused_frames);
    // frame_slot: the frame in flight, transients of one slot alias only among themselves. The frame's graphs each
    // have their own transient heaps; persistent resources and imported buffers are shared, their access state handed
    // from graph to graph in compile order
    TAU_ENGINE_API void begin(graph_t& g, graph_cache_t* cache, u32 frame_slot);

    TAU_ENGINE_API void set_extent(graph_t& g, u32 hash, VkExtent2D extent);

    TAU_ENGINE_API image_h create_image(graph_t& g, const char* name, const image_desc_t& desc);
    // kept across frames by name and key, contents and layout survive; a changed desc or more usage starts it over.
    // key: tells apart the images of one name (a slot, a view), 0 for none. Declared again in the frame: the same
    // handle (another desc fails compile). A fixed size (no extent_hash)
    TAU_ENGINE_API image_h persistent_image(graph_t& g, const char* name, const image_desc_t& desc, u32 key = 0);
    // final_layout UNDEFINED: left as the last pass used it; set: reached even when no pass uses the image;
    // alias_view: the view PASS_ALIAS_VIEWS passes attach
    TAU_ENGINE_API image_h import_image(graph_t& g, const char* name, VkImage image, VkImageView view,
                                        const image_desc_t& desc, VkImageLayout layout, VkImageLayout final_layout,
                                        u32 sampled_id = BINDLESS_NONE, VkImageView alias_view = VK_NULL_HANDLE);

    TAU_ENGINE_API buffer_h create_buffer(graph_t& g, const char* name, const buffer_desc_t& desc);
    // key as persistent_image's; created with every buffer usage, so only a changed size starts it over
    TAU_ENGINE_API buffer_h persistent_buffer(graph_t& g, const char* name, const buffer_desc_t& desc, u32 key = 0);
    // a persistent image or buffer starts empty this frame (first declaration, freed, changed desc); known at
    // declaration
    TAU_ENGINE_API bool restarted(const graph_t& g, image_h h);
    TAU_ENGINE_API bool restarted(const graph_t& g, buffer_h h);
    // the cache holds this persistent image or buffer from an earlier frame (unused ones are freed after a while:
    // false means a declaration starts empty); key as persistent_image's
    TAU_ENGINE_API bool persistent_alive(const graph_t& g, const char* name, u32 key = 0);
    // not freed as unused although no pass declares it this frame (contents kept for a later one)
    TAU_ENGINE_API void keep_persistent(graph_t& g, const char* name, u32 key = 0);
    // freed now (retired after the frames in flight), not after the unused frames; a later declaration starts empty.
    // Not in a frame that declares it; key as persistent_image's
    TAU_ENGINE_API void release_persistent(graph_t& g, const char* name, u32 key = 0);
    // its access state carries over from the graphs that used it before (this frame's and earlier ones): only graphs
    // write it
    TAU_ENGINE_API buffer_h import_buffer(graph_t& g, const char* name, VkBuffer buffer, VkDeviceSize size,
                                          VkDeviceAddress address = 0);

    TAU_ENGINE_API pass_h add_pass(graph_t& g, const char* name, record_fn_t record, const void* data = nullptr,
                                   u32 data_size = 0, u8 flags = PASS_NONE);

    // data copied into the graph, alive until the next begin()
    template <typename T>
    pass_h add_pass(graph_t& g, const char* name, record_fn_t record, const T& data, u8 flags = PASS_NONE)
    {
        static_assert(std::is_trivially_copyable_v<T>, "pass data is copied bytewise");
        return add_pass(g, name, record, &data, static_cast<u32>(sizeof(T)), flags);
    }

    namespace detail
    {
        // T, the list's length, the list
        template <typename T, typename E>
        constexpr size_t list_count_offset()
        { return (sizeof(T) + alignof(u64) - 1) & ~(alignof(u64) - 1); }

        template <typename T, typename E>
        constexpr size_t list_offset()
        {
            static_assert(alignof(E) <= 16, "pass data is 16-byte aligned");
            return (list_count_offset<T, E>() + sizeof(u64) + alignof(E) - 1) & ~(alignof(E) - 1);
        }
    } // namespace detail

    // the data with a list after it, both copied: the record callback reads the list back with pass_list<T, E>
    template <typename T, typename E>
    pass_h add_pass(graph_t& g, const char* name, record_fn_t record, const T& data, std::span<const E> list,
                    u8 flags = PASS_NONE)
    {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_copyable_v<E>,
                      "pass data is copied bytewise");
        thread_local std::vector<u8> bytes;
        const size_t at = detail::list_offset<T, E>();
        bytes.assign(at + list.size_bytes(), 0);
        std::memcpy(bytes.data(), &data, sizeof(T));
        const u64 count = list.size();
        std::memcpy(bytes.data() + detail::list_count_offset<T, E>(), &count, sizeof(count));
        if (!list.empty()) { std::memcpy(bytes.data() + at, list.data(), list.size_bytes()); }
        return add_pass(g, name, record, bytes.data(), static_cast<u32>(bytes.size()), flags);
    }

    template <typename T, typename E>
    std::span<const E> pass_list(const void* data)
    {
        const u8* bytes = static_cast<const u8*>(data);
        u64 count = 0;
        std::memcpy(&count, bytes + detail::list_count_offset<T, E>(), sizeof(count));
        return {reinterpret_cast<const E*>(bytes + detail::list_offset<T, E>()), static_cast<size_t>(count)};
    }

    // stages 0: derived from the access (and the pass kind)
    TAU_ENGINE_API void use(graph_t& g, pass_h pass, image_h image, access_e access, load_e load = load_e::LOAD,
                            VkPipelineStageFlags2 stages = 0);
    TAU_ENGINE_API void use(graph_t& g, pass_h pass, buffer_h buffer, access_e access,
                            VkPipelineStageFlags2 stages = 0);
    // default: the size of the first attachment
    TAU_ENGINE_API void set_area(graph_t& g, pass_h pass, VkRect2D area);

    // false: a declaration error, logged; nothing runs
    TAU_ENGINE_API bool compile(graph_t& g);
    TAU_ENGINE_API void execute(graph_t& g, VkCommandBuffer cmd);
    // after execute: the pass's work did not happen (the graph did not compile, its callback reported a failure, or it
    // was skipped: it reads a transient a failed pass wrote); a culled pass did not fail, nothing needed it
    TAU_ENGINE_API bool failed(const graph_t& g, pass_h pass);
    // after execute: a pass that writes it failed, its contents are not this frame's
    TAU_ENGINE_API bool failed(const graph_t& g, image_h h);
    TAU_ENGINE_API bool failed(const graph_t& g, buffer_h h);
    // a module's passes: pass_count before its first and after its last, failed when one of them did
    TAU_ENGINE_API u32 pass_count(const graph_t& g);
    TAU_ENGINE_API bool failed(const graph_t& g, u32 first_pass, u32 end_pass);

    TAU_ENGINE_API VkImage image(const graph_t& g, image_h h);
    TAU_ENGINE_API VkImageView view(const graph_t& g, image_h h);
    TAU_ENGINE_API VkExtent2D extent(const graph_t& g, image_h h);
    TAU_ENGINE_API VkFormat format(const graph_t& g, image_h h);
    // bindless ids; BINDLESS_NONE for an invalid handle
    TAU_ENGINE_API u32 sampled_id(const graph_t& g, image_h h);
    TAU_ENGINE_API u32 storage_id(const graph_t& g, image_h h);
    // one level of a storage image (several levels: a storage view each)
    TAU_ENGINE_API u32 storage_id(const graph_t& g, image_h h, u32 mip);
    TAU_ENGINE_API VkBuffer buffer(const graph_t& g, buffer_h h);
    TAU_ENGINE_API VkDeviceAddress address(const graph_t& g, buffer_h h);
    // the first `lists` lists of a buffer empty (tau_lists.slang), in a pass of its own (TRANSFER_DST)
    TAU_ENGINE_API void clear_lists(const record_ctx_t& ctx, buffer_h h, u32 lists);
    // after compile: imported, or a needed pass uses it, so it exists this frame. The id or address of one that does
    // not is invalid (Debug builds log a lookup once): a publisher checks before handing it to shaders
    TAU_ENGINE_API bool realized(const graph_t& g, image_h h);
    TAU_ENGINE_API bool realized(const graph_t& g, buffer_h h);

    // inside a pass, between its own dispatches: one memory barrier; the graph's barriers cover only pass boundaries
    TAU_ENGINE_API void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);
    // compute storage writes before compute storage reads
    TAU_ENGINE_API void compute_barrier(VkCommandBuffer cmd);

    struct stats_t
    {
        u32 passes = 0;
        u32 culled = 0;
        u32 barriers = 0;
        u32 transient_images = 0;
        // bytes the transients would take unaliased, and the heaps they took (the frame's graphs together, this frame
        // slot's: the other slots hold as much again)
        VkDeviceSize transient_bytes = 0;
        VkDeviceSize heap_bytes = 0;
        u32 images_created = 0;
    };
    stats_t stats(const graph_t& g);
} // namespace tau::renderer::graph
