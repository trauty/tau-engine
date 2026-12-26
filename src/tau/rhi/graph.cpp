#include "graph.h"

#include "tau/hash.h"
#include "tau/log.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/gpu_timers.h"
#include "tau/rhi/renderer_constants.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

#ifdef TAU_ENABLE_PROFILING
    #include <tracy/TracyVulkan.hpp>
#endif

namespace tau::renderer::graph
{
    namespace
    {
        enum kind_e : u32
        {
            TRANSIENT,
            PERSISTENT,
            IMPORTED,
        };

        constexpr u32 UNUSED_FRAMES_BEFORE_FREE = 8;
        // persistent images and buffers no frame used for this long are freed (a view's history is forgotten as late)
        constexpr u64 PERSISTENT_UNUSED_FRAMES = 600;

        struct sync_t
        {
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkPipelineStageFlags2 write_stages = 0;
            VkAccessFlags2 write_access = 0;
            // reads since the last write or layout change
            VkPipelineStageFlags2 read_stages = 0;
            // reads already ordered after the last write and layout change
            VkPipelineStageFlags2 synced_reads = 0;
            // a read's layout change since the last write: done before these stages, a later reader chains through them
            VkPipelineStageFlags2 layout_stages = 0;
        };

        // a storage view per level of a multi-level storage image: a storage view covers one level
        struct mip_views_t
        {
            // the alias views among them
            std::vector<VkImageView> views;
            // image_desc_t.attach_alias's
            VkImageView attached = VK_NULL_HANDLE;
            std::vector<bindless_h> storage;
        };

        struct cached_image_t
        {
            VkImageCreateInfo info = {};
            VkDeviceSize offset = 0;
            VkImage image = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            bindless_h sampled;
            bindless_h storage;
            mip_views_t mips;
            u32 unused_frames = 0;
            bool taken = false;
        };

        struct cached_buffer_t
        {
            VkDeviceSize size = 0;
            VkBufferUsageFlags usage = 0;
            VkDeviceSize offset = 0;
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            u32 unused_frames = 0;
            bool taken = false;
        };

        struct heap_t
        {
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceSize size = 0;
            u32 type_bits = 0;
            u32 generation = 0;
        };

        struct slot_t
        {
            heap_t image_heap;
            heap_t buffer_heap;
            // trim: heaps larger than the next frame's peak are allocated again at its size
            bool refit = false;
            std::vector<cached_image_t> images;
            std::vector<cached_buffer_t> buffers;
        };

        struct persistent_image_t
        {
            u32 hash = 0;
            VkImageCreateInfo info = {};
            VkImage image = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            bindless_h sampled;
            bindless_h storage;
            mip_views_t mips;
            sync_t sync;
            u64 last_used = 0;
        };

        struct persistent_buffer_t
        {
            u32 hash = 0;
            VkDeviceSize size = 0;
            VkBuffer buffer = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkDeviceAddress address = 0;
            sync_t sync;
            u64 last_used = 0;
        };

        // an imported buffer's access state as the last graph that used it left it
        struct imported_buffer_t
        {
            VkBuffer buffer = VK_NULL_HANDLE;
            sync_t sync;
            u64 last_used = 0;
        };

        // one graph's transient heaps
        struct transients_t
        {
            const graph_t* owner = nullptr;
            slot_t slots[MAX_FRAMES_IN_FLIGHT];
        };

        struct access_info_t
        {
            VkPipelineStageFlags2 stages;
            VkAccessFlags2 access;
            VkImageLayout layout;
            VkImageUsageFlags image_usage;
            VkBufferUsageFlags buffer_usage;
            bool write;
            bool read;
            bool attachment;
        };

        u32 hash_name(const char* name) { return hash_string(name ? std::string_view(name) : std::string_view{}); }

        // the name's hash, an explicit key mixed in: two names never share an entry
        u32 persistent_key(const char* name, u32 key)
        {
            const u32 h = hash_name(name);
            return key == 0 ? h : h ^ (key + 0x9E3779B9u + (h << 6) + (h >> 2));
        }

        // every usage a buffer access adds: a new access never recreates a persistent buffer
        constexpr VkBufferUsageFlags PERSISTENT_BUFFER_USAGE =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        bool is_depth(VkFormat f)
        {
            return f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D24_UNORM_S8_UINT ||
                   f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT;
        }

        bool has_stencil(VkFormat f)
        {
            return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT ||
                   f == VK_FORMAT_D16_UNORM_S8_UINT;
        }

        VkImageAspectFlags aspect_of(VkFormat f)
        {
            if (!is_depth(f)) { return VK_IMAGE_ASPECT_COLOR_BIT; }
            return has_stencil(f) ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                  : VK_IMAGE_ASPECT_DEPTH_BIT;
        }

        // a depth image is sampled in the layout it is tested in (its descriptors', bindless::add_sampled): one pass
        // may do both
        VkImageLayout layout_in(VkFormat format, access_e access, VkImageLayout layout)
        {
            return access == access_e::SAMPLED && is_depth(format) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                                   : layout;
        }

        // shader stages default to the pass kind
        access_info_t info_of(access_e a, bool raster, VkPipelineStageFlags2 stages)
        {
            const VkPipelineStageFlags2 mesh = ctx.caps.mesh_shader ? VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT : 0;
            const VkPipelineStageFlags2 shader =
                raster ? (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | mesh | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT)
                       : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            const VkPipelineStageFlags2 tests =
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

            access_info_t i = {};
            switch (a)
            {
            case access_e::COLOR_WRITE:
                i = {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                     0,
                     true,
                     false,
                     true};
                break;
            case access_e::COLOR_READ_WRITE:
                i = {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                     0,
                     true,
                     true,
                     true};
                break;
            case access_e::DEPTH_WRITE:
                i = {tests,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                     0,
                     true,
                     false,
                     true};
                break;
            case access_e::DEPTH_READ:
                i = {tests,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                     0,
                     false,
                     true,
                     true};
                break;
            case access_e::SAMPLED:
                i = {shader,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_USAGE_SAMPLED_BIT,
                     0,
                     false,
                     true,
                     false};
                break;
            case access_e::STORAGE_READ:
                i = {shader,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_USAGE_STORAGE_BIT,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     false,
                     true,
                     false};
                break;
            case access_e::STORAGE_WRITE:
                i = {shader,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_USAGE_STORAGE_BIT,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     true,
                     false,
                     false};
                break;
            case access_e::STORAGE_READ_WRITE:
                i = {shader,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_USAGE_STORAGE_BIT,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     true,
                     true,
                     false};
                break;
            case access_e::TRANSFER_SRC:
                i = {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     false,
                     true,
                     false};
                break;
            case access_e::TRANSFER_DST:
                i = {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     true,
                     false,
                     false};
                break;
            case access_e::UNIFORM:
                i = {shader,
                     VK_ACCESS_2_UNIFORM_READ_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     0,
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     false,
                     true,
                     false};
                break;
            case access_e::INDIRECT:
                i = {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                     VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     0,
                     VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                     false,
                     true,
                     false};
                break;
            case access_e::CONDITIONAL:
                i = {VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
                     VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     0,
                     VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT,
                     false,
                     true,
                     false};
                break;
            case access_e::INDEX:
                i = {VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT,
                     VK_ACCESS_2_INDEX_READ_BIT,
                     VK_IMAGE_LAYOUT_UNDEFINED,
                     0,
                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     false,
                     true,
                     false};
                break;
            }
            if (stages != 0) { i.stages = stages; }
            return i;
        }

        // a transient's place in its heap
        struct place_t
        {
            u32 index;
            VkDeviceSize size;
            VkDeviceSize alignment;
            u32 first, last;
            VkDeviceSize offset;
        };

        // one compile's working arrays, kept for the next
        struct scratch_t
        {
            std::vector<graph_t::use_t> uses;
            // each pass's first use, one more at the end
            std::vector<u32> first_use;
            std::vector<u8> raster;
            std::vector<u8> wanted_images;
            std::vector<u8> wanted_buffers;
            std::vector<place_t> image_places;
            std::vector<place_t> buffer_places;
            std::vector<sync_t> image_sync;
            std::vector<sync_t> buffer_sync;
            std::vector<u8> image_written;
            std::vector<u8> buffer_written;
        };
    } // namespace

    // the graph cache owns everything that outlives a frame
    struct graph_cache_t
    {
        std::vector<transients_t> transients;
        std::vector<persistent_image_t> persistent_images;
        std::vector<persistent_buffer_t> persistent_buffers;
        // a recycled handle inherits a stale state: only extra barriers, a new buffer has no earlier access
        std::vector<imported_buffer_t> imported_buffers;
        // begin_frame() calls, for the persistent resources' age
        u64 frame = 0;
        stats_t stats;
        void* tracy_ctx = nullptr;
        scratch_t scratch;
    };

    namespace
    {
        VkImageView create_view(VkImage image, const VkImageCreateInfo& info, const char* name)
        {
            device::name(image, VK_OBJECT_TYPE_IMAGE, name);
            constexpr VkImageUsageFlags VIEW_USAGE = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            if ((info.usage & VIEW_USAGE) == 0) { return VK_NULL_HANDLE; }

            const VkImageViewCreateInfo view_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = image,
                .viewType = info.imageType == VK_IMAGE_TYPE_3D                        ? VK_IMAGE_VIEW_TYPE_3D
                            : (info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0 ? VK_IMAGE_VIEW_TYPE_CUBE
                            : info.arrayLayers > 1                                    ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                                      : VK_IMAGE_VIEW_TYPE_2D,
                .format = info.format,
                .subresourceRange = {aspect_of(info.format), 0, info.mipLevels, 0, info.arrayLayers},
            };
            VkImageView view = VK_NULL_HANDLE;
            VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &view));
            device::name(view, VK_OBJECT_TYPE_IMAGE_VIEW, name);
            return view;
        }

        // image_desc_t.sampled_alias's and attach_alias's view format
        VkFormat alias_of(VkFormat format)
        {
            switch (format)
            {
            case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB;
            case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB;
            case VK_FORMAT_R32_UINT: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
            case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
            case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
            case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
            default: return VK_FORMAT_UNDEFINED;
            }
        }

        // a mutable (sampled_alias, attach_alias) image's create info with its two formats listed
        struct format_list_t
        {
            VkFormat formats[2] = {};
            VkImageFormatListCreateInfo list = {VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
            VkImageCreateInfo info = {};

            explicit format_list_t(const VkImageCreateInfo& base) : info(base)
            {
                if ((base.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) == 0) { return; }
                formats[0] = base.format;
                formats[1] = alias_of(base.format);
                list.viewFormatCount = 2;
                list.pViewFormats = formats;
                info.pNext = &list;
            }
            format_list_t(const format_list_t&) = delete;
        };

        // the bindless slots of a new image: sampled over every level (through the alias view with sampled_alias:
        // extended usage), storage per level when it has several; attach_alias's view
        // false: a bindless table is full (the ids it got stay, freed with the image)
        bool add_bindless(VkImage image, VkImageView view, const VkImageCreateInfo& info, const char* name,
                          bindless_h& sampled, bindless_h& storage, mip_views_t& mips)
        {
            const bool sampled_alias = (info.flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) != 0;
            if ((info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0 && !sampled_alias)
            {
                const VkImageViewUsageCreateInfo usage = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                                          .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
                const VkImageViewCreateInfo view_info = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    .pNext = &usage,
                    .image = image,
                    .viewType = VK_IMAGE_VIEW_TYPE_2D,
                    .format = alias_of(info.format),
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                };
                VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &mips.attached));
                device::name(mips.attached, VK_OBJECT_TYPE_IMAGE_VIEW, name);
                mips.views.push_back(mips.attached);
            }
            if ((info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) && sampled_alias)
            {
                const VkImageViewUsageCreateInfo usage = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                                          .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
                const VkImageViewCreateInfo view_info = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    .pNext = &usage,
                    .image = image,
                    .viewType = (info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0 ? VK_IMAGE_VIEW_TYPE_CUBE
                                : info.arrayLayers > 1                                  ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                                        : VK_IMAGE_VIEW_TYPE_2D,
                    .format = alias_of(info.format),
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, info.mipLevels, 0, info.arrayLayers},
                };
                VkImageView alias_view = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &alias_view));
                device::name(alias_view, VK_OBJECT_TYPE_IMAGE_VIEW, name);
                // retired / destroyed with the mip views
                mips.views.push_back(alias_view);
                sampled = bindless::add_sampled(alias_view);
            }
            else if (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT)
            {
                sampled = bindless::add_sampled(view, is_depth(info.format));
            }
            bool complete = (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) == 0 || sampled.valid();
            if ((info.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0) { return complete; }
            if (info.mipLevels <= 1 && (info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) == 0)
            {
                storage = bindless::add_storage(view);
                return complete && storage.valid();
            }
            for (u32 level = 0; level < info.mipLevels; level++)
            {
                const VkImageViewCreateInfo view_info = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    .image = image,
                    .viewType = info.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
                    .format = info.format,
                    .subresourceRange = {aspect_of(info.format), level, 1, 0, info.arrayLayers},
                };
                VkImageView mip_view = VK_NULL_HANDLE;
                VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &mip_view));
                device::name(mip_view, VK_OBJECT_TYPE_IMAGE_VIEW, name);
                mips.views.push_back(mip_view);
                mips.storage.push_back(bindless::add_storage(mip_view));
                complete = complete && mips.storage.back().valid();
            }
            return complete;
        }

        // deferred: the frames in flight may still read them
        void retire(mip_views_t& mips)
        {
            for (const bindless_h h : mips.storage) { bindless::remove(h); }
            for (VkImageView v : mips.views) { deletion::retire(deletion::view(v)); }
            mips = {};
        }

        void destroy(mip_views_t& mips)
        {
            for (const bindless_h h : mips.storage) { bindless::remove(h); }
            for (VkImageView v : mips.views) { vkDestroyImageView(ctx.device, v, nullptr); }
            mips = {};
        }

        // the image's storage slots into the graph: mip 0 as storage_id, every level at first_mip_storage
        void bind_storage(graph_t& g, graph_t::image_t& img, bindless_h storage, const mip_views_t& mips)
        {
            img.storage_id = storage.index;
            img.first_mip_storage = NONE;
            if (mips.storage.empty()) { return; }
            img.storage_id = mips.storage[0].index;
            img.first_mip_storage = static_cast<u32>(g.mip_storage_ids.size());
            for (const bindless_h h : mips.storage) { g.mip_storage_ids.push_back(h.index); }
        }

        bool same_info(const VkImageCreateInfo& a, const VkImageCreateInfo& b)
        {
            return a.imageType == b.imageType && a.format == b.format && a.extent.width == b.extent.width &&
                   a.extent.height == b.extent.height && a.extent.depth == b.extent.depth &&
                   a.mipLevels == b.mipLevels && a.arrayLayers == b.arrayLayers && a.usage == b.usage &&
                   a.flags == b.flags;
        }

        // have serves want: the same image with at least want's usage
        bool fits(const VkImageCreateInfo& have, const VkImageCreateInfo& want)
        {
            VkImageCreateInfo same = want;
            same.usage = have.usage;
            return same_info(have, same) && (have.usage & want.usage) == want.usage;
        }

        bool same_desc(const image_desc_t& a, const image_desc_t& b)
        {
            return a.format == b.format && a.width == b.width && a.height == b.height &&
                   a.extent_hash == b.extent_hash && a.scale == b.scale && a.depth == b.depth && a.mips == b.mips &&
                   a.layers == b.layers && a.cube == b.cube && a.usage == b.usage &&
                   a.sampled_alias == b.sampled_alias && a.attach_alias == b.attach_alias &&
                   std::memcmp(&a.clear, &b.clear, sizeof(a.clear)) == 0;
        }

        void destroy_cached(cached_image_t& c)
        {
            bindless::remove(c.sampled);
            bindless::remove(c.storage);
            destroy(c.mips);
            if (c.view != VK_NULL_HANDLE) { vkDestroyImageView(ctx.device, c.view, nullptr); }
            vkDestroyImage(ctx.device, c.image, nullptr);
        }

        void destroy_cached(cached_buffer_t& c) { vkDestroyBuffer(ctx.device, c.buffer, nullptr); }

        void free_heap(heap_t& h)
        {
            device::free_memory(h.allocation);
            h.allocation = VK_NULL_HANDLE;
            h.size = 0;
            h.generation++;
        }

        bool ensure_heap(heap_t& h, VkDeviceSize size, VkDeviceSize alignment, u32 type_bits)
        {
            if (size == 0) { return true; }
            if (h.allocation != VK_NULL_HANDLE && h.size >= size && (h.type_bits & type_bits) == type_bits)
            {
                return true;
            }

            free_heap(h);
            const VkMemoryRequirements req = {.size = size, .alignment = alignment, .memoryTypeBits = type_bits};
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_GPU_ONLY};
            if (device::allocate_memory(req, alloc, {device::memory_category::GRAPH_TRANSIENTS, "graph transient heap"},
                                        h.allocation) != VK_SUCCESS)
            {
                h.allocation = VK_NULL_HANDLE;
                return false;
            }
            h.size = size;
            h.type_bits = type_bits;
            return true;
        }

        // first fit by size: lowest offset not overlapping a placed resource alive at the same time
        VkDeviceSize place_all(std::vector<place_t>& items)
        {
            std::sort(items.begin(), items.end(), [](const place_t& a, const place_t& b) { return a.size > b.size; });
            VkDeviceSize peak = 0;
            for (size_t i = 0; i < items.size(); i++)
            {
                place_t& it = items[i];
                VkDeviceSize offset = 0;
                bool moved = true;
                while (moved)
                {
                    moved = false;
                    offset = (offset + it.alignment - 1) / it.alignment * it.alignment;
                    for (size_t j = 0; j < i; j++)
                    {
                        const place_t& p = items[j];
                        const bool live_together = !(p.last < it.first || it.last < p.first);
                        const bool overlap = offset < p.offset + p.size && p.offset < offset + it.size;
                        if (live_together && overlap)
                        {
                            offset = p.offset + p.size;
                            moved = true;
                        }
                    }
                }
                it.offset = offset;
                peak = std::max(peak, offset + it.size);
            }
            return peak;
        }

        // every earlier occupant of `it`'s memory in the frame: its first use waits for all of their last accesses
        template <typename R>
        void link_aliases(std::vector<R>& resources, const std::vector<place_t>& items, std::vector<u32>& prevs)
        {
            for (const place_t& it : items)
            {
                R& r = resources[it.index];
                r.first_alias_prev = static_cast<u32>(prevs.size());
                for (const place_t& p : items)
                {
                    if (p.index == it.index || p.last >= it.first) { continue; }
                    const bool overlap = it.offset < p.offset + p.size && p.offset < it.offset + it.size;
                    if (overlap) { prevs.push_back(p.index); }
                }
                r.alias_prev_count = static_cast<u32>(prevs.size()) - r.first_alias_prev;
                r.offset = it.offset;
            }
        }

        VkImageCreateInfo create_info(const graph_t::image_t& img)
        {
            const bool alias = alias_of(img.desc.format) != VK_FORMAT_UNDEFINED;
            return {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                // the alias view is sampled only (extended usage: the alias format has no storage)
                .flags =
                    (img.desc.sampled_alias && alias
                         ? VkImageCreateFlags(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
                     : img.desc.attach_alias && alias ? VkImageCreateFlags(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT)
                                                      : VkImageCreateFlags(0)) |
                    (img.desc.cube ? VkImageCreateFlags(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : VkImageCreateFlags(0)),
                .imageType = img.desc.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
                .format = img.desc.format,
                .extent = {img.desc.width, img.desc.height, img.desc.depth},
                .mipLevels = img.desc.mips,
                .arrayLayers = img.desc.layers,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = img.usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
        }

        VkBufferCreateInfo buffer_info(VkDeviceSize size, VkBufferUsageFlags usage)
        { return {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage}; }

        VkDeviceAddress address_of(VkBuffer b)
        {
            const VkBufferDeviceAddressInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b};
            return vkGetBufferDeviceAddress(ctx.device, &info);
        }

        // logged once per distinct message until a frame compiles again
        bool fail(graph_t& g, std::string_view what, const char* pass, const char* resource)
        {
            const std::string message =
                fmt::format("{}: pass {}, resource {}", what, pass ? pass : "?", resource ? resource : "?");
            std::vector<u32>& logged = g.logged_failures;
            const u32 h = hash_string(message);
            if (std::find(logged.begin(), logged.end(), h) == logged.end())
            {
                TAU_LOG_ERROR("GRAPH", "{}", message);
                logged.push_back(h);
            }
            g.failed = true;
            return false;
        }

        bool allocate_transients(graph_t& g)
        {
            slot_t& slot = g.cache->transients[g.heaps].slots[g.frame_slot];
            for (cached_image_t& c : slot.images) { c.taken = false; }
            for (cached_buffer_t& c : slot.buffers) { c.taken = false; }

            std::vector<place_t>& image_items = g.cache->scratch.image_places;
            image_items.clear();
            u32 image_bits = ~0u;
            VkDeviceSize image_align = 1;
            for (u32 i = 0; i < g.images.size(); i++)
            {
                const graph_t::image_t& img = g.images[i];
                if (img.kind != TRANSIENT || img.first == NONE) { continue; }

                const format_list_t listed(create_info(img));
                const VkDeviceImageMemoryRequirements query = {
                    .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, .pCreateInfo = &listed.info};
                VkMemoryRequirements2 req = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
                vkGetDeviceImageMemoryRequirements(ctx.device, &query, &req);

                image_bits &= req.memoryRequirements.memoryTypeBits;
                image_align = std::max(image_align, req.memoryRequirements.alignment);
                image_items.push_back(
                    {i, req.memoryRequirements.size, req.memoryRequirements.alignment, img.first, img.last, 0});
                g.cache->stats.transient_bytes += req.memoryRequirements.size;
                g.cache->stats.transient_images++;
            }

            std::vector<place_t>& buffer_items = g.cache->scratch.buffer_places;
            buffer_items.clear();
            u32 buffer_bits = ~0u;
            VkDeviceSize buffer_align = 1;
            for (u32 i = 0; i < g.buffers.size(); i++)
            {
                const graph_t::buffer_t& buf = g.buffers[i];
                if (buf.kind != TRANSIENT || buf.first == NONE) { continue; }

                const VkBufferCreateInfo info = buffer_info(buf.desc.size, buf.usage);
                const VkDeviceBufferMemoryRequirements query = {
                    .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, .pCreateInfo = &info};
                VkMemoryRequirements2 req = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
                vkGetDeviceBufferMemoryRequirements(ctx.device, &query, &req);

                buffer_bits &= req.memoryRequirements.memoryTypeBits;
                buffer_align = std::max(buffer_align, req.memoryRequirements.alignment);
                buffer_items.push_back(
                    {i, req.memoryRequirements.size, req.memoryRequirements.alignment, buf.first, buf.last, 0});
                g.cache->stats.transient_bytes += req.memoryRequirements.size;
            }

            if (image_bits == 0 || buffer_bits == 0)
            {
                return fail(g, "Transients have no common memory type", nullptr, nullptr);
            }

            const VkDeviceSize image_peak = place_all(image_items);
            const VkDeviceSize buffer_peak = place_all(buffer_items);
            link_aliases(g.images, image_items, g.alias_prevs);
            link_aliases(g.buffers, buffer_items, g.alias_prevs);

            // a heap allocated again takes what was bound to it along, also when the other one then fails
            const u32 image_gen = slot.image_heap.generation;
            const u32 buffer_gen = slot.buffer_heap.generation;
            if (std::exchange(slot.refit, false))
            {
                if (slot.image_heap.size > image_peak) { free_heap(slot.image_heap); }
                if (slot.buffer_heap.size > buffer_peak) { free_heap(slot.buffer_heap); }
            }
            const bool image_heap = ensure_heap(slot.image_heap, image_peak, image_align, image_bits);
            if (slot.image_heap.generation != image_gen)
            {
                for (cached_image_t& c : slot.images) { destroy_cached(c); }
                slot.images.clear();
            }
            const bool buffer_heap =
                image_heap && ensure_heap(slot.buffer_heap, buffer_peak, buffer_align, buffer_bits);
            if (slot.buffer_heap.generation != buffer_gen)
            {
                for (cached_buffer_t& c : slot.buffers) { destroy_cached(c); }
                slot.buffers.clear();
            }
            if (!buffer_heap) { return fail(g, "Could not allocate a transient heap", nullptr, nullptr); }
            g.cache->stats.heap_bytes += slot.image_heap.size + slot.buffer_heap.size;

            for (const place_t& it : image_items)
            {
                graph_t::image_t& img = g.images[it.index];
                const VkImageCreateInfo info = create_info(img);

                cached_image_t* found = nullptr;
                for (cached_image_t& c : slot.images)
                {
                    if (!c.taken && c.offset == img.offset && same_info(c.info, info))
                    {
                        found = &c;
                        break;
                    }
                }
                if (found == nullptr)
                {
                    cached_image_t c;
                    c.info = info;
                    c.offset = img.offset;
                    const format_list_t listed(info);
                    VK_CHECK(vmaCreateAliasingImage2(ctx.allocator, slot.image_heap.allocation, img.offset,
                                                     &listed.info, &c.image));
                    c.view = create_view(c.image, info, img.name);
                    if (!add_bindless(c.image, c.view, info, img.name, c.sampled, c.storage, c.mips))
                    {
                        // never used by the GPU
                        destroy_cached(c);
                        return fail(g, "A bindless table is full", nullptr, img.name);
                    }
                    slot.images.push_back(c);
                    found = &slot.images.back();
                    g.cache->stats.images_created++;
                }
                else
                {
                    device::name(found->image, VK_OBJECT_TYPE_IMAGE, img.name);
                }
                found->taken = true;
                found->unused_frames = 0;
                img.image = found->image;
                img.view = found->view;
                img.alias_view = found->mips.attached;
                img.sampled_id = found->sampled.index;
                bind_storage(g, img, found->storage, found->mips);
            }

            for (const place_t& it : buffer_items)
            {
                graph_t::buffer_t& buf = g.buffers[it.index];
                cached_buffer_t* found = nullptr;
                for (cached_buffer_t& c : slot.buffers)
                {
                    if (!c.taken && c.offset == buf.offset && c.size == buf.desc.size && c.usage == buf.usage)
                    {
                        found = &c;
                        break;
                    }
                }
                if (found == nullptr)
                {
                    cached_buffer_t c;
                    c.size = buf.desc.size;
                    c.usage = buf.usage;
                    c.offset = buf.offset;
                    const VkBufferCreateInfo info = buffer_info(buf.desc.size, buf.usage);
                    VK_CHECK(vmaCreateAliasingBuffer2(ctx.allocator, slot.buffer_heap.allocation, buf.offset, &info,
                                                      &c.buffer));
                    c.address = address_of(c.buffer);
                    device::name(c.buffer, VK_OBJECT_TYPE_BUFFER, buf.name);
                    slot.buffers.push_back(c);
                    found = &slot.buffers.back();
                }
                found->taken = true;
                found->unused_frames = 0;
                buf.buffer = found->buffer;
                buf.address = found->address;
            }

            // unused for a while: gone (this slot's previous frame has finished)
            for (size_t i = 0; i < slot.images.size();)
            {
                cached_image_t& c = slot.images[i];
                if (!c.taken && ++c.unused_frames > UNUSED_FRAMES_BEFORE_FREE)
                {
                    destroy_cached(c);
                    slot.images[i] = slot.images.back();
                    slot.images.pop_back();
                    continue;
                }
                i++;
            }
            for (size_t i = 0; i < slot.buffers.size();)
            {
                cached_buffer_t& c = slot.buffers[i];
                if (!c.taken && ++c.unused_frames > UNUSED_FRAMES_BEFORE_FREE)
                {
                    destroy_cached(c);
                    slot.buffers[i] = slot.buffers.back();
                    slot.buffers.pop_back();
                    continue;
                }
                i++;
            }
            return true;
        }

        void retire(persistent_image_t& p)
        {
            deletion::retire(deletion::image(p.image, p.allocation, p.view));
            bindless::remove(p.sampled);
            bindless::remove(p.storage);
            retire(p.mips);
            p = {};
        }

        void retire(persistent_buffer_t& p)
        {
            deletion::retire(deletion::buffer(p.buffer, p.allocation));
            p = {};
        }

        persistent_image_t* find_persistent(graph_cache_t& c, u32 hash)
        {
            for (persistent_image_t& p : c.persistent_images)
            {
                if (p.hash == hash) { return &p; }
            }
            return nullptr;
        }

        persistent_buffer_t* find_persistent_buffer(graph_cache_t& c, u32 hash)
        {
            for (persistent_buffer_t& p : c.persistent_buffers)
            {
                if (p.hash == hash) { return &p; }
            }
            return nullptr;
        }

        // created, or recreated as its declaration found (img.restarted); contents restart then. False: a bindless
        // table is full
        // its outermost feature scope's name
        const char* category_of(const graph_t& g, u16 scope)
        {
            const char* category = "Other";
            for (u16 s = scope; s != graph_t::NO_SCOPE; s = g.scopes[s].parent)
            {
                if (g.scopes[s].kind == scope_e::FEATURE) { category = g.scopes[s].name; }
            }
            return category;
        }

        bool realize_persistent(graph_t& g, graph_t::image_t& img, sync_t& sync)
        {
            VkImageCreateInfo info = create_info(img);
            persistent_image_t* p = find_persistent(*g.cache, img.persistent_hash);
            if (p != nullptr && p->image != VK_NULL_HANDLE && img.restarted)
            {
                // only more usage: every usage so far, a frame that declares less keeps it
                VkImageCreateInfo grown = p->info;
                grown.usage |= info.usage;
                if (fits(grown, info)) { info.usage = grown.usage; }
                retire(*p);
            }
            if (p == nullptr)
            {
                g.cache->persistent_images.push_back({});
                p = &g.cache->persistent_images.back();
            }
            if (p->image == VK_NULL_HANDLE)
            {
                g.created.push_back(img.persistent_hash);
                p->hash = img.persistent_hash;
                p->info = info;
                const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_GPU_ONLY};
                const format_list_t listed(info);
                VK_CHECK(device::create_image(listed.info, alloc, {category_of(g, img.scope), img.name}, p->image,
                                              p->allocation));
                p->view = create_view(p->image, info, img.name);
                p->sync = {};
                if (!add_bindless(p->image, p->view, info, img.name, p->sampled, p->storage, p->mips))
                {
                    retire(*p);
                    return false;
                }
            }
            img.image = p->image;
            img.view = p->view;
            img.alias_view = p->mips.attached;
            img.sampled_id = p->sampled.index;
            bind_storage(g, img, p->storage, p->mips);
            sync = p->sync;
            p->last_used = g.cache->frame;
            return true;
        }

        void realize_persistent(graph_t& g, graph_t::buffer_t& buf, sync_t& sync)
        {
            persistent_buffer_t* p = find_persistent_buffer(*g.cache, buf.persistent_hash);
            buf.usage = PERSISTENT_BUFFER_USAGE;
            if (p != nullptr && p->buffer != VK_NULL_HANDLE && buf.restarted) { retire(*p); }
            if (p == nullptr)
            {
                g.cache->persistent_buffers.push_back({});
                p = &g.cache->persistent_buffers.back();
            }
            if (p->buffer == VK_NULL_HANDLE)
            {
                g.created.push_back(buf.persistent_hash);
                p->hash = buf.persistent_hash;
                p->size = buf.desc.size;
                const VkBufferCreateInfo info = buffer_info(buf.desc.size, buf.usage);
                const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_GPU_ONLY};
                VK_CHECK(device::create_buffer(info, alloc, {category_of(g, buf.scope), buf.name}, p->buffer,
                                               p->allocation));
                p->address = address_of(p->buffer);
                device::name(p->buffer, VK_OBJECT_TYPE_BUFFER, buf.name);
                p->sync = {};
            }
            buf.buffer = p->buffer;
            buf.address = p->address;
            sync = p->sync;
            p->last_used = g.cache->frame;
        }

        // unused for longer than unused_frames: retired through the deletion queue
        void sweep_persistent(graph_cache_t& c, u64 unused_frames)
        {
            for (size_t i = 0; i < c.persistent_images.size();)
            {
                persistent_image_t& p = c.persistent_images[i];
                if (p.image != VK_NULL_HANDLE && p.last_used + unused_frames >= c.frame)
                {
                    i++;
                    continue;
                }
                if (p.image != VK_NULL_HANDLE) { retire(p); }
                c.persistent_images[i] = c.persistent_images.back();
                c.persistent_images.pop_back();
            }
            for (size_t i = 0; i < c.persistent_buffers.size();)
            {
                persistent_buffer_t& p = c.persistent_buffers[i];
                if (p.buffer != VK_NULL_HANDLE && p.last_used + unused_frames >= c.frame)
                {
                    i++;
                    continue;
                }
                if (p.buffer != VK_NULL_HANDLE) { retire(p); }
                c.persistent_buffers[i] = c.persistent_buffers.back();
                c.persistent_buffers.pop_back();
            }
            std::erase_if(c.imported_buffers, [&c](const imported_buffer_t& b)
                          { return b.last_used + PERSISTENT_UNUSED_FRAMES < c.frame; });
        }

        // unknown history: wait for everything before
        sync_t imported_sync(VkImageLayout layout)
        { return {layout, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, 0, 0}; }

        imported_buffer_t* find_imported(graph_cache_t& c, VkBuffer buffer)
        {
            for (imported_buffer_t& b : c.imported_buffers)
            {
                if (b.buffer == buffer) { return &b; }
            }
            return nullptr;
        }

        // the state an earlier graph left, else unknown
        sync_t imported_buffer_sync(graph_cache_t& c, VkBuffer buffer)
        {
            const imported_buffer_t* b = find_imported(c, buffer);
            return b != nullptr ? b->sync : imported_sync(VK_IMAGE_LAYOUT_UNDEFINED);
        }

        // a failed compile: what it created starts empty again at the next declaration
        void retire_created(graph_t& g)
        {
            for (const u32 hash : g.created)
            {
                if (persistent_image_t* p = find_persistent(*g.cache, hash); p && p->image != VK_NULL_HANDLE)
                {
                    retire(*p);
                }
                if (persistent_buffer_t* p = find_persistent_buffer(*g.cache, hash); p && p->buffer != VK_NULL_HANDLE)
                {
                    retire(*p);
                }
            }
            g.created.clear();
        }

        // returns true and fills the barrier fields when the access needs one
        bool sync_access(sync_t& s, const access_info_t& a, bool image, VkPipelineStageFlags2& src_stages,
                         VkAccessFlags2& src_access, VkImageLayout& old_layout)
        {
            old_layout = s.layout;
            src_stages = 0;
            src_access = 0;
            bool needed = false;

            const bool layout_change = image && s.layout != a.layout;
            if (layout_change || a.write)
            {
                src_stages = s.write_stages | s.read_stages | s.layout_stages;
                src_access = s.write_access;
                needed = layout_change || src_stages != 0;
                s.read_stages = a.read || !a.write ? a.stages : 0;
                s.synced_reads = s.read_stages;
                if (a.write)
                {
                    s.write_stages = a.stages;
                    s.write_access =
                        a.access & ~(VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
                    s.layout_stages = 0;
                }
                else
                {
                    // a read's layout change: the last write stays the source for readers in other stages, which
                    // also wait for the change
                    s.layout_stages = a.stages;
                }
            }
            else
            {
                const VkPipelineStageFlags2 after = s.write_stages | s.layout_stages;
                if (after != 0 && (a.stages & ~s.synced_reads) != 0)
                {
                    src_stages = after;
                    src_access = s.write_access;
                    needed = true;
                    s.synced_reads |= a.stages;
                }
                s.read_stages |= a.stages;
            }
            if (image) { s.layout = a.layout; }
            return needed;
        }
    } // namespace

    graph_cache_t* create_cache() { return new graph_cache_t(); }

    void set_profiler(graph_cache_t* cache, void* tracy_vk_ctx) { cache->tracy_ctx = tracy_vk_ctx; }

    void destroy_cache(graph_cache_t* cache)
    {
        if (cache == nullptr) { return; }
        for (transients_t& t : cache->transients)
        {
            for (slot_t& slot : t.slots)
            {
                for (cached_image_t& c : slot.images) { destroy_cached(c); }
                for (cached_buffer_t& c : slot.buffers) { destroy_cached(c); }
                free_heap(slot.image_heap);
                free_heap(slot.buffer_heap);
            }
        }
        for (persistent_image_t& p : cache->persistent_images)
        {
            if (p.image == VK_NULL_HANDLE) { continue; }
            bindless::remove(p.sampled);
            bindless::remove(p.storage);
            destroy(p.mips);
            if (p.view != VK_NULL_HANDLE) { vkDestroyImageView(ctx.device, p.view, nullptr); }
            device::destroy_image(p.image, p.allocation);
        }
        for (persistent_buffer_t& p : cache->persistent_buffers)
        {
            if (p.buffer != VK_NULL_HANDLE) { device::destroy_buffer(p.buffer, p.allocation); }
        }
        delete cache;
    }

    void begin_frame(graph_cache_t* cache)
    {
        cache->frame++;
        sweep_persistent(*cache, PERSISTENT_UNUSED_FRAMES);
        cache->stats = {};
    }

    void trim(graph_cache_t* cache, u64 unused_frames)
    {
        for (transients_t& t : cache->transients)
        {
            for (slot_t& slot : t.slots) { slot.refit = true; }
        }
        sweep_persistent(*cache, unused_frames);
    }

    void begin(graph_t& g, graph_cache_t* cache, u32 frame_slot)
    {
        g.cache = cache;
        g.heaps = NONE;
        for (u32 i = 0; i < cache->transients.size(); i++)
        {
            if (cache->transients[i].owner == &g) { g.heaps = i; }
        }
        if (g.heaps == NONE)
        {
            g.heaps = static_cast<u32>(cache->transients.size());
            cache->transients.emplace_back().owner = &g;
        }
        g.frame_slot = frame_slot % MAX_FRAMES_IN_FLIGHT;
        g.extents.clear();
        g.scopes.clear();
        g.scope = graph_t::NO_SCOPE;
        g.images.clear();
        g.mip_storage_ids.clear();
        g.alias_prevs.clear();
        g.buffers.clear();
        g.passes.clear();
        g.uses.clear();
        g.data.clear();
        g.memory_barriers.clear();
        g.image_barriers.clear();
        g.final_barriers.clear();
        g.created.clear();
        g.compiled = false;
        g.failed = false;
        g.executed = false;
    }

    scope_t::scope_t(graph_t& g, const char* name, scope_e kind) : graph(g), prev(g.scope)
    {
        if (g.scopes.size() >= graph_t::NO_SCOPE) { return; }
        g.scope = static_cast<u16>(g.scopes.size());
        g.scopes.push_back({.name = name ? name : "", .parent = prev, .kind = kind});
    }

    scope_t::~scope_t() { graph.scope = prev; }

    void set_extent(graph_t& g, u32 hash, VkExtent2D extent)
    {
        for (graph_t::extent_t& e : g.extents)
        {
            if (e.hash == hash)
            {
                e.extent = extent;
                return;
            }
        }
        g.extents.push_back({hash, extent});
    }

    image_h create_image(graph_t& g, const char* name, const image_desc_t& desc)
    {
        graph_t::image_t img;
        img.name = name;
        img.desc = desc;
        img.usage = desc.usage;
        img.kind = TRANSIENT;
        img.scope = g.scope;
        img.aspect = aspect_of(desc.format);
        g.images.push_back(img);
        return {static_cast<u32>(g.images.size() - 1)};
    }

    image_h persistent_image(graph_t& g, const char* name, const image_desc_t& desc, u32 key)
    {
        const u32 hash = persistent_key(name, key);
        for (u32 i = 0; i < g.images.size(); i++)
        {
            const graph_t::image_t& img = g.images[i];
            if (img.kind != PERSISTENT || img.persistent_hash != hash) { continue; }
            if (!same_desc(img.desc, desc) || hash_name(img.name) != hash_name(name))
            {
                fail(g, "Persistent image declared twice in a frame as another image", nullptr, name);
            }
            return {i};
        }
        const image_h h = create_image(g, name, desc);
        graph_t::image_t& img = g.images[h.index];
        img.kind = PERSISTENT;
        img.persistent_hash = hash;
        if (desc.extent_hash != 0) { fail(g, "Persistent image sized by an extent", nullptr, name); }
        const persistent_image_t* p = find_persistent(*g.cache, hash);
        img.restarted = p == nullptr || p->image == VK_NULL_HANDLE || !fits(p->info, create_info(img));
        return h;
    }

    image_h import_image(graph_t& g, const char* name, VkImage image, VkImageView view, const image_desc_t& desc,
                         VkImageLayout layout, VkImageLayout final_layout, u32 sampled, VkImageView alias_view)
    {
        const image_h h = create_image(g, name, desc);
        graph_t::image_t& img = g.images[h.index];
        img.kind = IMPORTED;
        img.image = image;
        img.view = view;
        img.alias_view = alias_view;
        img.sampled_id = sampled;
        img.initial_layout = layout;
        img.final_layout = final_layout;
        return h;
    }

    buffer_h create_buffer(graph_t& g, const char* name, const buffer_desc_t& desc)
    {
        graph_t::buffer_t buf;
        buf.name = name;
        buf.desc = desc;
        buf.kind = TRANSIENT;
        buf.scope = g.scope;
        g.buffers.push_back(buf);
        return {static_cast<u32>(g.buffers.size() - 1)};
    }

    bool persistent_alive(const graph_t& g, const char* name, u32 key)
    {
        const u32 hash = persistent_key(name, key);
        for (const persistent_image_t& p : g.cache->persistent_images)
        {
            if (p.hash == hash && p.image != VK_NULL_HANDLE) { return true; }
        }
        for (const persistent_buffer_t& p : g.cache->persistent_buffers)
        {
            if (p.hash == hash && p.buffer != VK_NULL_HANDLE) { return true; }
        }
        return false;
    }

    void keep_persistent(graph_t& g, const char* name, u32 key)
    {
        const u32 hash = persistent_key(name, key);
        for (persistent_image_t& p : g.cache->persistent_images)
        {
            if (p.hash == hash) { p.last_used = g.cache->frame; }
        }
        for (persistent_buffer_t& p : g.cache->persistent_buffers)
        {
            if (p.hash == hash) { p.last_used = g.cache->frame; }
        }
    }

    void release_persistent(graph_t& g, const char* name, u32 key)
    {
        const u32 hash = persistent_key(name, key);
        std::erase_if(g.cache->persistent_images,
                      [&](persistent_image_t& p)
                      {
                          if (p.hash != hash) { return false; }
                          if (p.image != VK_NULL_HANDLE) { retire(p); }
                          return true;
                      });
        std::erase_if(g.cache->persistent_buffers,
                      [&](persistent_buffer_t& p)
                      {
                          if (p.hash != hash) { return false; }
                          if (p.buffer != VK_NULL_HANDLE) { retire(p); }
                          return true;
                      });
    }

    buffer_h persistent_buffer(graph_t& g, const char* name, const buffer_desc_t& desc, u32 key)
    {
        const u32 hash = persistent_key(name, key);
        for (u32 i = 0; i < g.buffers.size(); i++)
        {
            const graph_t::buffer_t& buf = g.buffers[i];
            if (buf.kind != PERSISTENT || buf.persistent_hash != hash) { continue; }
            if (buf.desc.size != desc.size || hash_name(buf.name) != hash_name(name))
            {
                fail(g, "Persistent buffer declared twice in a frame as another buffer", nullptr, name);
            }
            return {i};
        }
        const buffer_h h = create_buffer(g, name, desc);
        graph_t::buffer_t& buf = g.buffers[h.index];
        buf.kind = PERSISTENT;
        buf.persistent_hash = hash;
        const persistent_buffer_t* p = find_persistent_buffer(*g.cache, hash);
        buf.restarted = p == nullptr || p->buffer == VK_NULL_HANDLE || p->size != desc.size;
        return h;
    }

    bool restarted(const graph_t& g, image_h h) { return h.valid() && g.images[h.index].restarted; }

    bool restarted(const graph_t& g, buffer_h h) { return h.valid() && g.buffers[h.index].restarted; }

    buffer_h import_buffer(graph_t& g, const char* name, VkBuffer buffer, VkDeviceSize size, VkDeviceAddress address)
    {
        const buffer_h h = create_buffer(g, name, {.size = size});
        graph_t::buffer_t& buf = g.buffers[h.index];
        buf.kind = IMPORTED;
        buf.buffer = buffer;
        buf.address = address;
        return h;
    }

    pass_h add_pass(graph_t& g, const char* name, record_fn_t record, const void* data, u32 data_size, u8 flags)
    {
        graph_t::pass_t p;
        p.name = name;
        p.record = record;
        p.flags = flags;
        p.scope = g.scope;
        if (data != nullptr && data_size > 0)
        {
            const size_t offset = (g.data.size() + 15) & ~size_t(15);
            g.data.resize(offset + data_size);
            std::memcpy(g.data.data() + offset, data, data_size);
            p.data_offset = static_cast<u32>(offset);
        }
        g.passes.push_back(p);
        return {static_cast<u32>(g.passes.size() - 1)};
    }

    void use(graph_t& g, pass_h pass, image_h image, access_e access, load_e load, VkPipelineStageFlags2 stages)
    { g.uses.push_back({pass.index, image.index, true, access, load, stages}); }

    void use(graph_t& g, pass_h pass, buffer_h buffer, access_e access, VkPipelineStageFlags2 stages)
    { g.uses.push_back({pass.index, buffer.index, false, access, load_e::LOAD, stages}); }

    void set_area(graph_t& g, pass_h pass, VkRect2D area) { g.passes[pass.index].area = area; }

    // false: a declaration error, logged
    static bool compile_graph(graph_t& g)
    {
        if (g.failed) { return false; }

        const u32 pass_count = static_cast<u32>(g.passes.size());
        scratch_t& scratch = g.cache->scratch;

        // uses grouped by pass, kept in declaration order inside a pass
        std::vector<u32>& first_use = scratch.first_use;
        first_use.assign(pass_count + 1, 0);
        for (const graph_t::use_t& u : g.uses)
        {
            if (u.pass >= pass_count) { return fail(g, "Use of an unknown pass", nullptr, nullptr); }
            first_use[u.pass + 1]++;
        }
        for (u32 p = 0; p < pass_count; p++) { first_use[p + 1] += first_use[p]; }
        scratch.uses.resize(g.uses.size());
        for (const graph_t::use_t& u : g.uses) { scratch.uses[first_use[u.pass]++] = u; }
        std::swap(g.uses, scratch.uses);
        // each now ends where the next one starts
        for (u32 p = pass_count; p > 0; p--) { first_use[p] = first_use[p - 1]; }
        first_use[0] = 0;

        std::vector<u8>& raster = scratch.raster;
        raster.assign(pass_count, false);
        for (const graph_t::use_t& u : g.uses)
        {
            if (u.is_image ? u.resource >= g.images.size() : u.resource >= g.buffers.size())
            {
                return fail(g, "Use of an unknown resource", g.passes[u.pass].name, nullptr);
            }
            const access_info_t a = info_of(u.access, false, 0);
            // a persistent image's usage is declared whole: a new one would recreate it empty
            const graph_t::image_t* img = u.is_image ? &g.images[u.resource] : nullptr;
            if (img != nullptr && img->kind == PERSISTENT && (a.image_usage & ~img->desc.usage) != 0)
            {
                return fail(g,
                            fmt::format("Persistent image used beyond its declared usage (missing 0x{:x})",
                                        a.image_usage & ~img->desc.usage),
                            g.passes[u.pass].name, img->name);
            }
            if (a.attachment) { raster[u.pass] = true; }
        }

        // culling, back to front: needed when it has side effects, writes something kept, or feeds a needed pass
        std::vector<u8>& wanted_images = scratch.wanted_images;
        std::vector<u8>& wanted_buffers = scratch.wanted_buffers;
        wanted_images.assign(g.images.size(), false);
        wanted_buffers.assign(g.buffers.size(), false);
        for (u32 p = pass_count; p-- > 0;)
        {
            graph_t::pass_t& pass = g.passes[p];
            pass.needed = (pass.flags & PASS_SIDE_EFFECT) != 0;
            for (u32 k = first_use[p]; k < first_use[p + 1]; k++)
            {
                const graph_t::use_t& u = g.uses[k];
                const access_info_t a = info_of(u.access, raster[p], u.stages);
                if (!a.write) { continue; }
                const u32 kind = u.is_image ? g.images[u.resource].kind : g.buffers[u.resource].kind;
                const bool wanted = u.is_image ? wanted_images[u.resource] : wanted_buffers[u.resource];
                if (kind != TRANSIENT || wanted) { pass.needed = true; }
            }
            if (!pass.needed)
            {
                g.cache->stats.culled++;
                continue;
            }
            for (u32 k = first_use[p]; k < first_use[p + 1]; k++)
            {
                const graph_t::use_t& u = g.uses[k];
                const access_info_t a = info_of(u.access, raster[p], u.stages);
                const bool reads = a.read || (a.attachment && u.load == load_e::LOAD);
                if (!reads) { continue; }
                (u.is_image ? wanted_images : wanted_buffers)[u.resource] = true;
            }
        }

        // sizes, usage, lifetimes over needed passes
        for (graph_t::image_t& img : g.images)
        {
            if (img.desc.extent_hash != 0)
            {
                bool found = false;
                for (const graph_t::extent_t& e : g.extents)
                {
                    if (e.hash != img.desc.extent_hash) { continue; }
                    img.desc.width = std::max(1u, static_cast<u32>(static_cast<f32>(e.extent.width) * img.desc.scale));
                    img.desc.height =
                        std::max(1u, static_cast<u32>(static_cast<f32>(e.extent.height) * img.desc.scale));
                    found = true;
                }
                if (!found) { return fail(g, "Size relative to an extent never set", nullptr, img.name); }
            }
            if (img.desc.width == 0 || img.desc.height == 0)
            {
                return fail(g, "Image without a size", nullptr, img.name);
            }
        }

        for (const graph_t::use_t& u : g.uses)
        {
            if (!g.passes[u.pass].needed) { continue; }
            const access_info_t a = info_of(u.access, raster[u.pass], u.stages);
            if (u.is_image)
            {
                graph_t::image_t& img = g.images[u.resource];
                if (a.image_usage == 0)
                {
                    return fail(g, "Buffer access on an image", g.passes[u.pass].name, img.name);
                }
                img.usage |= a.image_usage;
                if (img.first == NONE) { img.first = u.pass; }
                img.last = u.pass;
            }
            else
            {
                graph_t::buffer_t& buf = g.buffers[u.resource];
                // transfers either way (fills, readbacks) never change a buffer's usage
                buf.usage |= a.buffer_usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                if (buf.first == NONE) { buf.first = u.pass; }
                buf.last = u.pass;
            }
        }

        if (!allocate_transients(g)) { return false; }

        // states: persistent from last frame, imported from the caller, transient undefined
        std::vector<sync_t>& image_sync = scratch.image_sync;
        std::vector<sync_t>& buffer_sync = scratch.buffer_sync;
        std::vector<u8>& image_written = scratch.image_written;
        std::vector<u8>& buffer_written = scratch.buffer_written;
        image_sync.assign(g.images.size(), {});
        buffer_sync.assign(g.buffers.size(), {});
        image_written.assign(g.images.size(), false);
        buffer_written.assign(g.buffers.size(), false);
        // a transient's first use: every earlier occupant of its memory is the source
        const auto seed_aliases = [&g](sync_t& s, const std::vector<sync_t>& states, u32 first, u32 count)
        {
            for (u32 k = first; k < first + count; k++)
            {
                const sync_t& prev = states[g.alias_prevs[k]];
                s.write_stages |= prev.write_stages | prev.read_stages | prev.layout_stages;
                s.write_access |= prev.write_access;
            }
        };
        for (u32 i = 0; i < g.images.size(); i++)
        {
            graph_t::image_t& img = g.images[i];
            if (img.first == NONE) { continue; }
            if (img.kind == PERSISTENT && !realize_persistent(g, img, image_sync[i]))
            {
                return fail(g, "A bindless table is full", nullptr, img.name);
            }
            if (img.kind == IMPORTED) { image_sync[i] = imported_sync(img.initial_layout); }
        }
        for (u32 i = 0; i < g.buffers.size(); i++)
        {
            graph_t::buffer_t& buf = g.buffers[i];
            if (buf.first == NONE) { continue; }
            if (buf.kind == PERSISTENT) { realize_persistent(g, buf, buffer_sync[i]); }
            else if (buf.kind == IMPORTED) { buffer_sync[i] = imported_buffer_sync(*g.cache, buf.buffer); }
        }

        // barriers, front to back
        size_t u_index = 0;
        for (u32 p = 0; p < pass_count; p++)
        {
            graph_t::pass_t& pass = g.passes[p];
            const size_t u_begin = u_index;
            while (u_index < g.uses.size() && g.uses[u_index].pass == p) { u_index++; }
            if (!pass.needed) { continue; }

            VkMemoryBarrier2 merged = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            pass.first_image_barrier = static_cast<u32>(g.image_barriers.size());

            for (size_t k = u_begin; k < u_index; k++)
            {
                const graph_t::use_t& u = g.uses[k];
                access_info_t a = info_of(u.access, raster[p], u.stages);
                const bool reads = a.read || (a.attachment && u.load == load_e::LOAD);
                // the load op reads the attachment
                if (u.access == access_e::COLOR_WRITE && u.load == load_e::LOAD)
                {
                    a.access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
                }

                if (u.is_image)
                {
                    graph_t::image_t& img = g.images[u.resource];
                    sync_t& s = image_sync[u.resource];
                    a.layout = layout_in(img.desc.format, u.access, a.layout);

                    // declaration order: a transient is written before anything reads it
                    if (img.kind == TRANSIENT && reads && !image_written[u.resource])
                    {
                        return fail(g, "Reads a transient image nothing wrote before", pass.name, img.name);
                    }
                    bool used_before = false;
                    for (size_t j = u_begin; j < k; j++)
                    {
                        const graph_t::use_t& o = g.uses[j];
                        if (!o.is_image || o.resource != u.resource) { continue; }
                        used_before = true;
                        if (layout_in(img.desc.format, o.access, info_of(o.access, raster[p], o.stages).layout) !=
                            a.layout)
                        {
                            return fail(g, "Two layouts of one image in one pass", pass.name, img.name);
                        }
                    }

                    if (img.kind == TRANSIENT && !image_written[u.resource])
                    {
                        seed_aliases(s, image_sync, img.first_alias_prev, img.alias_prev_count);
                    }

                    VkPipelineStageFlags2 src_stages = 0;
                    VkAccessFlags2 src_access = 0;
                    VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                    if (sync_access(s, a, true, src_stages, src_access, old_layout))
                    {
                        // a transient's first write discards whatever was there
                        if (img.kind == TRANSIENT && !image_written[u.resource])
                        {
                            old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                        }
                        // read two ways in this pass (tested and sampled): one barrier for both
                        auto same = g.image_barriers.end();
                        if (used_before)
                        {
                            same = std::find_if(g.image_barriers.begin() + pass.first_image_barrier, same,
                                                [&](const VkImageMemoryBarrier2& b) { return b.image == img.image; });
                        }
                        if (same != g.image_barriers.end())
                        {
                            same->srcStageMask |= src_stages;
                            same->srcAccessMask |= src_access;
                            same->dstStageMask |= a.stages;
                            same->dstAccessMask |= a.access;
                        }
                        else
                        {
                            g.image_barriers.push_back({
                                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                .srcStageMask = src_stages != 0 ? src_stages : VK_PIPELINE_STAGE_2_NONE,
                                .srcAccessMask = src_access,
                                .dstStageMask = a.stages,
                                .dstAccessMask = a.access,
                                .oldLayout = old_layout,
                                .newLayout = a.layout,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = img.image,
                                .subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0,
                                                     VK_REMAINING_ARRAY_LAYERS},
                            });
                        }
                    }
                    if (a.write) { image_written[u.resource] = true; }
                }
                else
                {
                    graph_t::buffer_t& buf = g.buffers[u.resource];
                    sync_t& s = buffer_sync[u.resource];
                    if (buf.kind == TRANSIENT && buf.first == p && a.read)
                    {
                        return fail(g, "Reads a transient buffer nothing wrote before", pass.name, buf.name);
                    }
                    if (buf.kind == TRANSIENT && !buffer_written[u.resource])
                    {
                        seed_aliases(s, buffer_sync, buf.first_alias_prev, buf.alias_prev_count);
                    }

                    VkPipelineStageFlags2 src_stages = 0;
                    VkAccessFlags2 src_access = 0;
                    VkImageLayout unused = VK_IMAGE_LAYOUT_UNDEFINED;
                    if (sync_access(s, a, false, src_stages, src_access, unused))
                    {
                        merged.srcStageMask |= src_stages;
                        merged.srcAccessMask |= src_access;
                        merged.dstStageMask |= a.stages;
                        merged.dstAccessMask |= a.access;
                    }
                    if (a.write) { buffer_written[u.resource] = true; }
                }
            }

            pass.image_barrier_count = static_cast<u32>(g.image_barriers.size()) - pass.first_image_barrier;
            pass.first_barrier = static_cast<u32>(g.memory_barriers.size());
            pass.barrier_count = 0;
            if (merged.dstStageMask != 0)
            {
                if (merged.srcStageMask == 0) { merged.srcStageMask = VK_PIPELINE_STAGE_2_NONE; }
                g.memory_barriers.push_back(merged);
                pass.barrier_count = 1;
            }
            g.cache->stats.barriers += pass.image_barrier_count + pass.barrier_count;
            g.cache->stats.passes++;
        }

        // hand back: imported to their final layout, persistent state for the next frame
        for (u32 i = 0; i < g.images.size(); i++)
        {
            graph_t::image_t& img = g.images[i];
            const bool unused_import = img.first == NONE && img.kind == IMPORTED && img.image != VK_NULL_HANDLE;
            if (unused_import) { image_sync[i] = imported_sync(img.initial_layout); }
            if (img.first == NONE && !unused_import) { continue; }
            sync_t& s = image_sync[i];
            if (img.kind == IMPORTED && img.final_layout != VK_IMAGE_LAYOUT_UNDEFINED && img.final_layout != s.layout)
            {
                g.final_barriers.push_back({
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = s.write_stages | s.read_stages | s.layout_stages,
                    .srcAccessMask = s.write_access,
                    .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .oldLayout = s.layout,
                    .newLayout = img.final_layout,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = img.image,
                    .subresourceRange = {img.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS},
                });
            }
            if (img.kind == PERSISTENT)
            {
                if (persistent_image_t* p = find_persistent(*g.cache, img.persistent_hash)) { p->sync = s; }
            }
        }
        for (u32 i = 0; i < g.buffers.size(); i++)
        {
            graph_t::buffer_t& buf = g.buffers[i];
            if (buf.first == NONE) { continue; }
            if (buf.kind == PERSISTENT)
            {
                if (persistent_buffer_t* p = find_persistent_buffer(*g.cache, buf.persistent_hash))
                {
                    p->sync = buffer_sync[i];
                }
            }
            else if (buf.kind == IMPORTED && buf.buffer != VK_NULL_HANDLE)
            {
                imported_buffer_t* b = find_imported(*g.cache, buf.buffer);
                if (b == nullptr) { b = &g.cache->imported_buffers.emplace_back(imported_buffer_t{buf.buffer}); }
                b->sync = buffer_sync[i];
                b->last_used = g.cache->frame;
            }
        }

        return true;
    }

    bool compile(graph_t& g)
    {
        g.compiled = compile_graph(g);
        if (!g.compiled)
        {
            retire_created(g);
            return false;
        }
        g.logged_failures.clear();
        return true;
    }

    void execute(graph_t& g, VkCommandBuffer cmd)
    {
        if (!g.compiled) { return; }
        g.executed = true;

        // the timers' scope per graph scope, parents first
        const bool timed = gpu_timers::recording();
        const auto timer_scope = [&g](u16 scope)
        { return scope == graph_t::NO_SCOPE ? gpu_timers::NO_SCOPE : g.timer_scopes[scope]; };
        if (timed)
        {
            g.timer_scopes.resize(g.scopes.size());
            for (size_t i = 0; i < g.scopes.size(); i++)
            {
                g.timer_scopes[i] = gpu_timers::scope(timer_scope(g.scopes[i].parent), g.scopes[i].name);
            }
        }

        // uses are grouped by pass after compile
        size_t u_index = 0;
        for (u32 p = 0; p < g.passes.size(); p++)
        {
            graph_t::pass_t& pass = g.passes[p];
            const size_t u_begin = u_index;
            while (u_index < g.uses.size() && g.uses[u_index].pass == p) { u_index++; }
            if (!pass.needed) { continue; }

#ifdef TAU_ENABLE_PROFILING
            TracyVkZoneTransient(static_cast<TracyVkCtx>(g.cache->tracy_ctx), graph_zone, cmd,
                                 pass.name ? pass.name : "pass", g.cache->tracy_ctx != nullptr);
#endif
            if (timed) { gpu_timers::begin_pass(cmd, pass.name, timer_scope(pass.scope)); }
            device::begin_label(cmd, pass.name);

            // what a failed pass left in a transient is garbage: its readers fail without running (their persistent
            // outputs keep what they held)
            bool tainted = false;
            for (size_t k = u_begin; k < u_index && !tainted; k++)
            {
                const graph_t::use_t& u = g.uses[k];
                const access_info_t a = info_of(u.access, false, 0);
                if (!a.read && !(a.attachment && u.load == load_e::LOAD)) { continue; }
                tainted = u.is_image ? g.images[u.resource].kind == TRANSIENT && g.images[u.resource].failed
                                     : g.buffers[u.resource].kind == TRANSIENT && g.buffers[u.resource].failed;
            }

            if (pass.barrier_count + pass.image_barrier_count > 0)
            {
                const VkDependencyInfo dep = {
                    .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = pass.barrier_count,
                    .pMemoryBarriers = pass.barrier_count ? &g.memory_barriers[pass.first_barrier] : nullptr,
                    .imageMemoryBarrierCount = pass.image_barrier_count,
                    .pImageMemoryBarriers =
                        pass.image_barrier_count ? &g.image_barriers[pass.first_image_barrier] : nullptr,
                };
                vkCmdPipelineBarrier2(cmd, &dep);
            }

            VkRenderingAttachmentInfo colors[8] = {};
            u32 color_count = 0;
            VkRenderingAttachmentInfo depth = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            bool has_depth = false;
            VkExtent2D size = {};
            for (size_t k = u_begin; k < u_index; k++)
            {
                const graph_t::use_t& u = g.uses[k];
                if (!u.is_image) { continue; }
                const access_info_t a = info_of(u.access, true, 0);
                if (!a.attachment) { continue; }

                const graph_t::image_t& img = g.images[u.resource];
                // later passes still need it, or it outlives the frame
                const bool keep = img.kind != TRANSIENT || img.last != p;
                VkRenderingAttachmentInfo att = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                    .imageView =
                        (pass.flags & PASS_ALIAS_VIEWS) && img.alias_view != VK_NULL_HANDLE ? img.alias_view : img.view,
                    .imageLayout = a.layout,
                    .loadOp = u.load == load_e::CLEAR       ? VK_ATTACHMENT_LOAD_OP_CLEAR
                              : u.load == load_e::DONT_CARE ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                                            : VK_ATTACHMENT_LOAD_OP_LOAD,
                    .storeOp = !a.write ? VK_ATTACHMENT_STORE_OP_NONE
                               : keep   ? VK_ATTACHMENT_STORE_OP_STORE
                                        : VK_ATTACHMENT_STORE_OP_DONT_CARE,
                    .clearValue = img.desc.clear,
                };
                if (size.width == 0) { size = {img.desc.width, img.desc.height}; }
                if (u.access == access_e::DEPTH_WRITE || u.access == access_e::DEPTH_READ)
                {
                    depth = att;
                    has_depth = true;
                }
                else if (color_count < 8) { colors[color_count++] = att; }
            }

            record_ctx_t rc = {
                .cmd = cmd, .graph = &g, .area = {{0, 0}, size}
            };
            if (pass.area.extent.width > 0) { rc.area = pass.area; }

            const bool raster = !tainted && (color_count > 0 || has_depth);
            if (raster)
            {
                const VkRenderingInfo info = {
                    .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                    .renderArea = rc.area,
                    .layerCount = 1,
                    .colorAttachmentCount = color_count,
                    .pColorAttachments = color_count ? colors : nullptr,
                    .pDepthAttachment = has_depth ? &depth : nullptr,
                };
                vkCmdBeginRendering(cmd, &info);
                const VkViewport vp = {static_cast<f32>(rc.area.offset.x),
                                       static_cast<f32>(rc.area.offset.y),
                                       static_cast<f32>(rc.area.extent.width),
                                       static_cast<f32>(rc.area.extent.height),
                                       0.0f,
                                       1.0f};
                vkCmdSetViewport(cmd, 0, 1, &vp);
                vkCmdSetScissor(cmd, 0, 1, &rc.area);
            }

            if (pass.record != nullptr && !tainted)
            {
                const void* data = pass.data_offset != NONE ? g.data.data() + pass.data_offset : nullptr;
                pass.record(rc, data);
            }
            pass.failed = rc.failed || tainted;
            for (size_t k = u_begin; k < u_index && pass.failed; k++)
            {
                const graph_t::use_t& u = g.uses[k];
                if (!info_of(u.access, false, 0).write) { continue; }
                if (u.is_image) { g.images[u.resource].failed = true; }
                else
                {
                    g.buffers[u.resource].failed = true;
                }
            }

            if (raster) { vkCmdEndRendering(cmd); }
            device::end_label(cmd);
            if (timed) { gpu_timers::end_pass(cmd); }
        }

        if (!g.final_barriers.empty())
        {
            const VkDependencyInfo dep = {
                .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                .imageMemoryBarrierCount = static_cast<u32>(g.final_barriers.size()),
                .pImageMemoryBarriers = g.final_barriers.data(),
            };
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    bool failed(const graph_t& g, pass_h pass)
    {
        if (!g.executed) { return true; }
        if (pass.index >= g.passes.size()) { return false; }
        const graph_t::pass_t& p = g.passes[pass.index];
        return p.needed && p.failed;
    }

    bool failed(const graph_t& g, image_h h) { return !g.executed || (h.valid() && g.images[h.index].failed); }

    bool failed(const graph_t& g, buffer_h h) { return !g.executed || (h.valid() && g.buffers[h.index].failed); }

    u32 pass_count(const graph_t& g) { return static_cast<u32>(g.passes.size()); }

    bool failed(const graph_t& g, u32 first_pass, u32 end_pass)
    {
        if (!g.executed) { return true; }
        for (u32 p = first_pass; p < std::min(end_pass, pass_count(g)); p++)
        {
            if (g.passes[p].needed && g.passes[p].failed) { return true; }
        }
        return false;
    }

    VkImage image(const graph_t& g, image_h h) { return h.valid() ? g.images[h.index].image : VK_NULL_HANDLE; }
    VkImageView view(const graph_t& g, image_h h) { return h.valid() ? g.images[h.index].view : VK_NULL_HANDLE; }

    VkExtent2D extent(const graph_t& g, image_h h)
    { return h.valid() ? VkExtent2D{g.images[h.index].desc.width, g.images[h.index].desc.height} : VkExtent2D{}; }

    VkFormat format(const graph_t& g, image_h h)
    { return h.valid() ? g.images[h.index].desc.format : VK_FORMAT_UNDEFINED; }

    namespace
    {
        bool is_realized(const graph_t::image_t& img) { return img.kind == IMPORTED || img.first != NONE; }
        bool is_realized(const graph_t::buffer_t& buf) { return buf.kind == IMPORTED || buf.first != NONE; }

        // an id or address of a resource no needed pass uses: a reader the graph does not know of
        template <typename R>
        void check_realized(const graph_t& g, const R& r)
        {
#ifndef NDEBUG
            static std::mutex mutex;
            static std::vector<u32> logged;
            if (!g.compiled || is_realized(r)) { return; }
            const u32 h = hash_name(r.name);
            std::scoped_lock lock(mutex);
            if (std::find(logged.begin(), logged.end(), h) != logged.end()) { return; }
            logged.push_back(h);
            TAU_LOG_ERROR("GRAPH", "{} looked up, but no needed pass uses it this frame", r.name ? r.name : "?");
#else
            (void)g;
            (void)r;
#endif
        }
    } // namespace

    u32 sampled_id(const graph_t& g, image_h h)
    {
        if (!h.valid()) { return BINDLESS_NONE; }
        check_realized(g, g.images[h.index]);
        return g.images[h.index].sampled_id;
    }

    u32 storage_id(const graph_t& g, image_h h)
    {
        if (!h.valid()) { return BINDLESS_NONE; }
        check_realized(g, g.images[h.index]);
        return g.images[h.index].storage_id;
    }

    u32 storage_id(const graph_t& g, image_h h, u32 mip)
    {
        if (!h.valid()) { return BINDLESS_NONE; }
        const graph_t::image_t& img = g.images[h.index];
        check_realized(g, img);
        if (img.first_mip_storage == NONE) { return mip == 0 ? img.storage_id : BINDLESS_NONE; }
        return mip < img.desc.mips ? g.mip_storage_ids[img.first_mip_storage + mip] : BINDLESS_NONE;
    }
    VkBuffer buffer(const graph_t& g, buffer_h h) { return h.valid() ? g.buffers[h.index].buffer : VK_NULL_HANDLE; }

    VkDeviceAddress address(const graph_t& g, buffer_h h)
    {
        if (!h.valid()) { return 0; }
        check_realized(g, g.buffers[h.index]);
        return g.buffers[h.index].address;
    }

    void clear_lists(const record_ctx_t& ctx, buffer_h h, u32 lists)
    {
        constexpr u32 HEAD[TAU_LIST_HEAD] = {0, 1, 1, 0};
        for (u32 l = 0; l < lists; l++)
        {
            vkCmdUpdateBuffer(ctx.cmd, buffer(*ctx.graph, h), l * sizeof(HEAD), sizeof(HEAD), HEAD);
        }
    }

    bool realized(const graph_t& g, image_h h) { return h.valid() && g.compiled && is_realized(g.images[h.index]); }
    bool realized(const graph_t& g, buffer_h h) { return h.valid() && g.compiled && is_realized(g.buffers[h.index]); }

    void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        const VkMemoryBarrier2 barrier = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = src_stage,
            .srcAccessMask = src_access,
            .dstStageMask = dst_stage,
            .dstAccessMask = dst_access,
        };
        const VkDependencyInfo dependency = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &barrier,
        };
        vkCmdPipelineBarrier2(cmd, &dependency);
    }

    void compute_barrier(VkCommandBuffer cmd)
    {
        memory_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }

    stats_t stats(const graph_t& g) { return g.cache != nullptr ? g.cache->stats : stats_t{}; }
} // namespace tau::renderer::graph
