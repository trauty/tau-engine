#include "lighting.h"

#include "tau/log.h"
#include "tau/render/classes.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry_cull.h"
#include "tau/render/gi.h"
#include "tau/render/gi_screen.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/ltc_data.h"
#include "tau/render/materials.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/reflections.h"
#include "tau/render/sky.h"
#include "tau/render/visbuffer.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/bindless.h"
#include "tau/rhi/context.h"
#include "tau/rhi/deletion.h"
#include "tau/rhi/device.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/transfer.h"

#include <bit>
#include <cstring>
#include <string>

namespace tau::renderer::lighting
{
    namespace
    {
        constexpr const char* DIRECT_PATH = "engine://assets/shaders/direct_light.slang";

        // by kernel(): area lights (1) x the medium (2) x dense volumes in the scene (4)
        constexpr u32_t KERNEL_COUNT = 8;
        constexpr const char* KERNELS[KERNEL_COUNT] = {"",       "_area",       "_medium",       "_area_medium",
                                                       "_dense", "_area_dense", "_medium_dense", "_area_medium_dense"};
        pipelines::pipeline_h g_direct[KERNEL_COUNT];
        // a shaded class's pixels through its shade()
        pipelines::class_pipelines_h g_shade[KERNEL_COUNT];

        struct lut_t
        {
            VkImage image = VK_NULL_HANDLE;
            VmaAllocation allocation = VK_NULL_HANDLE;
            VkImageView view = VK_NULL_HANDLE;
            bindless_h bindless;
        };
        lut_t g_ltc;

        struct direct_pass_t
        {
            frame::targets_t::gbuffer_t gbuffer;
            frame::targets_t::lights_t lights;
            frame::targets_t::vis_tiles_t tiles;
            graph::image_h vis;
            graph::buffer_h clusters;
            graph::image_h dir_light_vis;
            graph::image_h depth;
            graph::image_h out;
            // the ray shadows' drawn level
            visbuffer::drawn_lod_t lod;
            // the screen GI as the ambient's light (the raw gather under its view), invalid: the probes
            frame::targets_t::gi_screen_t gather;
            // invalid: none
            graph::image_h refl;
            u32_t view_hash = 0;
            // KERNELS: some slot holds an area light (1), some light reaches into the medium (2)
            u32_t kernel = 0;
            // DirectLight: the shaded classes' pixels are DirectShade's; DirectShade: this pass
            bool shade = false;
        };

        void fill_common(const graph::graph_t& g, const direct_pass_t& d, gpu::DirectLightParams& p)
        {
            p.vis = visbuffer::drawn_lod_vis(g, d.lod);
            p.clusters = visbuffer::drawn_lod_clusters(g, d.lod);
            p.refl = d.refl.valid() ? graph::storage_id(g, d.refl) : 0u;
            p.ambient = gi_screen::ambient_refs(g, d.gather);
        }

        // a shaded class with a material in use
        bool shades(u32_t cls) { return classes::shaded(cls) && (materials::class_mask() >> cls & 1u) != 0; }

        // every shaded class in use has its kernel (else the plain pass lights their pixels); false: none in use
        bool shade_ready(u32_t class_count, u32_t kernel)
        {
            bool any = false;
            for (u32_t cls = 0; cls < class_count; cls++)
            {
                if (!shades(cls)) { continue; }
                if (pipelines::get(pipelines::variant(g_shade[kernel], cls)) == VK_NULL_HANDLE) { return false; }
                any = true;
            }
            return any;
        }

        void record_direct(const graph::record_ctx_t& rc, const void* data)
        {
            const direct_pass_t& d = *static_cast<const direct_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::DirectLightParams p = {
                .albedo = graph::sampled_id(g, d.gbuffer.albedo),
                .normal = graph::storage_id(g, d.gbuffer.normal),
                .material = graph::storage_id(g, d.gbuffer.material),
                .emissive = graph::storage_id(g, d.gbuffer.emissive),
                .depth = graph::sampled_id(g, d.depth),
                .out_hdr = graph::storage_id(g, d.out),
                .dir_light_vis = d.dir_light_vis.valid() ? graph::storage_id(g, d.dir_light_vis) : 0u,
                .skip_shaded = d.shade ? 1u : 0u,
                .lights = light_grid::refs(g, d.lights),
            };
            fill_common(g, d, p);
            const u32_t globals = frame::view_globals_offset(d.view_hash);
            if (!pipelines::bind(rc.cmd, g_direct[d.kernel], globals)) { return; }
            pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
            const VkExtent2D extent = graph::extent(g, d.out);
            vkCmdDispatch(rc.cmd, (extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

        // per shaded class a dispatch over each of its tile lists (the resolve's indirect arguments)
        void record_shade(const graph::record_ctx_t& rc, const void* data)
        {
            const direct_pass_t& d = *static_cast<const direct_pass_t*>(data);
            const graph::graph_t& g = *rc.graph;
            gpu::DirectLightParams p = {
                .albedo = graph::sampled_id(g, d.gbuffer.albedo),
                .normal = graph::storage_id(g, d.gbuffer.normal),
                .material = graph::storage_id(g, d.gbuffer.material),
                .emissive = graph::storage_id(g, d.gbuffer.emissive),
                .depth = graph::sampled_id(g, d.depth),
                .out_hdr = graph::storage_id(g, d.out),
                .dir_light_vis = d.dir_light_vis.valid() ? graph::storage_id(g, d.dir_light_vis) : 0u,
                .skip_shaded = 1u,
                .lights = light_grid::refs(g, d.lights),
                .tiles = graph::address(g, d.tiles.tiles),
                .clusters = graph::address(g, d.clusters),
                .vis = graph::storage_id(g, d.vis),
                .max_tiles = d.tiles.max_tiles,
                .max_dispatch = geometry_cull::max_dispatch(),
            };
            fill_common(g, d, p);
            const u32_t globals = frame::view_globals_offset(d.view_hash);
            const VkBuffer args = graph::buffer(g, d.tiles.tiles);
            const u32_t lists = d.tiles.plain_list + 1;
            for (u32_t cls = 0; cls < d.tiles.plain_list; cls++)
            {
                if (!shades(cls)) { continue; }
                if (!pipelines::bind(rc.cmd, pipelines::variant(g_shade[d.kernel], cls), globals)) { continue; }
                for (u32_t half = 0; half < (d.tiles.decal_lists ? 2u : 1u); half++)
                {
                    p.list = cls;
                    p.tile_list = cls + half * lists;
                    pipelines::push(rc.cmd, {upload_frame_data(&p, sizeof(p)), 0, 0, 0});
                    vkCmdDispatchIndirect(rc.cmd, args, (TAU_VIS_TILES_ARGS + p.tile_list * 3) * 4);
                }
            }
        }

        // the LTC table: TAU_LTC_SIZE^2 inverse matrices on the left half, the amplitudes on the right, RGBA16F
        void create_ltc()
        {
            constexpr u32_t N = TAU_LTC_SIZE;
            constexpr VkDeviceSize BYTES = VkDeviceSize(2) * N * N * 8;
            const transfer::staging_t staging = transfer::stage(BYTES);
            if (!staging.data)
            {
                TAU_LOG_ERROR("RENDERER", "No staging memory for the LTC table: area lights stay dark");
                return;
            }
            const auto half = [](f32 v) { return std::bit_cast<u16_t>(static_cast<_Float16>(v)); };
            u16_t* texels = reinterpret_cast<u16_t*>(staging.data);
            std::memset(texels, 0, BYTES);
            for (u32_t y = 0; y < N; ++y)
            {
                for (u32_t x = 0; x < N; ++x)
                {
                    const u32_t i = y * N + x;
                    u16_t* m = texels + (y * 2 * N + x) * 4;
                    u16_t* a = m + N * 4;
                    for (u32_t c = 0; c < 4; ++c) { m[c] = half(ltc_data::INV_MATRIX[i * 4 + c]); }
                    a[0] = half(ltc_data::AMPLITUDE[i * 2 + 0]);
                    a[1] = half(ltc_data::AMPLITUDE[i * 2 + 1]);
                }
            }

            const VkImageCreateInfo info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                .extent = {2 * N, N, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            const VmaAllocationCreateInfo alloc = {.usage = VMA_MEMORY_USAGE_AUTO};
            VK_CHECK(vmaCreateImage(ctx.allocator, &info, &alloc, &g_ltc.image, &g_ltc.allocation, nullptr));
            device::name_allocation(g_ltc.allocation, "LTC table");
            device::name(g_ltc.image, VK_OBJECT_TYPE_IMAGE, "LTC table");
            const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            const VkImageViewCreateInfo view_info = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = g_ltc.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D,
                .format = info.format,
                .subresourceRange = range,
            };
            VK_CHECK(vkCreateImageView(ctx.device, &view_info, nullptr, &g_ltc.view));

            const VkBufferImageCopy region = {
                .bufferOffset = staging.offset,
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = info.extent,
            };
            transfer::upload_image(staging, g_ltc.image, range, &region, 1);
            g_ltc.bindless = bindless::add_sampled(g_ltc.view);
        }
    } // namespace

    void init()
    {
        for (u32_t k = 0; k < KERNEL_COUNT; k++)
        {
            g_direct[k] = pipelines::find(DIRECT_PATH, (std::string("cs_direct_light") + KERNELS[k]).c_str());
            g_shade[k] = pipelines::find_classes(DIRECT_PATH, (std::string("cs_direct_shade") + KERNELS[k]).c_str());
        }
        create_ltc();
    }

    void shutdown()
    {
        for (u32_t k = 0; k < KERNEL_COUNT; k++)
        {
            g_direct[k] = {};
            g_shade[k] = {};
        }
        if (g_ltc.image != VK_NULL_HANDLE)
        {
            deletion::retire(deletion::image(g_ltc.image, g_ltc.allocation, g_ltc.view));
            bindless::remove(g_ltc.bindless);
        }
        g_ltc = {};
    }

    u32_t ltc_lut() { return g_ltc.bindless.index; }

    bool build(graph::graph_t& g, const frame::targets_t& t, u32_t view_hash)
    {
        if (!t.gbuffer.albedo.valid() || !t.scene_color.valid()) { return false; }
        const bool area = (t.lights.flags & TAU_LIGHT_REFS_AREA) != 0u && t.lights.count > 0;
        const bool medium = t.lights.count > 0 && volumetrics::lights_in_medium();
        const u32_t kernel = (area ? 1u : 0u) | (medium ? 2u : 0u) | (volumetrics::dense_media() ? 4u : 0u);
        const bool shade = t.vis_tiles.tiles.valid() && t.vis.valid() && shade_ready(t.vis_tiles.plain_list, kernel);
        direct_pass_t data = {
            .gbuffer = t.gbuffer,
            .lights = t.lights,
            .tiles = t.vis_tiles,
            .vis = t.vis,
            .clusters = t.vis_clusters,
            .dir_light_vis = t.dir_light.vis,
            .depth = t.scene_depth,
            .out = t.scene_color,
            .lod = visbuffer::drawn_lod(t),
            .gather = t.gi_screen,
            .refl = t.reflections.out,
            .view_hash = view_hash,
            .kernel = kernel,
            .shade = shade,
        };
        const auto uses = [&](graph::pass_h pass)
        {
            light_grid::use(g, pass, t.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, t.local_shadows);
            volumetrics::use_media(g, pass);
            sky::use(g, pass, t.sky);
            gi::use(g, pass, t);
            gi_screen::use_lit(g, pass, t);
            reflections::use_lit(g, pass, t);
            reflection_probes::use(g, pass, t);
            visbuffer::use_drawn_lod(g, pass, t);
            if (t.dir_light.vis.valid()) { graph::use(g, pass, t.dir_light.vis, graph::access_e::STORAGE_READ); }
            for (const graph::image_h h : {t.gbuffer.normal, t.gbuffer.material, t.gbuffer.emissive})
            {
                graph::use(g, pass, h, graph::access_e::STORAGE_READ);
            }
            // decoded by the sRGB view
            graph::use(g, pass, t.gbuffer.albedo, graph::access_e::SAMPLED);
            graph::use(g, pass, t.scene_depth, graph::access_e::SAMPLED);
            graph::use(g, pass, t.scene_color, graph::access_e::STORAGE_WRITE);
        };
        uses(graph::add_pass(g, "DirectLight", &record_direct, data));
        if (!shade) { return true; }

        const graph::pass_h pass = graph::add_pass(g, "DirectShade", &record_shade, data);
        uses(pass);
        graph::use(g, pass, t.vis_tiles.tiles, graph::access_e::INDIRECT);
        graph::use(g, pass, t.vis_tiles.tiles, graph::access_e::STORAGE_READ);
        // the visibility buffer, its clusters, instances and parts: use_drawn_lod above
        graph::use(g, pass, t.vis_tiles.materials, graph::access_e::STORAGE_READ);
        return true;
    }
} // namespace tau::renderer::lighting
