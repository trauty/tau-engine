#include "transparency.h"

#include "tau/profiling.h"
#include "tau/render/classes.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry.h"
#include "tau/render/gi.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/materials.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/table.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace tau::renderer::transparency
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/transparent.slang";
        // the instance and part tables are read by the mesh shader and the surface rebuild
        constexpr VkPipelineStageFlags2 MESH_STAGES =
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

        pipelines::pipeline_h g_plain;
        pipelines::class_pipelines_h g_class;
        pipelines::class_pipelines_h g_shaded;
        u32_t g_max_groups = 65535;
        stats_t g_stats;

        struct draw_t
        {
            u32_t slot = 0;
            u32_t groups = 0;
            pipelines::pipeline_h pipeline;
            pipelines::raster_mode_e front = pipelines::raster_mode_e::CULL_CCW;
            bool two_sided = false;
            f32 dist2 = 0.0f;
        };
        // this frame's, far to near; recorded in the same frame
        std::vector<draw_t> g_draws;

        struct pass_t
        {
            frame::targets_t::lights_t lights;
            u32_t view_hash = 0;
            bool fog = false;
        };

        struct copy_t
        {
            graph::image_h from;
            graph::image_h to;
            VkExtent2D extent{};
        };

        void record(const graph::record_ctx_t& rc, const void* data)
        {
            const pass_t& p = *static_cast<const pass_t*>(data);
            const gpu::TransparentParams params = {
                .lights = light_grid::refs(*rc.graph, p.lights),
                .fog = p.fog ? 1u : 0u,
            };
            const VkDeviceAddress address = upload_frame_data(&params, sizeof(params));
            const u32_t globals = frame::view_globals_offset(p.view_hash);
            pipelines::pipeline_h bound;
            for (const draw_t& d : g_draws)
            {
                if (!(d.pipeline == bound))
                {
                    if (!pipelines::bind(rc.cmd, d.pipeline, globals)) { continue; }
                    bound = d.pipeline;
                }
                pipelines::push(rc.cmd, {address, 0, d.slot, 0});
                if (d.two_sided)
                {
                    // the far side first: the winding the front pass culls
                    pipelines::set_raster(rc.cmd, d.front == pipelines::raster_mode_e::CULL_CCW
                                                      ? pipelines::raster_mode_e::CULL_CW
                                                      : pipelines::raster_mode_e::CULL_CCW);
                    vkCmdDrawMeshTasksEXT(rc.cmd, d.groups, 1, 1);
                }
                pipelines::set_raster(rc.cmd, d.front);
                vkCmdDrawMeshTasksEXT(rc.cmd, d.groups, 1, 1);
            }
        }

        void record_copy(const graph::record_ctx_t& rc, const void* data)
        {
            const copy_t& c = *static_cast<const copy_t*>(data);
            const graph::graph_t& g = *rc.graph;
            const VkImageCopy region = {
                .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .extent = {c.extent.width, c.extent.height, 1},
            };
            vkCmdCopyImage(rc.cmd, graph::image(g, c.from), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, graph::image(g, c.to),
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }

        // the class's kernel, the plain one without a class; invalid: not built
        pipelines::pipeline_h pipeline_of(u32_t material_class)
        {
            if (material_class >= TAU_MATERIAL_CLASS_MAX) { return g_plain; }
            return pipelines::variant(classes::shaded(material_class) ? g_shaded : g_class, material_class);
        }

        // inside every plane (the box's farthest corner along each normal)
        bool box_visible(const vec4 planes[6], const vec3& lo, const vec3& hi)
        {
            for (int i = 0; i < 6; i++)
            {
                const vec4& p = planes[i];
                const vec3 far = {p.x >= 0.0f ? hi.x : lo.x, p.y >= 0.0f ? hi.y : lo.y, p.z >= 0.0f ? hi.z : lo.z};
                if (p.x * far.x + p.y * far.y + p.z * far.z + p.w < 0.0f) { return false; }
            }
            return true;
        }

        // the scene's transparent instances inside the view, far to near (ties by slot: the same order every run)
        void collect(render_scene_t& scene, const frame::render_view_t& view)
        {
            vec4 planes[6];
            frustum_planes(view.view_proj, planes);
            for (const u32_t slot : scene.transparent)
            {
                gpu::Instance inst;
                table::read(scene.instances, 0, slot, &inst);
                if ((inst.flags & (TAU_INSTANCE_REMOVED | TAU_INSTANCE_HIDDEN)) != 0) { continue; }
                const geometry::part_cull_t part = geometry::part_cull(inst.part);
                if (part.level0_meshlets == 0) { continue; }
                const gpu::MaterialRow row = materials::read(inst.material);
                if ((row.flags & TAU_MATERIAL_DOMAIN_MASK) != TAU_MATERIAL_DOMAIN_TRANSPARENT) { continue; }

                // the world box of the part's box
                const vec4* m = inst.world.rows;
                const vec3 center = (part.aabb_min + part.aabb_max) * 0.5f;
                const vec3 half = (part.aabb_max - part.aabb_min) * 0.5f;
                vec3 lo, hi;
                for (int r = 0; r < 3; r++)
                {
                    const f32 c = m[r].x * center.x + m[r].y * center.y + m[r].z * center.z + m[r].w;
                    const f32 e = std::abs(m[r].x) * half.x + std::abs(m[r].y) * half.y + std::abs(m[r].z) * half.z;
                    lo[r] = c - e;
                    hi[r] = c + e;
                }
                if (!box_visible(planes, lo, hi)) { continue; }

                draw_t d;
                d.slot = slot;
                d.groups = std::min(part.level0_meshlets, g_max_groups);
                d.pipeline = pipeline_of(row.material_class);
                if (pipelines::get(d.pipeline) == VK_NULL_HANDLE) { continue; }
                const f32 det = m[0].x * (m[1].y * m[2].z - m[1].z * m[2].y) -
                                m[0].y * (m[1].x * m[2].z - m[1].z * m[2].x) +
                                m[0].z * (m[1].x * m[2].y - m[1].y * m[2].x);
                d.front = det < 0.0f ? pipelines::raster_mode_e::CULL_CW : pipelines::raster_mode_e::CULL_CCW;
                d.two_sided = (row.flags & TAU_MATERIAL_DOUBLE_SIDED) != 0;
                const vec3 to = (lo + hi) * 0.5f - view.position;
                d.dist2 = dot(to, to);
                g_draws.push_back(d);
            }
            std::sort(g_draws.begin(), g_draws.end(), [](const draw_t& a, const draw_t& b)
                      { return a.dist2 != b.dist2 ? a.dist2 > b.dist2 : a.slot < b.slot; });
        }
    } // namespace

    void init()
    {
        g_plain = pipelines::find(SHADER_PATH, "fs_transparent_plain");
        g_class = pipelines::find_classes(SHADER_PATH, "fs_transparent");
        g_shaded = pipelines::find_classes(SHADER_PATH, "fs_transparent_shaded");
        VkPhysicalDeviceMeshShaderPropertiesEXT mesh = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mesh};
        vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);
        g_max_groups = std::max(std::min(mesh.maxMeshWorkGroupCount[0], mesh.maxMeshWorkGroupTotalCount), 1u);
    }

    void shutdown()
    {
        g_plain = {};
        g_class = {};
        g_shaded = {};
        g_draws.clear();
        g_stats = {};
    }

    void build(graph::graph_t& g, frame::targets_t& t, render_scene_t* scene, const frame::render_view_t& view,
               bool fogged)
    {
        using graph::access_e;
        g_stats = {};
        g_draws.clear();
        if (!scene || scene->transparent.empty() || !t.scene_color.valid() || !t.scene_depth.valid()) { return; }
        g_stats.listed = static_cast<u32_t>(scene->transparent.size());
        if (!settings::get().lighting.transparency) { return; }
        ZoneScoped;
        collect(*scene, view);
        if (g_draws.empty()) { return; }

        // the lit image stays the reuse source
        if (!fogged)
        {
            const VkExtent2D extent = graph::extent(g, t.scene_color);
            const graph::image_h out =
                graph::create_image(g, "SceneComposite",
                                    {.format = graph::format(g, t.scene_color),
                                     .width = extent.width,
                                     .height = extent.height,
                                     .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT});
            const graph::pass_h pass =
                graph::add_pass(g, "SceneCopy", &record_copy, copy_t{t.scene_color, out, extent});
            graph::use(g, pass, t.scene_color, access_e::TRANSFER_SRC);
            graph::use(g, pass, out, access_e::TRANSFER_DST, graph::load_e::DONT_CARE);
            t.scene_color = out;
            g_stats.copied = true;
        }

        const pass_t data = {.lights = t.lights, .view_hash = t.primary_view_hash, .fog = fogged};
        const graph::pass_h pass = graph::add_pass(g, "Transparency", &record, data);
        graph::use(g, pass, t.scene_color, access_e::COLOR_READ_WRITE);
        graph::use(g, pass, t.scene_depth, access_e::DEPTH_READ);
        graph::use(g, pass, scene::instances(*scene), access_e::STORAGE_READ, MESH_STAGES);
        graph::use(g, pass, geometry::parts(g), access_e::STORAGE_READ, MESH_STAGES);
        graph::use(g, pass, materials::rows(g), access_e::STORAGE_READ, MESH_STAGES);
        light_grid::use(g, pass, t.lights);
        dir_light_shadows::use(g, pass, t.dir_light);
        light_shadows::use(g, pass, t.local_shadows);
        sky::use(g, pass, t.sky);
        gi::use(g, pass, t);
        reflection_probes::use(g, pass, t);
        volumetrics::use(g, pass, t);

        g_stats.drawn = static_cast<u32_t>(g_draws.size());
        for (const draw_t& d : g_draws) { g_stats.draws += d.two_sided ? 2u : 1u; }
    }

    stats_t stats() { return g_stats; }
} // namespace tau::renderer::transparency
