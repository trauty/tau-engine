#include "transparency.h"

#include "tau/profiling.h"
#include "tau/render/classes.h"
#include "tau/render/dir_light_shadows.h"
#include "tau/render/geometry.h"
#include "tau/render/gi.h"
#include "tau/render/history.h"
#include "tau/render/light_grid.h"
#include "tau/render/light_shadows.h"
#include "tau/render/materials.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/table.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/context.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tau::renderer::transparency
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/transparent.slang";
        // the instance and part tables are read by the mesh shader and the surface rebuild
        // by kernel: plain, full (the local lights through the medium, dense volumes, per-pixel lights)
        constexpr u32_t KERNEL_COUNT = 2;
        constexpr const char* KERNELS[KERNEL_COUNT] = {"", "_full"};
        pipelines::pipeline_h g_plain[KERNEL_COUNT];
        pipelines::class_pipelines_h g_class[KERNEL_COUNT];
        pipelines::class_pipelines_h g_shaded[KERNEL_COUNT];
        u32_t g_max_groups = 65535;
        history::view_map_t<stats_t> g_stats;

        // a visible level-0 meshlet of a transparent instance
        struct item_t
        {
            f32 dist2 = 0.0f;
            u32_t slot = 0;
            u32_t meshlet = 0;
            u32_t instance = 0;
        };
        struct instance_t
        {
            pipelines::pipeline_h pipeline;
            bool two_sided = false;
        };
        // consecutive entries of one instance and pipeline: a draw, a workgroup per entry
        struct run_t
        {
            u32_t slot = 0;
            pipelines::pipeline_h pipeline;
            u32_t first = 0;
            u32_t count = 0;
        };
        // a view's build: the entries far to near (a meshlet | TAU_TRANSPARENT_BACK for its back faces), their runs
        // (the pass carries them)
        std::vector<item_t> g_items;
        std::vector<instance_t> g_instances;
        std::vector<u32_t> g_entries;
        std::vector<run_t> g_runs;

        // its runs after it (graph::pass_list)
        struct pass_t
        {
            frame::world_targets_t::lights_t lights;
            VkDeviceAddress entries = 0;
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
            for (const run_t& r : graph::pass_list<pass_t, run_t>(data))
            {
                if (!(r.pipeline == bound))
                {
                    if (!pipelines::bind(rc, r.pipeline, globals)) { continue; }
                    // the mesh shader culls the side an entry does not draw
                    pipelines::set_raster(rc.cmd, pipelines::raster_mode_e::TWO_SIDED);
                    bound = r.pipeline;
                }
                for (u32_t at = 0; at < r.count; at += g_max_groups)
                {
                    pipelines::push(rc.cmd,
                                    {address, p.entries + VkDeviceAddress(r.first + at) * sizeof(u32_t), r.slot, 0});
                    vkCmdDrawMeshTasksEXT(rc.cmd, std::min(r.count - at, g_max_groups), 1, 1);
                }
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
        pipelines::pipeline_h pipeline_of(u32_t material_class, u32_t kernel)
        {
            if (material_class >= TAU_MATERIAL_CLASS_MAX) { return g_plain[kernel]; }
            return pipelines::variant(classes::shaded(material_class) ? g_shaded[kernel] : g_class[kernel],
                                      material_class);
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

        // the visible level-0 meshlets of the scene's transparent instances, far to near by their spheres' centres
        // (ties by slot and meshlet: the same order every run), each double-sided one's back faces before its front
        // faces, in runs of one instance and pipeline
        void collect(render_scene_t& scene, const frame::render_view_t& view, u32_t kernel)
        {
            vec4 planes[6];
            frustum_planes(view.view_proj, planes);
            // one lock each for the whole list, in scene.cpp's order
            const auto instances = table::lock(std::as_const(scene.instances));
            const geometry::parts_lock_t parts = geometry::lock_parts();
            const materials::rows_lock_t material_rows = materials::lock_rows();
            for (const u32_t slot : scene.transparent)
            {
                const gpu::Instance& inst = *instances.row<gpu::Instance>(0, slot);
                if ((inst.flags & (TAU_INSTANCE_REMOVED | TAU_INSTANCE_HIDDEN)) != 0) { continue; }
                const geometry::part_cull_t part = parts.cull(inst.part);
                if (part.level0_meshlets == 0) { continue; }
                const gpu::MaterialRow row = material_rows.row(inst.material);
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
                const pipelines::pipeline_h pipeline = pipeline_of(row.material_class, kernel);
                if (pipelines::get(pipeline) == VK_NULL_HANDLE) { continue; }

                // the spheres in world space (radius by the largest axis scale); none kept: the part's box
                const std::span<const vec4> spheres = parts.spheres(inst.part);
                f32 scale = 0.0f;
                for (int c = 0; c < 3; c++)
                {
                    scale = std::max(scale, m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]);
                }
                scale = std::sqrt(scale);
                const u32_t instance = static_cast<u32_t>(g_instances.size());
                const std::size_t before = g_items.size();
                for (u32_t i = 0; i < part.level0_meshlets; i++)
                {
                    const vec4 s = i < spheres.size() ? spheres[i] : vec4{center.x, center.y, center.z, length(half)};
                    const vec3 c = {m[0].x * s.x + m[0].y * s.y + m[0].z * s.z + m[0].w,
                                    m[1].x * s.x + m[1].y * s.y + m[1].z * s.z + m[1].w,
                                    m[2].x * s.x + m[2].y * s.y + m[2].z * s.z + m[2].w};
                    const f32 r = s.w * scale;
                    bool inside = true;
                    for (const vec4& p : planes) { inside = inside && p.x * c.x + p.y * c.y + p.z * c.z + p.w >= -r; }
                    if (!inside) { continue; }
                    const vec3 to = c - view.position;
                    g_items.push_back({dot(to, to), slot, i, instance});
                }
                if (g_items.size() == before) { continue; }
                g_instances.push_back({pipeline, (row.flags & TAU_MATERIAL_DOUBLE_SIDED) != 0});
            }
            std::sort(g_items.begin(), g_items.end(),
                      [](const item_t& a, const item_t& b)
                      {
                          if (a.dist2 != b.dist2) { return a.dist2 > b.dist2; }
                          return a.slot != b.slot ? a.slot < b.slot : a.meshlet < b.meshlet;
                      });
            for (const item_t& it : g_items)
            {
                const instance_t& in = g_instances[it.instance];
                const u32_t sides = in.two_sided ? 2u : 1u;
                if (g_runs.empty() || g_runs.back().slot != it.slot || !(g_runs.back().pipeline == in.pipeline))
                {
                    g_runs.push_back({it.slot, in.pipeline, static_cast<u32_t>(g_entries.size()), 0});
                }
                if (in.two_sided)
                {
                    g_entries.push_back(it.meshlet | TAU_TRANSPARENT_BACK);
                    g_entries.push_back(it.meshlet);
                }
                else
                {
                    g_entries.push_back(it.meshlet);
                }
                g_runs.back().count += sides;
            }
        }
    } // namespace

    void init()
    {
        for (u32_t k = 0; k < KERNEL_COUNT; k++)
        {
            g_plain[k] = pipelines::find(SHADER_PATH, std::string("fs_transparent_plain") + KERNELS[k]);
            g_class[k] = pipelines::find_classes(SHADER_PATH, std::string("fs_transparent") + KERNELS[k]);
            g_shaded[k] = pipelines::find_classes(SHADER_PATH, std::string("fs_transparent_shaded") + KERNELS[k]);
        }
        VkPhysicalDeviceMeshShaderPropertiesEXT mesh = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mesh};
        vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);
        g_max_groups = std::max(std::min(mesh.maxMeshWorkGroupCount[0], mesh.maxMeshWorkGroupTotalCount), 1u);
    }

    void shutdown()
    {
        for (u32_t k = 0; k < KERNEL_COUNT; k++)
        {
            g_plain[k] = {};
            g_class[k] = {};
            g_shaded[k] = {};
        }
        g_items = {};
        g_instances = {};
        g_entries = {};
        g_runs = {};
        g_stats.clear();
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, render_scene_t* scene,
               bool fogged)
    {
        const frame::render_view_t& view = t.view;
        using graph::access_e;
        stats_t& view_stats = g_stats.get(view.name_hash);
        view_stats = {};
        g_items.clear();
        g_instances.clear();
        g_entries.clear();
        g_runs.clear();
        if (!scene || scene->transparent.empty() || !t.scene_color.valid() || !t.scene_depth.valid()) { return; }
        view_stats.listed = static_cast<u32_t>(scene->transparent.size());
        if (!t.settings->debug.lighting.transparency) { return; }
        ZoneScoped;
        const bool full = (w.lights.count > 0 && volumetrics::lights_in_medium()) || volumetrics::dense_media() ||
                          t.fog.lights.valid();
        collect(*scene, view, full ? 1u : 0u);
        if (g_runs.empty()) { return; }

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
            view_stats.copied = true;
        }

        const pass_t data = {
            .lights = w.lights,
            .entries = upload_frame_data(g_entries.data(), g_entries.size() * sizeof(u32_t)),
            .view_hash = t.view.name_hash,
            .fog = fogged,
        };
        const graph::pass_h pass = graph::add_pass(g, "Transparency", &record, data, std::span<const run_t>(g_runs));
        graph::use(g, pass, t.scene_color, access_e::COLOR_READ_WRITE);
        graph::use(g, pass, t.scene_depth, access_e::DEPTH_READ);
        frame::use_tables(g, pass, w);
        light_grid::use(g, pass, w.lights);
        dir_light_shadows::use(g, pass, t.dir_light);
        light_shadows::use(g, pass, w.local_shadows);
        sky::use(g, pass, w.sky);
        gi::use(g, pass, w);
        reflection_probes::use(g, pass, w);
        volumetrics::use(g, pass, t);

        view_stats.drawn = static_cast<u32_t>(g_instances.size());
        view_stats.meshlets = static_cast<u32_t>(g_items.size());
        for (const run_t& r : g_runs) { view_stats.draws += (r.count + g_max_groups - 1) / g_max_groups; }
    }

    stats_t stats(u32_t view_hash)
    {
        const stats_t* s = g_stats.find(view_hash);
        return s ? *s : stats_t{};
    }

    void write_stats(u32_t view_hash, stats::sink_t& out)
    {
        const stats_t* s = g_stats.find(view_hash);
        if (!s || s->listed == 0) { return; }
        out.line("transparent: {} instances, {} drawn, {} meshlets in {} draws{}", s->listed, s->drawn, s->meshlets,
                 s->draws, s->copied ? ", lit image copied" : "");
    }
} // namespace tau::renderer::transparency
