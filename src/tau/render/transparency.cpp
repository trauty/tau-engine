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
#include "tau/render/post/aa.h"
#include "tau/render/reflection_probes.h"
#include "tau/render/regions.h"
#include "tau/render/scene.h"
#include "tau/render/settings.h"
#include "tau/render/sky.h"
#include "tau/render/stats.h"
#include "tau/render/table.h"
#include "tau/render/volumetrics.h"
#include "tau/rhi/frame_upload.h"
#include "tau/rhi/gpu_structs.h"
#include "tau/rhi/pipelines.h"
#include "tau/rhi/shader_shared.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

namespace tau::renderer::transparency
{
    namespace
    {
        constexpr const char* SHADER_PATH = "engine://assets/shaders/transparent.slang";
        // the instance and part tables are read by the mesh shader and the surface rebuild
        // switches: full (the local lights through the medium, dense volumes, per-pixel lights), untested (untested
        // lights around the view a ray each)
        pipelines::family_h g_plain;
        pipelines::family_h g_class;
        pipelines::family_h g_shaded;
        u32 g_max_groups = 65535;
        history::view_map_t<stats_t> g_stats;

        // a visible level-0 meshlet of a transparent instance
        struct item_t
        {
            f32 dist2 = 0.0f;
            u32 slot = 0;
            u32 meshlet = 0;
            u32 instance = 0;
        };
        struct instance_t
        {
            pipelines::pipeline_h pipeline;
            bool two_sided = false;
            // TAU_INSTANCE_CLIPPED: its plane, else none
            vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
        };
        // consecutive entries of one instance and pipeline: a draw, a workgroup per entry
        struct run_t
        {
            u32 slot = 0;
            pipelines::pipeline_h pipeline;
            u32 first = 0;
            u32 count = 0;
            // a clipped instance's plane: its own parameters
            bool clipped = false;
            vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
        };
        // a list's entries far to near (a meshlet | TAU_TRANSPARENT_BACK for its back faces), their runs (the pass
        // carries them)
        struct list_t
        {
            std::vector<u32> entries;
            std::vector<run_t> runs;
            u32 drawn = 0;
            u32 meshlets = 0;
        };
        // a view's build: its own list, then one per view region (regions::list's order)
        std::vector<item_t> g_items;
        std::vector<instance_t> g_instances;
        std::vector<list_t> g_lists;

        // its runs after it (graph::pass_list)
        struct pass_t
        {
            frame::world_targets_t::lights_t lights;
            VkDeviceAddress entries = 0;
            // a view region's: its exit, its pixel count skipping the draws when empty
            vec4 clip = {0.0f, 0.0f, 0.0f, 1.0f};
            graph::buffer_h predicate;
            u32 predicate_offset = 0;
            u32 view_hash = 0;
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
            gpu::TransparentParams params = {
                .lights = light_grid::refs(*rc.graph, p.lights),
                .fog = p.fog ? 1u : 0u,
                .clip = p.clip,
                .object_clip = {0.0f, 0.0f, 0.0f, 1.0f},
            };
            const VkDeviceAddress address = upload_frame_data(&params, sizeof(params));
            const u32 globals = frame::view_globals_offset(p.view_hash);
            if (p.predicate.valid())
            {
                const VkConditionalRenderingBeginInfoEXT cond = {
                    .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
                    .buffer = graph::buffer(*rc.graph, p.predicate),
                    .offset = p.predicate_offset,
                };
                vkCmdBeginConditionalRenderingEXT(rc.cmd, &cond);
            }
            pipelines::pipeline_h bound;
            for (const run_t& r : graph::pass_list<pass_t, run_t>(data))
            {
                if (!(r.pipeline == bound))
                {
                    if (!pipelines::bind(rc, r.pipeline, globals)) { continue; }
                    // the mesh or vertex shader culls the side an entry does not draw
                    pipelines::set_raster(rc.cmd, pipelines::raster_mode_e::TWO_SIDED);
                    bound = r.pipeline;
                }
                VkDeviceAddress run_params = address;
                if (r.clipped)
                {
                    params.object_clip = r.clip;
                    run_params = upload_frame_data(&params, sizeof(params));
                }
                for (u32 at = 0; at < r.count; at += g_max_groups)
                {
                    pipelines::push(rc.cmd,
                                    {run_params, p.entries + VkDeviceAddress(r.first + at) * sizeof(u32), r.slot, 0});
                    pipelines::draw_groups(rc.cmd, std::min(r.count - at, g_max_groups), 1);
                }
            }
            if (p.predicate.valid()) { vkCmdEndConditionalRenderingEXT(rc.cmd); }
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
        pipelines::pipeline_h pipeline_of(u32 material_class, u32 switches)
        {
            if (material_class >= TAU_MATERIAL_CLASS_MAX) { return pipelines::kernel(g_plain, switches); }
            return pipelines::kernel(classes::shaded(material_class) ? g_shaded : g_class, switches, material_class);
        }

        // inside every plane (the box's farthest corner along each normal)
        bool box_visible(std::span<const vec4> planes, const vec3& lo, const vec3& hi)
        {
            for (const vec4& p : planes)
            {
                const vec3 far = {p.x >= 0.0f ? hi.x : lo.x, p.y >= 0.0f ? hi.y : lo.y, p.z >= 0.0f ? hi.z : lo.z};
                if (p.x * far.x + p.y * far.y + p.z * far.z + p.w < 0.0f) { return false; }
            }
            return true;
        }

        // the level-0 meshlets of the scene's transparent instances inside planes, far to near from eye by their
        // spheres' centres (ties by slot and meshlet: the same order every run), each double-sided one's back faces
        // before its front faces, in runs of one instance and pipeline
        void collect(render_scene_t& scene, std::span<const vec4> planes, const vec3& eye, u32 switches, list_t& out)
        {
            g_items.clear();
            g_instances.clear();
            out.entries.clear();
            out.runs.clear();
            // one lock each for the whole list, in scene.cpp's order
            const auto instances = table::lock(std::as_const(scene.instances));
            const geometry::parts_lock_t parts = geometry::lock_parts();
            const materials::rows_lock_t material_rows = materials::lock_rows();
            for (const u32 slot : scene.transparent)
            {
                const gpu::Instance& inst = *instances.row<gpu::Instance>(0, slot);
                if ((inst.flags & TAU_INSTANCE_REMOVED) != 0) { continue; }
                const geometry::part_cull_t part = parts.cull(inst.part);
                if (part.level0_meshlets == 0) { continue; }
                const gpu::MaterialRow row = material_rows.row(inst.material);
                if ((row.flags & TAU_MATERIAL_DOMAIN_MASK) != TAU_MATERIAL_DOMAIN_TRANSPARENT) { continue; }

                // the world box of the part's box
                const vec4* m = inst.world.rows;
                const vec3 center = (part.aabb_min + part.aabb_max) * 0.5f;
                const vec3 half = (part.aabb_max - part.aabb_min) * 0.5f;
                vec3 lo, hi;
                for (i32 r = 0; r < 3; r++)
                {
                    const f32 c = m[r].x * center.x + m[r].y * center.y + m[r].z * center.z + m[r].w;
                    const f32 e = std::abs(m[r].x) * half.x + std::abs(m[r].y) * half.y + std::abs(m[r].z) * half.z;
                    lo[r] = c - e;
                    hi[r] = c + e;
                }
                if (!box_visible(planes, lo, hi)) { continue; }
                const pipelines::pipeline_h pipeline = pipeline_of(row.material_class, switches);
                if (pipelines::get(pipeline) == VK_NULL_HANDLE) { continue; }

                // the spheres in world space (radius by the largest axis scale); none kept: the part's box
                const std::span<const vec4> spheres = parts.spheres(inst.part);
                f32 scale = 0.0f;
                for (i32 c = 0; c < 3; c++)
                {
                    scale = std::max(scale, m[0][c] * m[0][c] + m[1][c] * m[1][c] + m[2][c] * m[2][c]);
                }
                scale = std::sqrt(scale);
                const bool clipped = (inst.flags & TAU_INSTANCE_CLIPPED) != 0;
                const vec4 clip = clipped ? *instances.row<vec4>(3, slot) : vec4(0.0f, 0.0f, 0.0f, 1.0f);
                const u32 instance = static_cast<u32>(g_instances.size());
                const size_t before = g_items.size();
                for (u32 i = 0; i < part.level0_meshlets; i++)
                {
                    const vec4 s = i < spheres.size() ? spheres[i] : vec4{center.x, center.y, center.z, length(half)};
                    const vec3 c = {m[0].x * s.x + m[0].y * s.y + m[0].z * s.z + m[0].w,
                                    m[1].x * s.x + m[1].y * s.y + m[1].z * s.z + m[1].w,
                                    m[2].x * s.x + m[2].y * s.y + m[2].z * s.z + m[2].w};
                    const f32 r = s.w * scale;
                    bool inside = true;
                    for (const vec4& p : planes) { inside = inside && p.x * c.x + p.y * c.y + p.z * c.z + p.w >= -r; }
                    if (!inside || clip.x * c.x + clip.y * c.y + clip.z * c.z + clip.w < -r) { continue; }
                    const vec3 to = c - eye;
                    g_items.push_back({dot(to, to), slot, i, instance});
                }
                if (g_items.size() == before) { continue; }
                g_instances.push_back({pipeline, (row.flags & TAU_MATERIAL_DOUBLE_SIDED) != 0, clip});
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
                const u32 sides = in.two_sided ? 2u : 1u;
                if (out.runs.empty() || out.runs.back().slot != it.slot || !(out.runs.back().pipeline == in.pipeline))
                {
                    const bool clipped = in.clip.x != 0.0f || in.clip.y != 0.0f || in.clip.z != 0.0f;
                    out.runs.push_back(
                        {it.slot, in.pipeline, static_cast<u32>(out.entries.size()), 0, clipped, in.clip});
                }
                if (in.two_sided)
                {
                    out.entries.push_back(it.meshlet | TAU_TRANSPARENT_BACK);
                    out.entries.push_back(it.meshlet);
                }
                else
                {
                    out.entries.push_back(it.meshlet);
                }
                out.runs.back().count += sides;
            }
            out.drawn = static_cast<u32>(g_instances.size());
            out.meshlets = static_cast<u32>(g_items.size());
        }

        // a list's draws over v.scene_color against depth (the view's, or a region's own: its camera, exit and grids)
        void add_draws(graph::graph_t& g, const frame::world_targets_t& w, const frame::view_targets_t& t,
                       const list_t& list, pass_t data, graph::image_h depth, u32 region, stats_t& view_stats)
        {
            using graph::access_e;
            data.lights = w.lights;
            if (region != 0 && region <= TAU_REGIONS_MAX && t.region_grids[region - 1].lights.valid())
            {
                data.lights.grid = t.region_grids[region - 1].lights;
                data.lights.center = t.region_grids[region - 1].center;
            }
            data.entries = upload_frame_data(list.entries.data(), list.entries.size() * sizeof(u32));
            const graph::pass_h pass =
                graph::add_pass(g, data.predicate.valid() ? "RegionTransparency" : "Transparency", &record, data,
                                std::span<const run_t>(list.runs));
            graph::use(g, pass, t.scene_color, access_e::COLOR_READ_WRITE);
            graph::use(g, pass, depth, access_e::DEPTH_READ);
            if (data.predicate.valid())
            {
                graph::use(g, pass, data.predicate, access_e::CONDITIONAL);
                volumetrics::use_region_grid(g, pass);
            }
            frame::use_tables(g, pass, w);
            light_grid::use(g, pass, data.lights);
            dir_light_shadows::use(g, pass, t.dir_light);
            light_shadows::use(g, pass, w.local_shadows);
            sky::use(g, pass, w.sky);
            gi::use(g, pass, w);
            reflection_probes::use(g, pass, w);
            volumetrics::use(g, pass, t);

            view_stats.drawn += list.drawn;
            view_stats.meshlets += list.meshlets;
            for (const run_t& r : list.runs) { view_stats.draws += (r.count + g_max_groups - 1) / g_max_groups; }
        }
    } // namespace

    void init()
    {
        g_plain = pipelines::find_family(SHADER_PATH, "fs_transparent_plain", {"full", "untested"});
        g_class = pipelines::find_family(SHADER_PATH, "fs_transparent", {"full", "untested"});
        g_shaded = pipelines::find_family(SHADER_PATH, "fs_transparent_shaded", {"full", "untested"});
        g_max_groups = pipelines::max_groups();
    }

    void shutdown()
    {
        g_plain = {};
        g_class = {};
        g_shaded = {};
        g_items = {};
        g_instances = {};
        g_lists = {};
        g_stats.clear();
    }

    void build(graph::graph_t& g, const frame::world_targets_t& w, frame::view_targets_t& t, render_scene_t* scene,
               bool fogged)
    {
        const frame::render_view_t& view = t.view;
        using graph::access_e;
        stats_t& view_stats = g_stats.get(view.name_hash);
        view_stats = {};
        if (!scene || scene->transparent.empty() || !t.scene_color.valid() || !t.scene_depth.valid()) { return; }
        view_stats.listed = static_cast<u32>(scene->transparent.size());
        if (!t.settings->debug.lighting.transparency) { return; }
        ZoneScoped;
        const bool full = (w.lights.count > 0 && volumetrics::lights_in_medium()) || volumetrics::dense_media() ||
                          t.fog.lights.valid();
        const bool untested = light_shadows::untested_in_view(w, view.name_hash);
        const u32 switches = (full ? 1u : 0u) | (untested ? 2u : 0u);
        // the view's list, then its regions': each through its pyramid (the exit, the surface's edges) from its camera
        const std::span<const regions::region_t> region_list =
            t.regions.count > 0 ? regions::list() : std::span<const regions::region_t>{};
        g_lists.resize(1 + region_list.size());
        vec4 planes[11];
        frustum_planes(view.view_proj, planes);
        collect(*scene, std::span<const vec4>(planes, 6), view.position, switches, g_lists[0]);
        bool any = !g_lists[0].runs.empty();
        for (size_t i = 0; i < region_list.size(); i++)
        {
            const regions::region_t& r = region_list[i];
            frustum_planes(r.view.view_proj, planes);
            std::copy_n(r.planes, 5, planes + 6);
            collect(*scene, std::span<const vec4>(planes, 11), r.view.position, switches, g_lists[1 + i]);
            any = any || !g_lists[1 + i].runs.empty();
        }
        if (!any) { return; }

        // the lit image stays the reuse source; the fogged one where the anti-aliasing reads the opaque image
        const bool keep_opaque = aa::reads_opaque(view.aa_mode);
        if (!fogged || keep_opaque)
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
            if (keep_opaque) { t.opaque_color = t.scene_color; }
            t.scene_color = out;
            view_stats.copied = true;
        }

        // with regions every list draws against a depth of its own: the deepest level first, the view's last
        graph::image_h depth = t.scene_depth;
        if (!region_list.empty())
        {
            const VkExtent2D extent = graph::extent(g, t.scene_depth);
            VkClearValue nearest = {};
            nearest.depthStencil.depth = 1.0f;
            depth = graph::create_image(g, "RegionDepth",
                                        {.format = graph::format(g, t.scene_depth),
                                         .width = extent.width,
                                         .height = extent.height,
                                         .clear = nearest});
            for (u32 level = regions::levels(); level >= 1; level--)
            {
                for (size_t i = 0; i < region_list.size(); i++)
                {
                    const regions::region_t& r = region_list[i];
                    if (r.level != level || g_lists[1 + i].runs.empty()) { continue; }
                    regions::add_depth(g, t, r.id, depth);
                    add_draws(g, w, t, g_lists[1 + i],
                              {.clip = r.planes[0],
                               .predicate = t.regions.counts,
                               .predicate_offset = regions::predicate_offset(r.id),
                               .view_hash = r.view_hash,
                               .fog = fogged},
                              depth, r.id, view_stats);
                    view_stats.regions++;
                }
            }
            if (!g_lists[0].runs.empty()) { regions::add_depth(g, t, 0, depth); }
        }
        if (!g_lists[0].runs.empty())
        {
            add_draws(g, w, t, g_lists[0], {.view_hash = view.name_hash, .fog = fogged}, depth, 0, view_stats);
        }
    }

    stats_t stats(u32 view_hash)
    {
        const stats_t* s = g_stats.find(view_hash);
        return s ? *s : stats_t{};
    }

    void write_stats(u32 view_hash, stats::sink_t& out)
    {
        const stats_t* s = g_stats.find(view_hash);
        if (!s || s->listed == 0) { return; }
        out.line("transparent: {} instances, {} drawn, {} meshlets in {} draws{}{}", s->listed, s->drawn, s->meshlets,
                 s->draws,
                 s->regions != 0 ? fmt::format(", {} view regions drawing theirs", s->regions) : std::string(),
                 s->copied ? ", image under them copied" : "");
    }
} // namespace tau::renderer::transparency
